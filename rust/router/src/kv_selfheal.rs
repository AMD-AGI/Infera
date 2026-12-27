///////////////////////////////////////////////////////////////////////////////
// Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// SPDX-License-Identifier: MIT
///////////////////////////////////////////////////////////////////////////////
//! Ask a worker to flush its prefix cache, to re-anchor a dead kv-event chain.
//!
//! The router's cache index is chained: each `BlockStored` names the
//! `parent_block_hash` it hangs off, and only the radix root reports `None`, so
//! the index can only be built forward from that one rooted event. An engine
//! binds its event publisher at launch and warms up immediately, so on the ZMQ
//! transport — where the router subscribes only *after* the worker registers —
//! the anchor has always already been broadcast to nobody. Every later event
//! then names a parent the router never saw and is dropped, along with its own
//! hash, orphaning its children in turn. Nothing errors: kv-aware just routes on
//! load alone behind a green `/health`.
//!
//! `AllBlocksCleared` is the only event that rebuilds an anchor from nothing,
//! and only the worker can emit one — so the router has to ask. This module is
//! the asking: a channel any thread can post to and one task that does the HTTP.
//!
//! The split is not stylistic. Detection happens in `kv_event::apply_events`,
//! which holds the global view mutex that every routing decision also takes,
//! and on the ZMQ path runs on a bare `std::thread` with no runtime attached —
//! so it can neither block nor `tokio::spawn`. An unbounded sender is callable
//! from both worlds without either.
//!
//! Who decides *when* is the kv view, not this module. Whether a rank still
//! needs repairing, whether a flush of this worker instance is already out,
//! how long it must wait after the last answer, and the fleet-wide stagger are
//! all settled in `KvEventClient::take_flush_request`, under the same lock that
//! holds the evidence -- so an ask is consumed only by a flush that is actually
//! sent, and an ask that has to wait stays where it is instead of being
//! dropped on the floor here. This module only POSTs and reports what came
//! back, tagged with the attempt it was sent for (`note_flush_outcome`).

use std::sync::Arc;
use std::time::Duration;

use tokio::sync::mpsc;

use crate::kv_event::KvEventClient;
use crate::pool::Worker;

/// Bound on a single flush POST. The upstream client deliberately has no total
/// timeout — generations run arbitrarily long — but a flush that has not
/// answered in this long is a wedged worker, and waiting on it forever would
/// leave that worker's repair in flight for good.
const FLUSH_TIMEOUT: Duration = Duration::from_secs(15);

/// Minimum spacing between flushes of the same worker after one is answered
/// with success.
///
/// The detector is not one-shot -- a repair stays open until the rank's clear
/// is seen -- so this floor is the only thing standing between a chain that
/// breaks again immediately for some reason a flush cannot fix and a loop that
/// clears a live worker's GPU prefix cache on repeat, turning a routing
/// degradation into a throughput collapse.
const FLUSH_COOLDOWN: Duration = Duration::from_secs(300);

/// Spacing after the first *refused* flush of a repair -- non-2xx, a 2xx body
/// saying `"success": false`, or a connection that failed before the request
/// went out. Each further refusal of the same repair doubles it, up to
/// `FLUSH_COOLDOWN` (`kv_event::refused_backoff`).
///
/// Nothing was discarded, so the full cooldown would be pure delay at first:
/// it would retire the repair for five minutes over an SGLang scheduler that
/// was busy for one second. But SGLang flushes only with an idle scheduler, so
/// under steady traffic it refuses every time; doubling keeps that worker from
/// being asked every half minute for as long as the traffic lasts.
const FLUSH_RETRY_BACKOFF: Duration = Duration::from_secs(30);

/// Minimum spacing between flushes of *different* workers.
///
/// The per-worker spacings above bound how often one worker is flushed.
/// Nothing bounded how many were flushed at once, and one event makes that the
/// normal case rather than a rare one: a router restart. On the ZMQ transport
/// the router subscribes only after a worker registers, so a router that comes
/// up against an already-running fleet joins every worker's stream mid-flight
/// and reads every one of them as unanchored -- correctly. It then had one ask
/// per worker within a request or two, and discarded the whole fleet's GPU
/// prefix cache inside a second. A routine router roll became a fleet-wide TTFT
/// cliff.
///
/// Spacing them turns that into a ramp. The delay is close to free: a worker
/// waiting its turn has a dead chain, which is what it had before the router
/// restarted, and it keeps serving with its GPU cache intact in the meantime.
/// Full fleet heal costs `workers * FLUSH_STAGGER`.
///
/// A worker whose turn has not come keeps its ask: it is not consumed, so the
/// next pick of that worker after the window hands it over without needing a
/// fresh orphan to re-arm it. That cannot starve one either -- each worker is
/// handed over on its own traffic, and the window reopens every 10s.
const FLUSH_STAGGER: Duration = Duration::from_secs(10);

/// Flushes of one rank that may go unconfirmed -- answered 2xx, or sent and
/// never answered -- without that rank's `AllBlocksCleared` being seen, before
/// the rank is `Exhausted` and asks for nothing more until a clear or a new
/// worker instance.
///
/// A 2xx proves nothing per rank: SGLang answers with the first DP rank's
/// reply only, and vLLM 0.25.1 answers an empty 200 even when it refused the
/// reset. So an unconfirmed flush is retried (after the full cooldown, since it
/// may well have discarded the cache) -- but a clear lost in transit reads the
/// same way, and retrying that without bound would flush a healthy worker
/// every cooldown for as long as its eviction races orphan now and then.
pub(crate) const MAX_UNCONFIRMED_FLUSHES: u8 = 3;

/// The spacings `KvEventClient` applies, injectable so a test can exercise
/// them without minutes of wall clock.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FlushPacing {
    pub cooldown: Duration,
    pub backoff: Duration,
    pub stagger: Duration,
    /// How often the actor looks for due repairs on its own (`FLUSH_TICK`).
    pub tick: Duration,
}

impl Default for FlushPacing {
    fn default() -> Self {
        Self {
            cooldown: FLUSH_COOLDOWN,
            backoff: FLUSH_RETRY_BACKOFF,
            stagger: FLUSH_STAGGER,
            tick: FLUSH_TICK,
        }
    }
}

/// How often the actor hands due repairs over without waiting for a pick.
///
/// Picks used to be the only thing that delivered an ask, so a worker refused
/// while busy and then left idle -- exactly when its flush would succeed --
/// was never asked again. Cheap to run often: the spacing is `not_before`, the
/// stagger and the in-flight gate in `take_flush_request`, not this.
const FLUSH_TICK: Duration = Duration::from_secs(1);

/// Per-engine cache-flush endpoint; mirrors `_FLUSH_PATHS` in
/// `infera/engine/flush.py`. `None` means this engine has no flush to ask for.
fn flush_path(engine: &str) -> Option<&'static str> {
    match engine {
        "vllm" => Some("/reset_prefix_cache"),
        // ATOM re-roots its chain on every cold sequence and emits no clear
        // event, so there is nothing here to repair and no endpoint to repair
        // it with; see the `_FLUSH_PATHS` comment on the Python side.
        "atom" => None,
        _ => Some("/flush_cache"),
    }
}

/// Why a worker cannot be flushed. Neither changes while a worker lives, so a
/// worker like this is never sent a flush and never enters a retry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Unflushable {
    /// No HTTP route from here; its `url` may not even resolve.
    Transport,
    /// The engine exposes nothing that clears a prefix cache.
    NoEndpoint,
}

/// The path to POST to flush `w`'s prefix cache, or why there is none.
pub(crate) fn flush_target(w: &Worker) -> Result<&'static str, Unflushable> {
    if w.request_transport != "http" {
        return Err(Unflushable::Transport);
    }
    flush_path(&w.engine).ok_or(Unflushable::NoEndpoint)
}

/// One line for a worker whose chain needs a flush it cannot be given. The
/// caller rate-limits it to once a cooldown.
pub(crate) fn report_unflushable(worker_id: &str, why: Unflushable) {
    match why {
        Unflushable::Transport => tracing::info!(
            worker = %worker_id,
            "kv events: chain has no anchor, but this worker is not reachable over \
             HTTP -- cannot flush its cache, so kv-aware stays load-only for it"
        ),
        Unflushable::NoEndpoint => tracing::info!(
            worker = %worker_id,
            "kv events: chain reads as unanchored, but this engine has no cache-flush \
             endpoint -- leaving its cache alone"
        ),
    }
}

/// What a sent flush came back with. None is proof a rank was cleared --
/// only that rank's `AllBlocksCleared` is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FlushOutcome {
    /// Provably not done: a non-2xx (SGLang answers 400 while busy, and when
    /// its *first* DP rank refused), a 2xx body saying `"success": false`
    /// (vLLM builds that report the reset's result), or a connection that
    /// failed before the request went out.
    Refused,
    /// A 2xx with no refusal in it. Says nothing per rank: SGLang returns the
    /// first DP rank's reply only, and vLLM 0.25.1 drops the reset's result
    /// and answers an empty 200 even when nothing was cleared.
    Accepted,
    /// The request may have been delivered, but no answer was read: a
    /// timeout, or the connection dropped after the request was written. The
    /// flush may have run, so this is handled like `Accepted`, not retried on
    /// the refusal backoff.
    Unknown,
}

/// One flush the kv view decided to send, bound at allocation to the
/// registration it was decided for: where to POST comes from the kv view's own
/// record of the worker instance, never from whatever `Worker` the caller
/// happened to hold, and the answer is reported against `attempt`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlushJob {
    pub worker_id: String,
    /// The number the answer is reported against.
    pub attempt: u64,
    /// The registered worker's base URL.
    pub url: String,
    /// Where to POST, from the registered worker's engine.
    pub path: &'static str,
}

/// Handle for sending a flush. Cloneable, and `request` never blocks.
#[derive(Clone)]
pub struct FlushRequests {
    tx: mpsc::UnboundedSender<FlushJob>,
}

impl FlushRequests {
    /// Send `job`. Safe to call from a non-async thread, from under a lock, or
    /// on the request hot path: it is a lock-free enqueue.
    pub fn request(&self, job: FlushJob) {
        // A closed channel means the drain task is gone, which is a router
        // teardown, not something to report per worker.
        let _ = self.tx.send(job);
    }
}

/// A handle whose requests land in a receiver the caller holds, instead of in
/// the actor. Lets a test observe what the router decided to flush without
/// standing up an HTTP server for it.
#[cfg(test)]
pub(crate) fn channel() -> (FlushRequests, mpsc::UnboundedReceiver<FlushJob>) {
    let (tx, rx) = mpsc::unbounded_channel();
    (FlushRequests { tx }, rx)
}

/// Start the flush actor and return its handle. Every answer is reported to
/// `kv` against the attempt it was sent for.
///
/// `http` should be the shared upstream client — it is the one configured for
/// reaching workers, and building a second would mean a second connection pool.
pub fn spawn(http: reqwest::Client, kv: Arc<KvEventClient>) -> FlushRequests {
    let current = kv.clone();
    let due = kv.clone();
    spawn_with(
        http,
        kv.flush_tick(),
        Arc::new(move || {
            due.flush_candidates()
                .iter()
                .filter_map(|id| due.take_flush_request(id))
                .collect()
        }),
        Arc::new(move |job: &FlushJob| current.flush_job_current(job)),
        Arc::new(move |job: &FlushJob, outcome: FlushOutcome| {
            kv.note_flush_outcome(&job.worker_id, job.attempt, outcome)
        }),
    )
}

type Due = Arc<dyn Fn() -> Vec<FlushJob> + Send + Sync>;
type Current = Arc<dyn Fn(&FlushJob) -> bool + Send + Sync>;
type Report = Arc<dyn Fn(&FlushJob, FlushOutcome) + Send + Sync>;

/// `spawn` with the kv view's hooks injected, so a test can watch what the
/// actor says. Every `tick`, `due` hands over the repairs that are due without
/// a pick. `current` is asked just before the POST: a job whose worker
/// instance was replaced (or removed) since it was allocated is not sent.
fn spawn_with(
    http: reqwest::Client,
    tick: Duration,
    due: Due,
    current: Current,
    report: Report,
) -> FlushRequests {
    let (tx, mut rx) = mpsc::unbounded_channel::<FlushJob>();
    tokio::spawn(async move {
        let mut ticks = tokio::time::interval(tick.max(Duration::from_millis(1)));
        ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let dispatch = |job: FlushJob| {
            if !current(&job) {
                tracing::debug!(
                    worker = %job.worker_id, attempt = job.attempt,
                    "kv events: flush target re-registered before it was sent; dropped"
                );
                return;
            }
            // Spawned rather than awaited: a slow worker must not delay the
            // flush of the next one, and both are typically broken at once.
            let http = http.clone();
            let report = report.clone();
            tokio::spawn(async move {
                let outcome = flush_one(&http, &job).await;
                report(&job, outcome);
            });
        };
        loop {
            tokio::select! {
                job = rx.recv() => match job {
                    Some(job) => dispatch(job),
                    None => break, // router teardown
                },
                _ = ticks.tick() => due().into_iter().for_each(&dispatch),
            }
        }
    });
    FlushRequests { tx }
}

async fn flush_one(http: &reqwest::Client, job: &FlushJob) -> FlushOutcome {
    let url = format!("{}{}", job.url, job.path);
    tracing::warn!(
        worker = %job.worker_id, %url,
        "kv events: chain never anchored -- flushing this worker's prefix cache so it \
         re-emits a rooted event. Cache locality is lost for the requests that follow, \
         and rebuilt from the next ones."
    );
    let resp = match http.post(&url).timeout(FLUSH_TIMEOUT).send().await {
        Ok(resp) => resp,
        // Never connected, so the request never went out.
        Err(e) if e.is_connect() => {
            tracing::warn!(worker = %job.worker_id, err = %e, "kv events: cache flush failed");
            return FlushOutcome::Refused;
        }
        Err(e) => {
            tracing::warn!(
                worker = %job.worker_id, err = %e,
                "kv events: cache flush sent but not answered; it may have run"
            );
            return FlushOutcome::Unknown;
        }
    };
    let status = resp.status();
    // Read even on success: a vLLM that reports the reset's result says
    // `{"success": false}` under a 200. An unreadable body is not a refusal.
    let body = resp.text().await.unwrap_or_default();
    if !status.is_success() || says_not_done(&body) {
        // Not retried here: the kv view puts the rank on the short backoff and
        // hands the retry to a later pick -- no cache was cleared.
        tracing::warn!(
            worker = %job.worker_id, %status, body = %body.chars().take(200).collect::<String>(),
            "kv events: cache flush refused; chain stays unanchored for now"
        );
        return FlushOutcome::Refused;
    }
    tracing::info!(
        worker = %job.worker_id,
        "kv events: cache flush accepted; waiting for each rank's clear event"
    );
    FlushOutcome::Accepted
}

/// A 2xx body that explicitly reports the flush was not done.
fn says_not_done(body: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(body)
        .ok()
        .and_then(|v| v.get("success").and_then(|s| s.as_bool()))
        == Some(false)
}

#[cfg(test)]
mod tests {
    //! The actor, the kv view and a scripted engine together: events go in as
    //! the msgpack the subscriber decodes, flushes go out as real HTTP, and the
    //! answers come back through `spawn`'s report. Each repair scenario from
    //! the PR #264 review is one test here.

    use std::sync::atomic::{AtomicUsize, Ordering};

    use rmpv::Value as M;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::sync::Notify;

    use super::*;

    #[test]
    fn flush_path_follows_the_engine() {
        assert_eq!(flush_path("sglang"), Some("/flush_cache"));
        assert_eq!(flush_path("vllm"), Some("/reset_prefix_cache"));
        // An unknown engine gets the SGLang endpoint rather than nothing: it is
        // the default deployment, and a wrong 404 is cheaper than never healing.
        assert_eq!(flush_path("something-else"), Some("/flush_cache"));
        // ATOM is the one engine we know has nothing to flush: it re-roots per
        // sequence and emits no clear event. Guessing an endpoint for it only
        // produced a 404 that read here as a worker refusing the flush.
        assert_eq!(flush_path("atom"), None);
    }

    #[test]
    fn a_worker_without_http_or_a_flush_endpoint_is_unflushable() {
        let w = |engine: &str, transport: &str| -> Worker {
            serde_json::from_value(serde_json::json!({
                "worker_id": "w1", "url": "http://x:1", "engine": engine,
                "request_transport": transport,
            }))
            .unwrap()
        };
        assert_eq!(flush_target(&w("sglang", "http")), Ok("/flush_cache"));
        assert_eq!(
            flush_target(&w("sglang", "nats")),
            Err(Unflushable::Transport)
        );
        assert_eq!(
            flush_target(&w("atom", "http")),
            Err(Unflushable::NoEndpoint)
        );
    }

    // ---- a scripted engine ------------------------------------------------

    const WAIT: Duration = Duration::from_secs(3);

    /// A scripted "status" that reads the request and closes without a reply.
    const DROP: &str = "DROP";

    struct Engine {
        url: String,
        /// Lets the first answer go, when the engine was built holding it.
        release: Arc<Notify>,
        /// Request line of every POST received.
        seen: mpsc::UnboundedReceiver<String>,
    }

    /// Answers the n-th request with `replies[n]` (the last one repeats). With
    /// `hold_first`, the first answer waits for `release`.
    async fn engine(replies: Vec<(&'static str, &'static str)>, hold_first: bool) -> Engine {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        let release = Arc::new(Notify::new());
        let held = release.clone();
        let (tx, seen) = mpsc::unbounded_channel();
        let n = Arc::new(AtomicUsize::new(0));
        let replies = Arc::new(replies);
        tokio::spawn(async move {
            while let Ok((mut sock, _)) = l.accept().await {
                let i = n.fetch_add(1, Ordering::SeqCst);
                let (held, replies, tx) = (held.clone(), replies.clone(), tx.clone());
                tokio::spawn(async move {
                    let mut head = Vec::new();
                    let mut b = [0u8; 1];
                    while !head.ends_with(b"\r\n\r\n") {
                        if sock.read_exact(&mut b).await.is_err() {
                            return;
                        }
                        head.push(b[0]);
                    }
                    let line = String::from_utf8_lossy(&head);
                    let _ = tx.send(line.lines().next().unwrap_or("").to_string());
                    if i == 0 && hold_first {
                        held.notified().await;
                    }
                    let (status, body) = replies[i.min(replies.len() - 1)];
                    // Read the whole POST, then hang up without answering.
                    if status == DROP {
                        return;
                    }
                    let _ = sock
                        .write_all(
                            format!(
                                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\n\
                                 content-length: {}\r\nconnection: close\r\n\r\n{body}",
                                body.len()
                            )
                            .as_bytes(),
                        )
                        .await;
                    let _ = sock.shutdown().await;
                });
            }
        });
        Engine { url, release, seen }
    }

    impl Engine {
        async fn post(&mut self) -> String {
            tokio::time::timeout(WAIT, self.seen.recv())
                .await
                .expect("expected a flush POST")
                .unwrap()
        }

        async fn no_post(&mut self, within: Duration) {
            if let Ok(Some(line)) = tokio::time::timeout(within, self.seen.recv()).await {
                panic!("unexpected flush: {line}");
            }
        }
    }

    // ---- the router side --------------------------------------------------

    fn worker(id: &str, url: &str, engine: &str, kv_port: u16) -> Arc<Worker> {
        Arc::new(
            serde_json::from_value(serde_json::json!({
                "worker_id": id, "url": url, "engine": engine,
                "request_transport": "http", "kv_block_size": 4, "dp_size": 2,
                "kv_events_endpoint": format!("tcp://127.0.0.1:{kv_port}"),
            }))
            .unwrap(),
        )
    }

    fn router(pacing: FlushPacing) -> (Arc<KvEventClient>, FlushRequests) {
        let kv = Arc::new(KvEventClient::nats_fed().with_flush_pacing(pacing));
        let tx = spawn(reqwest::Client::new(), kv.clone());
        (kv, tx)
    }

    fn pacing(cooldown_ms: u64, backoff_ms: u64, stagger_ms: u64) -> FlushPacing {
        FlushPacing {
            cooldown: Duration::from_millis(cooldown_ms),
            backoff: Duration::from_millis(backoff_ms),
            stagger: Duration::from_millis(stagger_ms),
            tick: Duration::from_millis(10),
        }
    }

    /// What `KvEventAwarePolicy::note_hit_outcome` does on every pick.
    fn pick(kv: &KvEventClient, tx: &FlushRequests, w: &Arc<Worker>) {
        if let Some(job) = kv.take_flush_request(&w.worker_id) {
            tx.request(job);
        }
    }

    /// Wait for the answer to the flush that is out to be recorded.
    async fn answered(kv: &KvEventClient, id: &str) {
        for _ in 0..300 {
            if !kv.flush_in_flight(id) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("the flush answer was never recorded");
    }

    fn feed(kv: &KvEventClient, w: &Worker, rank: i64, events: Vec<M>) {
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &M::Array(vec![M::from(0.0), M::Array(events)]))
            .unwrap();
        kv.apply_encoded_batch(&w.worker_id, rank, &bytes);
    }

    fn store(hash: u64, parent: Option<u64>, token: u32) -> M {
        M::Array(vec![
            M::from("BlockStored"),
            M::Array(vec![M::from(hash)]),
            parent.map(M::from).unwrap_or(M::Nil),
            M::Array(vec![M::from(token); 4]),
            M::from(4),
            M::Nil,
        ])
    }

    /// A store chained to a parent this router never saw: the old chain.
    fn orphan(kv: &KvEventClient, w: &Worker, rank: i64) {
        feed(kv, w, rank, vec![store(31, Some(999), 10)]);
    }

    fn root(kv: &KvEventClient, w: &Worker, rank: i64, token: u32) {
        feed(
            kv,
            w,
            rank,
            vec![store(u64::from(token) + 100, None, token)],
        );
    }

    fn clear(kv: &KvEventClient, w: &Worker, rank: i64) {
        feed(
            kv,
            w,
            rank,
            vec![M::Array(vec![M::from("AllBlocksCleared")])],
        );
    }

    // ---- the answer ---------------------------------------------------------

    /// A 2xx is accepted unless its body says otherwise; everything else is a
    /// refusal. Neither is read as proof a rank was cleared.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_answer_is_read_from_the_status_and_the_body() {
        // A port nothing listens on: the request never leaves the router.
        let closed = {
            let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            format!("http://{}", l.local_addr().unwrap())
        };
        for (status, body, want) in [
            ("200 OK", "Cache flushed.", FlushOutcome::Accepted),
            ("200 OK", "", FlushOutcome::Accepted),
            ("200 OK", r#"{"success":true}"#, FlushOutcome::Accepted),
            ("200 OK", r#"{"success":false}"#, FlushOutcome::Refused),
            ("400 Bad Request", "busy", FlushOutcome::Refused),
            // Read in full, then hung up on: it may have run.
            (DROP, "", FlushOutcome::Unknown),
            ("CLOSED", "", FlushOutcome::Refused),
        ] {
            let e = engine(vec![(status, body)], false).await;
            let url = if status == "CLOSED" {
                closed.clone()
            } else {
                e.url.clone()
            };
            let (got_tx, mut got) = mpsc::unbounded_channel();
            let tx = spawn_with(
                reqwest::Client::new(),
                Duration::from_secs(3600),
                Arc::new(Vec::new),
                Arc::new(|_: &FlushJob| true),
                Arc::new(move |job: &FlushJob, outcome: FlushOutcome| {
                    let _ = got_tx.send((job.attempt, outcome));
                }),
            );
            tx.request(job_for("w", &url, 7));
            let got = tokio::time::timeout(WAIT, got.recv())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(got, (7, want), "{status} {body:?}");
        }
    }

    /// A job whose instance was replaced between allocation and dispatch is
    /// not sent at all.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_job_no_longer_current_is_not_sent() {
        let mut e = engine(vec![("200 OK", "")], false).await;
        let tx = spawn_with(
            reqwest::Client::new(),
            Duration::from_secs(3600),
            Arc::new(Vec::new),
            Arc::new(|_: &FlushJob| false),
            Arc::new(|_: &FlushJob, _: FlushOutcome| panic!("nothing was sent")),
        );
        tx.request(job_for("w", &e.url, 1));
        e.no_post(Duration::from_millis(150)).await;
    }

    fn job_for(id: &str, url: &str, attempt: u64) -> FlushJob {
        FlushJob {
            worker_id: id.to_string(),
            attempt,
            url: url.to_string(),
            path: "/flush_cache",
        }
    }

    // ---- P1: a 2xx does not settle a rank that did not clear ----------------

    /// SGLang with two DP ranks, rank 0 clearing and rank 1 refusing: the HTTP
    /// answer is rank 0's 200. Settling every rank on it left rank 1's dead
    /// chain unrepaired for good once one rooted event had landed there.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_dp_flush_answered_200_is_retried_for_the_rank_that_did_not_clear() {
        let (kv, tx) = router(pacing(150, 10_000, 0));
        let mut e = engine(vec![("200 OK", "Cache flushed.")], true).await;
        let w = worker("w", &e.url, "sglang", 1);
        kv.on_worker_added(&w);
        orphan(&kv, &w, 0);
        orphan(&kv, &w, 1);
        pick(&kv, &tx, &w);
        e.post().await;
        root(&kv, &w, 1, 11);
        clear(&kv, &w, 0);
        e.release.notify_one();
        answered(&kv, "w").await;

        orphan(&kv, &w, 1);
        pick(&kv, &tx, &w);
        e.no_post(Duration::from_millis(50)).await; // the cooldown still holds
        tokio::time::sleep(Duration::from_millis(150)).await;
        pick(&kv, &tx, &w);
        e.post().await;
        // This time rank 1 clears too: repaired, and nothing more is asked.
        clear(&kv, &w, 1);
        answered(&kv, "w").await;
        root(&kv, &w, 1, 12);
        orphan(&kv, &w, 1); // the benign eviction race, next to a live anchor
        tokio::time::sleep(Duration::from_millis(200)).await;
        pick(&kv, &tx, &w);
        e.no_post(Duration::from_millis(100)).await;
    }

    /// The other order: rank 0 refuses, so SGLang answers 400, while rank 1
    /// clears. Rank 0 is retried after the short backoff.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_dp_flush_answered_400_is_retried_for_the_rank_that_refused() {
        let (kv, tx) = router(pacing(10_000, 100, 0));
        let mut e = engine(vec![("400 Bad Request", "busy"), ("200 OK", "")], false).await;
        let w = worker("w", &e.url, "sglang", 1);
        kv.on_worker_added(&w);
        orphan(&kv, &w, 0);
        orphan(&kv, &w, 1);
        pick(&kv, &tx, &w);
        e.post().await;
        clear(&kv, &w, 1);
        answered(&kv, "w").await;
        root(&kv, &w, 0, 11);
        orphan(&kv, &w, 0);
        tokio::time::sleep(Duration::from_millis(120)).await;
        pick(&kv, &tx, &w);
        e.post().await;
    }

    /// vLLM 0.25.1 drops the reset's result and answers an empty 200 even when
    /// it refused (requests running). With no clear event, the repair is asked
    /// again on fresh orphans, a cooldown apart -- and gives up after
    /// `MAX_UNCONFIRMED_FLUSHES`, so a lost clear cannot mean a flush every
    /// cooldown forever.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_empty_vllm_200_without_a_clear_is_retried_a_bounded_number_of_times() {
        let (kv, tx) = router(pacing(80, 10_000, 0));
        let mut e = engine(vec![("200 OK", "")], false).await;
        let w = worker("w", &e.url, "vllm", 1);
        kv.on_worker_added(&w);
        orphan(&kv, &w, 1);
        for _ in 0..MAX_UNCONFIRMED_FLUSHES {
            pick(&kv, &tx, &w);
            assert_eq!(e.post().await, "POST /reset_prefix_cache HTTP/1.1");
            answered(&kv, "w").await;
            root(&kv, &w, 1, 11);
            orphan(&kv, &w, 1);
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        pick(&kv, &tx, &w);
        e.no_post(Duration::from_millis(100)).await;
    }

    /// A vLLM build that reports the result says `{"success": false}` under a
    /// 200. That is a refusal: retried after the backoff, not the cooldown.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_200_saying_success_false_is_a_refusal() {
        let (kv, tx) = router(pacing(10_000, 100, 0));
        let mut e = engine(
            vec![
                ("200 OK", r#"{"success":false}"#),
                ("200 OK", r#"{"success":true}"#),
            ],
            false,
        )
        .await;
        let w = worker("w", &e.url, "vllm", 1);
        kv.on_worker_added(&w);
        orphan(&kv, &w, 1);
        pick(&kv, &tx, &w);
        e.post().await;
        answered(&kv, "w").await;
        root(&kv, &w, 1, 11);
        orphan(&kv, &w, 1);
        tokio::time::sleep(Duration::from_millis(120)).await;
        pick(&kv, &tx, &w);
        e.post().await;
    }

    // ---- P2-a: a success is not re-flushed on evidence from before it ------

    /// The flush is out; a rooted store and an orphan from before it are
    /// applied; the flush lands but its clear is lost; the 200 arrives. The
    /// orphan re-armed the ask while the flush was out, and the 200 used to
    /// leave it armed, so the first pick after the cooldown flushed the
    /// now-healthy worker a second time.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_healthy_prefix_is_not_flushed_twice_after_a_rearm_race() {
        let (kv, tx) = router(pacing(50, 50, 0));
        let mut e = engine(vec![("200 OK", "Cache flushed.")], true).await;
        let w = worker("w", &e.url, "sglang", 1);
        kv.on_worker_added(&w);
        orphan(&kv, &w, 0);
        pick(&kv, &tx, &w);
        e.post().await;
        root(&kv, &w, 0, 11);
        orphan(&kv, &w, 0);
        e.release.notify_one();
        answered(&kv, "w").await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        pick(&kv, &tx, &w);
        e.no_post(Duration::from_millis(100)).await;
    }

    // ---- P2-b: an answer belongs to the instance it was sent to -------------

    /// A container restarted in place keeps its `worker_id` and gets a new kv
    /// endpoint. The old process's late 200 used to land on the replacement:
    /// its own repair was settled without a POST, and its cooldown started.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_late_answer_from_a_replaced_instance_does_not_touch_the_replacement() {
        let (kv, tx) = router(pacing(10_000, 100, 0));
        let mut old_e = engine(vec![("200 OK", "Cache flushed.")], true).await;
        let old = worker("w", &old_e.url, "sglang", 1);
        kv.on_worker_added(&old);
        orphan(&kv, &old, 0);
        pick(&kv, &tx, &old);
        old_e.post().await;

        let mut new_e = engine(vec![("400 Bad Request", "busy"), ("200 OK", "")], false).await;
        let new = worker("w", &new_e.url, "sglang", 2);
        kv.on_worker_added(&new);
        orphan(&kv, &new, 0);
        pick(&kv, &tx, &new);
        new_e.post().await; // not held behind the old instance's flush
        answered(&kv, "w").await;
        root(&kv, &new, 0, 12);

        old_e.release.notify_one();
        tokio::time::sleep(Duration::from_millis(50)).await;
        orphan(&kv, &new, 0);
        tokio::time::sleep(Duration::from_millis(100)).await;
        pick(&kv, &tx, &new);
        new_e.post().await; // its own refusal's backoff, not the old 200's cooldown
    }

    // ---- P2-c: an ask that is not sent is neither lost nor owed ------------

    /// B's first ask comes inside the fleet stagger. It used to be consumed by
    /// the pick and dropped by the actor, so B waited for a fresh orphan.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_ask_held_by_the_fleet_stagger_is_sent_when_its_turn_comes() {
        let (kv, tx) = router(pacing(10_000, 10_000, 150));
        let mut ea = engine(vec![("200 OK", "")], false).await;
        let mut eb = engine(vec![("200 OK", "")], false).await;
        let a = worker("a", &ea.url, "sglang", 1);
        let b = worker("b", &eb.url, "sglang", 2);
        kv.on_worker_added(&a);
        kv.on_worker_added(&b);
        orphan(&kv, &a, 0);
        orphan(&kv, &b, 0);
        pick(&kv, &tx, &a);
        ea.post().await;
        pick(&kv, &tx, &b);
        eb.no_post(Duration::from_millis(50)).await;
        tokio::time::sleep(Duration::from_millis(150)).await;
        pick(&kv, &tx, &b); // no new orphan: the held ask itself goes
        eb.post().await;
    }

    /// The other half: B's held ask was never sent, so B owes nothing. B then
    /// anchors normally, and an orphan whose parent B was seen to evict is the
    /// benign race -- it used to flush B's live cache, B's first flush ever.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_benign_orphan_after_an_ask_that_was_never_sent_flushes_nothing() {
        let (kv, tx) = router(pacing(0, 0, 150));
        let mut ea = engine(vec![("200 OK", "")], false).await;
        let mut eb = engine(vec![("200 OK", "")], false).await;
        let a = worker("a", &ea.url, "sglang", 1);
        let b = worker("b", &eb.url, "sglang", 2);
        kv.on_worker_added(&a);
        kv.on_worker_added(&b);
        orphan(&kv, &a, 0);
        pick(&kv, &tx, &a);
        ea.post().await;
        orphan(&kv, &b, 0);
        pick(&kv, &tx, &b);
        root(&kv, &b, 0, 11); // stores 111
        feed(
            &kv,
            &b,
            0,
            vec![M::Array(vec![
                M::from("BlockRemoved"),
                M::Array(vec![M::from(111u64)]),
            ])],
        );
        feed(&kv, &b, 0, vec![store(15, Some(111), 12)]);
        root(&kv, &b, 0, 13);
        tokio::time::sleep(Duration::from_millis(150)).await;
        pick(&kv, &tx, &b);
        eb.no_post(Duration::from_millis(100)).await;
    }

    /// Refused, then the old chain orphans during the backoff and a pick comes
    /// along. That pick used to consume the ask and the actor drop it, so
    /// after the backoff nothing was sent until yet another orphan. Then the
    /// retry lands and the worker is left alone.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_ask_held_by_the_backoff_is_sent_after_it_and_the_repair_completes() {
        let (kv, tx) = router(pacing(100, 150, 0));
        let mut e = engine(
            vec![("400 Bad Request", "busy"), ("200 OK", "Cache flushed.")],
            false,
        )
        .await;
        let w = worker("w", &e.url, "sglang", 1);
        kv.on_worker_added(&w);
        orphan(&kv, &w, 0);
        pick(&kv, &tx, &w);
        e.post().await;
        answered(&kv, "w").await;
        root(&kv, &w, 0, 11);
        orphan(&kv, &w, 0);
        pick(&kv, &tx, &w);
        e.no_post(Duration::from_millis(50)).await;
        tokio::time::sleep(Duration::from_millis(150)).await;
        root(&kv, &w, 0, 12);
        pick(&kv, &tx, &w);
        e.post().await;
        clear(&kv, &w, 0);
        answered(&kv, "w").await;
        root(&kv, &w, 0, 13);
        orphan(&kv, &w, 0);
        tokio::time::sleep(Duration::from_millis(150)).await;
        pick(&kv, &tx, &w);
        e.no_post(Duration::from_millis(100)).await;
    }

    /// An engine with no flush endpoint is left alone rather than sent a POST
    /// that 404s and reads as a refusal to retry forever.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_engine_with_no_flush_endpoint_is_never_posted_to() {
        let (kv, tx) = router(pacing(0, 0, 0));
        let mut e = engine(vec![("200 OK", "")], false).await;
        let w = worker("w", &e.url, "atom", 1);
        kv.on_worker_added(&w);
        orphan(&kv, &w, 0);
        for _ in 0..3 {
            pick(&kv, &tx, &w);
        }
        e.no_post(Duration::from_millis(100)).await;
    }

    // ---- round 2 of the review ----------------------------------------------

    /// The cap is per fault, not per orphan. Giving up returned the rank to
    /// `Idle`, and the very next orphan of the same dead chain (`applied` still
    /// 0) opened a new repair with a fresh budget: a flush per cooldown,
    /// forever, on one fault. Only a clear (or a new instance) starts over.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_same_chain_gets_no_new_budget_after_giving_up() {
        let (kv, tx) = router(pacing(0, 0, 0));
        let mut e = engine(vec![("200 OK", "")], false).await;
        let w = worker("w", &e.url, "vllm", 1);
        kv.on_worker_added(&w);
        for _ in 0..MAX_UNCONFIRMED_FLUSHES {
            orphan(&kv, &w, 0);
            pick(&kv, &tx, &w);
            e.post().await;
            answered(&kv, "w").await;
        }
        for _ in 0..3 {
            orphan(&kv, &w, 0);
            pick(&kv, &tx, &w);
        }
        e.no_post(Duration::from_millis(100)).await;
        // The rank clears (an operator, an engine-side flush): a new fault
        // after that gets the full budget again.
        clear(&kv, &w, 0);
        orphan(&kv, &w, 0);
        pick(&kv, &tx, &w);
        e.post().await;
    }

    /// A worker re-registered as NATS-only (same kv metadata) has no HTTP route
    /// from here. The flush target was cached from the first registration, so
    /// it was still POSTed to over HTTP.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_worker_moved_to_nats_is_not_flushed_over_http() {
        let (kv, tx) = router(pacing(0, 0, 0));
        let mut e = engine(vec![("200 OK", "")], false).await;
        let w = worker("w", &e.url, "sglang", 1);
        kv.on_worker_added(&w);
        let mut nats = (*w).clone();
        nats.request_transport = "nats".into();
        let nats = Arc::new(nats);
        kv.on_worker_added(&nats);
        orphan(&kv, &nats, 0);
        pick(&kv, &tx, &nats);
        e.no_post(Duration::from_millis(150)).await;
    }

    /// Discovery updates the kv view before it swaps the routing snapshot, so
    /// a pick can hold the previous `Worker` of the same id. It allocated an
    /// attempt from the new registration and POSTed to the old one's URL; the
    /// answer then counted for the new instance.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_pick_holding_an_old_snapshot_flushes_the_registered_worker() {
        let (kv, tx) = router(pacing(0, 0, 0));
        let mut old_e = engine(vec![("200 OK", "")], false).await;
        let mut new_e = engine(vec![("200 OK", "")], false).await;
        let old = worker("w", &old_e.url, "sglang", 1);
        let new = worker("w", &new_e.url, "sglang", 1);
        kv.on_worker_added(&old);
        kv.on_worker_added(&new);
        orphan(&kv, &new, 0);
        pick(&kv, &tx, &old); // the stale snapshot's Worker
        new_e.post().await;
        old_e.no_post(Duration::from_millis(100)).await;
    }

    /// The engine read the whole POST and the connection then dropped: the
    /// flush may well have run. That is not a refusal -- treating it as one
    /// retried on the 30 s backoff, outside the unconfirmed budget.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_flush_lost_after_delivery_is_not_retried_on_the_refusal_backoff() {
        let (kv, tx) = router(pacing(10_000, 50, 0));
        let mut e = engine(vec![(DROP, "")], false).await;
        let w = worker("w", &e.url, "sglang", 1);
        kv.on_worker_added(&w);
        orphan(&kv, &w, 0);
        pick(&kv, &tx, &w);
        e.post().await;
        answered(&kv, "w").await;
        root(&kv, &w, 0, 11);
        orphan(&kv, &w, 0);
        tokio::time::sleep(Duration::from_millis(100)).await;
        pick(&kv, &tx, &w);
        e.no_post(Duration::from_millis(100)).await;
    }

    // ---- the tick -------------------------------------------------------------

    /// Seen live (Qwen3 PD, SGLang 0.5.22): every flush during traffic was
    /// refused (SGLang flushes only with an idle scheduler), and once traffic
    /// stopped -- when a flush would finally succeed -- nothing was retried,
    /// because only a pick handed an ask over. The tick retries on its own,
    /// and the clear that answers it closes the repair.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_refused_repair_is_retried_by_the_tick_with_no_picks() {
        let (kv, tx) = router(pacing(10_000, 100, 0));
        let mut e = engine(
            vec![("400 Bad Request", "busy"), ("200 OK", "Cache flushed.")],
            false,
        )
        .await;
        let w = worker("w", &e.url, "sglang", 1);
        kv.on_worker_added(&w);
        orphan(&kv, &w, 0);
        pick(&kv, &tx, &w); // the last pick there will be
        e.post().await;
        answered(&kv, "w").await;
        orphan(&kv, &w, 0); // the old chain still orphans
        e.no_post(Duration::from_millis(50)).await; // inside the backoff
        e.post().await; // no pick: the tick sent it
        clear(&kv, &w, 0);
        answered(&kv, "w").await;
        root(&kv, &w, 0, 11);
        orphan(&kv, &w, 0); // benign, next to the new anchor
        e.no_post(Duration::from_millis(200)).await;
        assert!(kv.take_flush_request("w").is_none(), "the repair is closed");
    }

    /// The tick only delivers what the evidence asks for: a healthy worker,
    /// eviction races and all, is never flushed by it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_healthy_worker_gets_no_flush_from_the_tick() {
        let (kv, _tx) = router(pacing(0, 0, 0));
        let mut e = engine(vec![("200 OK", "")], false).await;
        let w = worker("w", &e.url, "sglang", 1);
        kv.on_worker_added(&w);
        root(&kv, &w, 0, 11);
        orphan(&kv, &w, 0);
        root(&kv, &w, 1, 12);
        orphan(&kv, &w, 1);
        e.no_post(Duration::from_millis(200)).await;
    }

    #[tokio::test]
    async fn request_never_blocks_and_survives_a_dead_actor() {
        let (tx, rx) = mpsc::unbounded_channel();
        let req = FlushRequests { tx };
        drop(rx); // actor gone
                  // The policy calls this from the pick path; it must not panic or block
                  // when nobody is listening.
        req.request(job_for("w", "http://x:1", 1));
    }
}
