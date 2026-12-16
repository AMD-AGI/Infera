# KV-aware routing

```{admonition} One-pager
:class: tip
**What:** route each request to the worker that already has its prompt prefix
cached. **Why:** skip recomputing the shared prefix → lower TTFT, higher
throughput. **Cost:** the server subscribes to each worker's KV-cache events.
```

```{graphviz}
digraph kv_aware {
  rankdir=LR; bgcolor="transparent";
  node [shape=box style="rounded,filled" fillcolor="#eef2f7" color="#5577cc" fontname="Helvetica,Arial,sans-serif" fontsize=11 margin="0.2,0.12"];
  edge [fontname="Helvetica,Arial,sans-serif" fontsize=10];

  REQ [label="Request\nprompt + shared prefix"];
  RTR [shape=diamond style=filled fillcolor="#fff3cd" color="#caa300"
       label="Router\nscore each worker:\ncost = overlap × miss-blocks + load"];
  W0  [label="Worker 0\nalready caches the prefix" fillcolor="#e2efdd" color="#6a9a4a"];
  W1  [label="Worker 1\ncold" fillcolor="#f4f4f4" color="#999999"];
  HIT [label="Prefix cache HIT\nlow TTFT" fillcolor="#e2efdd" color="#6a9a4a"];

  REQ -> RTR;
  W0 -> RTR [label="KV-cache events" style=dashed color="#8a8a8a"];
  W1 -> RTR [label="KV-cache events" style=dashed color="#8a8a8a"];
  RTR -> W0 [label="lowest cost =\nbest prefix overlap" penwidth=1.8 color="#5577cc"];
  W0 -> HIT;
}
```

## The idea

Many workloads share long prefixes — a fixed system prompt, a RAG document, a
growing chat history. If two requests with the same prefix land on *different*
workers, the second one recomputes a prefix the first already cached. KV-aware
routing sends them to the **same** worker so the prefix is a cache hit.

## How it picks

Each worker streams **KV-cache events** to the server, which mirrors that
worker's cached-block set. For an incoming request the router scores every
worker:

```text
cost(w) = overlap_weight × (request_blocks − cache_hits(w)) + active_blocks(w)
```

- `request_blocks − cache_hits(w)` — how many prompt blocks worker *w* would
  have to compute from scratch (lower = better cache locality).
- `active_blocks(w)` — distinct in-flight prompt blocks on *w* (shared prefixes
  counted once); a load term so a hot worker isn't overwhelmed.
- `overlap_weight` (`--kv-overlap-weight`, default `1.0`) — the dial between
  **cache locality** (raise it → lower TTFT) and **load balance** (lower it →
  steadier ITL under load). At `0` the cache term drops out entirely and routing
  is pure load balance.

The worker with the lowest cost wins.

```{admonition} Worked example
:class: note
A 10-block prompt with `--kv-overlap-weight 1.0`:

| Worker | cache hits | miss blocks (10 − hits) | active blocks | cost |
|---|---:|---:|---:|---:|
| **W0** — caches the prefix | 8 | 2 | 6 | `1.0 × 2 + 6` = **8** |
| **W1** — cold | 0 | 10 | 1 | `1.0 × 10 + 1` = **11** |

W0 wins: skipping 8 blocks of prefill beats being a little busier. Raise the
weight and W0 wins by more; set it to `0` and only `active_blocks` counts.
```

### Tuning prefill vs decode separately (PD)

Under [PD disaggregation](pd_disaggregation.md) the two sides want *opposite*
routing. Prefill benefits enormously from a prefix cache hit (it's the whole
cost of prefill), while decode should mostly balance load. So the router takes
**per-role** overlap weights that override the global `--kv-overlap-weight`:

| Flag | Typical | Effect |
|---|---|---|
| `--kv-prefill-overlap-weight` | `20.0` | strongly prefer the prefill worker that already caches the prefix |
| `--kv-decode-overlap-weight` | `2.0` | mild locality on decode; mostly route by load |

Leave them unset to fall back to the single `--kv-overlap-weight` for both.

## Multimodal (image) affinity

Vision/audio requests can't use the block-hash cache locality above: the router
tokenizes **text only**, and the image-placeholder token id is identical no
matter which image was sent — so two requests with the same surrounding text but
different images hash to the same blocks. Trusting that would serve one image's
KV for another (silent corruption).

So when a request carries image content the kv-aware policy drops the text
overlap term and routes by **image affinity** instead. It derives a stable key
per image — `XXH3` of the image *reference*: the `http(s)` URL, or the whole
`data:` URI whose base64 payload content-hashes the bytes — and keeps a small
per-worker LRU of the images each worker recently served. A repeat image is
drawn back to the worker already holding its warm vision/prefix cache; an unseen
image has no affinity and falls back to load balance.

This is **engine-agnostic** — the key indexes the router's *own* image→worker
map, never the engine's KV hashes — so SGLang, vLLM and ATOM share one code
path. Under [PD disaggregation](pd_disaggregation.md) it applies in the
**prefill** pool (the image is encoded during prefill); decode routes by load.

**No extra configuration.** It's part of `--router-policy kv-aware` and kicks in
automatically whenever a request body carries `image_url` / `image` /
`input_audio` blocks (OpenAI or Anthropic shape) or a top-level `images` list.
The pick log shows it:

```text
pick policy=kv-aware role=prefill picked=<worker> mm_images=1 mm_affinity_hits=1
```

`mm_images` is how many images the request carried; `mm_affinity_hits` is how
many of them the chosen worker already held — `0` on the first request for a
given image, `≥1` once that worker is warm. A runnable PD demo lives in
[`examples/vlm_pd_mm_routing`](https://github.com/AMD-AGI/Infera/tree/main/examples/vlm_pd_mm_routing).

## Turn it on

Two halves: events on the **workers**, the policy on the **server**. The
examples use the no-broker dev flags (`--discovery-backend etcd
--request-transport http --kv-event-transport zmq`); see the
[Quickstart](../getting_started/quickstart.md) for why, and drop them to use the
production NATS+k8s defaults.

::::{tab-set}

:::{tab-item} SGLang
```bash
python -m infera.engine.sglang \
  --model-path <model> --port 30000 --host 0.0.0.0 \
  --page-size 16 --enable-kv-events \
  --etcd-endpoint <etcd>:2379 \
  --discovery-backend etcd --request-transport http --kv-event-transport zmq
```
:::

:::{tab-item} vLLM
```bash
python -m infera.engine.vllm \
  --model <model> --port 30000 --host 0.0.0.0 \
  --block-size 16 --enable-kv-events \
  --etcd-endpoint <etcd>:2379 \
  --discovery-backend etcd --request-transport http --kv-event-transport zmq
```
:::

::::

```bash
# server
python -m infera.server --port 8000 --etcd-endpoint <etcd>:2379 \
  --router-policy kv-aware \
  --router-tokenizer-path Qwen/Qwen3-0.6B \
  --kv-overlap-weight 1.0 \
  --discovery-backend etcd --request-transport http --kv-event-transport zmq
```

```{important}
The block/page size must match across the fleet and the router (16 is the
canonical value). The router tokenizes the prompt and hashes it into blocks
with a chained XXH3-64 — the tokenizer it uses is `--router-tokenizer-path`.
```

## Verify it's working

```bash
# the router's mirrored view of one worker's cache
curl localhost:8000/v1/admin/cache-view/0.0.0.0:30000
# → {"worker_id":"0.0.0.0:30000","block_count":47}
```

Send two requests with the same long prefix and watch the second one's TTFT drop
and `block_count` stay flat (it reused, didn't re-add).

## When to use it

- **Yes:** shared system prompts, RAG over repeated documents, multi-turn chat,
  agentic loops with a growing prefix.
- **Less so:** every request is unique and short — there's no prefix to hit, so
  plain round-robin balances load just as well at lower overhead.

## Environment variables

KV-aware routing is configured by **flags** (`--router-policy`,
`--kv-overlap-weight`, `--kv-event-transport`); the token prefix cache below has
its own env vars. The one env var that
affects whether the prefix cache it relies on persists:

| Env | Value | Why it matters here |
|---|---|---|
| `PYTHONHASHSEED` | `0` | On vLLM, required for stable block hashes — without it cross-restart prefix hits are zero, defeating the routing win. |

Full list on the [environment variables](../reference/environment.md) page.

## DeepSeek-V4.1 (Rust)

SGLang (0.5.23 and later) renders DeepSeek-V4.1 chat through `deepseek-recipe`,
and two engine environment variables no request shows decide its first block:
`SGLANG_DEFAULT_THINKING` (in thinking mode every prompt opens with a
`<｜System｜>Reasoning Effort: …` line) and `SGLANG_DSV41_REASONING_EFFORT`.
Give the router the workers' values:

| Engine env | Router flag | Router env |
|---|---|---|
| `SGLANG_DEFAULT_THINKING=1` | `--kv-default-thinking` | `INFERA_KV_DEFAULT_THINKING` |
| `SGLANG_DSV41_REASONING_EFFORT=high` | `--kv-dsv41-reasoning-effort high` | `INFERA_KV_DSV41_REASONING_EFFORT` |

Unset matches an engine with both unset. The model is detected from
`config.json` (`model_type: deepseek_v41` or a `DeepseekV41` architecture) or
`INFERA_KV_CHAT_ENCODING=dsv41`.
The router hashes DeepSeek-V4.1 requests only for workers whose render probe
passed on an SGLang with the recipe path (a release from 0.5.23, or a nightly
built from 2026-10-25); older builds, including Infera's default
`0.5.22.dev20261018` image, tokenize differently and are routed on load
(`infera_router_render_parity` 0, or -1 when the version cannot be read).
The golden prompts cover sglang 0.5.23 (`6be0d75ae0`, `deepseek-recipe` 0.2.0)
and 1.0 (`5d521f0d2a`, `sgl-deepseek-recipe` 0.2.1). DeepSeek-V4.1 workers on
other engines (vLLM, ATOM) are never probed, so they are routed on load.
Requests whose render the router does not reproduce exactly are also routed on
load: `/v1/responses` (so `/v1/responses/input_tokens` answers 503), `reasoning` or
`thinking` request fields, a numeric-string `reasoning_effort`, images, prefix
continuation, tasks, JSON response formats, strict tools, unnamed tool calls (1.0
refuses them), and tool schemas with a non-standard `type`.

## Token prefix cache (Rust)

To hash a prompt the router renders the chat template and tokenizes the whole
prompt, on the request path, before it picks a worker. That costs about 1.5 µs
per token on one core: 15 ms at 10k tokens, 0.2 s at 130k, 0.7 s at 500k. A
multi-turn or agentic request repeats the conversation so far, so most of that
work was already done for the previous request.

The Rust router keeps the token ids of recent prompts and encodes only the text
after the longest cached prefix. It is on by default with `--router-policy
kv-aware` and a Hugging Face `tokenizer.json`; the DeepSeek-V4 and tiktoken
encoders do not use it. Turn it off with `--no-kv-token-cache`:

```bash
python -m infera.server --router-backend rust --router-policy kv-aware \
  --router-tokenizer-path /path/to/model --no-kv-token-cache
```

- **Where it cuts.** Only right before a special token that the chat template
  emits (a role marker such as `<|user|>`). The tokenizer always splits there,
  so the ids before the cut do not depend on the text after it. A prompt with
  no such token is encoded in full.
- **Checked, not trusted.** The first 8 checks and then every 64th hit are
  compared with a full encode on a background thread, one at a time, so no
  request waits for a check. A hit that comes up while a check is running is
  not checked, so under load the rate is lower than one in 64. One mismatch turns the cache off for the process,
  and the router goes back to encoding every prompt in full. Tokenizers that
  truncate, pad or use BPE dropout never get a cache.
- **Memory.** Usually one entry per live conversation, 4 bytes per token,
  evicted least recently used. A conversation whose earlier turns render
  differently on a later request (a context reset, a template that rewrites
  history) leaves its old entry behind until it is evicted. The budget is a ceiling: memory is used as prompts
  arrive. Leave room for it in the router's memory limit, plus one extra copy
  of the tokenizer for the background checks.

The cache changes only how the router computes the ids it hashes. The request
is forwarded as before and the workers tokenize it themselves.

| Env (router process) | Default | Meaning |
|---|---|---|
| `INFERA_KV_TOKEN_CACHE` | `true` | `false` (or `0`, `no`, `off`) turns the cache off; `--kv-token-cache` / `--no-kv-token-cache` win over it |
| `INFERA_KV_TOKEN_CACHE_MB` | `2048` | memory budget in MiB; `0` also turns the cache off |
| `INFERA_KV_TOKEN_CACHE_VERIFY_EVERY` | `64` | check every N-th hit against a full encode; `0` checks only the first 8 |

Set them in the environment of `python -m infera.server --router-backend rust`;
the router binary inherits them. Run directly, the binary also takes
`--kv-token-cache true|false`, `--kv-token-cache-mb` and
`--kv-token-cache-verify-every`.

`/metrics` exposes `infera_router_token_cache_requests_total{result}` (`hit`,
`miss`, `bypass`), `infera_router_token_cache_tokens_total{source}` (`cached`,
`encoded`: the hit rate is `cached / (cached + encoded)`),
`infera_router_token_cache_verifications_total{result}` (`ok`, `mismatch`)
and `infera_router_token_cache_bytes`.

The Rust router tokenizes a request once, before it picks a worker. A body
larger than `--tokenizer-inline-max-bytes` (16384) is tokenized off the async
runtime, at most `--tokenizer-threads` at a time, so a long cold prompt does
not hold up other requests. `infera_router_tokenize_seconds{exec}` (`inline`,
`pool`) times it, and `infera_router_dispatch_wait_seconds{router}` (`mixed`,
`disagg`) is the whole time a request spends in the router before its first
upstream attempt: parse, tokenize, pick and body rewrite.

## Related

- [Routing & transport](routing_and_transport.md) — all policies + the event
  transport.
- [KV-Cache Offload](kv_cache_offload.md) — keep prefixes warm even *below* the
  worker's GPU cache.

## Optional Decode input-demand routing (Rust)

The Rust router can select Decode workers/ranks by the input-token demand of
in-flight requests. It defaults to `off` and requires `--router-policy kv-aware`.

```bash
# Add to the existing entrypoint configuration.
RUST_LOG=info,infera_router::decode_demand=debug \
python -m infera.server --router-backend rust --router-policy kv-aware \
  --router-tokenizer-path /path/to/model --decode-input-demand shadow
```

Keep the deployment's discovery, transport and tokenizer/template options.
Without the flag the Rust router reads `INFERA_DECODE_INPUT_DEMAND`; the Python
backend ignores that variable.

| Mode | Selection and overhead |
|---|---|
| `off` | Original routing; no input-token counting or reservations |
| `shadow` | Original selection plus demand bookkeeping, a suggested target and decision metrics |
| `on` | Select the lowest projected input demand |

For a candidate target, the projected demand is its in-flight input tokens plus
this request's input tokens times `n` (an invalid `n` counts as 1). Equal costs
use original load as the tie-break, then candidate order. The chosen target keeps
normal block/cache bookkeeping. Prefill and aggregated/Mixed selection are
unchanged. Decode input length needs neither KV block metadata nor Decode radix.

A request is rendered and tokenized at most once per worker template variant:
its Prefill and Decode picks share the result. The count is exact unless the
request is multimodal or the worker is known to render differently (its
render-parity probe diverged); then the router's own count is an estimate. A
worker whose render has not been, or cannot be, checked counts as exact. When the
router cannot tokenize a request at all, it estimates string bytes / 4, skipping
inline binary payloads (`data:` URLs and `data` fields such as base64 images or
audio). Estimates take part in selection like exact counts. Debug events
(`infera_router::decode_demand`) show the candidates' projected tokens, the
original choice, the suggestion and the actual choice, without prompt or session
text.

Selection and reservation share one short mutex critical section. The reservation
moves from the pick into the PD response guard and is released exactly once, on
response EOF, cancellation, failure or an abandoned pick; release never panics.
With `--pd-prefill-guard-release completion` it stays on the Decode guard
after Prefill's load is released. Live reservations survive a worker leaving
discovery, so late completions cannot subtract from a newly recreated entry.
State is local to one router process.

With `--session-affinity both`, a request whose session is already bound keeps
its Decode rank and is still booked; demand only chooses a session's first target
or its replacement. Use `--session-affinity prefill` to balance every Decode pick
on demand.

`/metrics` exposes `infera_router_decode_demand_tokens{target}`, the in-flight
input tokens per Decode route key, and
`infera_router_decode_demand_decisions_total{mode,input,agrees}`, where `input`
is `exact` or `estimated` and `agrees` says whether the suggestion matched the
original policy.

Only input tokens are counted. In a GLM-5.2 AgentX workload a request averaged
about 112k input and 930 output tokens, so input dominates the KV a Decode rank
holds and the context each decode step reads. Generated-token growth, compute and
capacity differences are not modeled; for long-output workloads, track generated
tokens as they arrive rather than reserving `max_tokens` up front. This is not
physical KV allocation either: shared prefixes count once per request, backend
reclamation lag is ignored, and there is no hard admission limit. Start with
homogeneous Decode targets; Radix/HiCache reuse can make the estimate
conservative.

In a P8D4 GLM-5.2 AgentX run with Prefill-only session affinity, an earlier
implementation of this policy evened KV occupancy across the Decode ranks and cut
the mean Decode allocation wait from 10.5 s to 3.3 s. That run also moved to
different nodes, so its throughput change is not attributable to demand routing
alone.

### Request-count weight

Under DP attention every decode step waits for the busiest rank, and that rank's
step time grows with its request count as well as its context. Token-only demand
evens the context but can leave one rank with many short requests.
`--decode-request-weight W` (or `INFERA_DECODE_REQUEST_WEIGHT`; requires
`--decode-input-demand shadow|on`) changes a candidate's cost to

    in-flight input tokens + this request's tokens + W × requests the target holds

where held requests are the reservations above (booked at the pick, released at
response EOF, cancellation or failure). `W = 0`, the default, is token-only
demand. Dynamo's `router-decode-active-request-weight` scores Decode workers the
same way (`decode blocks + weight × active requests`).

Choose `W` as the context, in tokens, that costs one decode step as much as one
more request on the busiest rank. A least-squares fit of step time against the
busiest rank's requests and tokens (3 s bins of the Decode log) gave about 1.05M
for GLM-5.2 1P1D C88 on SGLang v0.5.22 and 0.17-0.19M for 2P1D C176 on v0.5.21.
On that 1P1D C88 deployment, `W = 1000000` raised p90 interactivity from 55.7 to
79.6 at the same throughput and raised TTFT (mean +15%), because context spreads
less evenly; see `examples/sglang_2p1d_glm5.2/README.md`.

`/metrics` adds `infera_router_decode_demand_requests{target}`, the held
requests per Decode route key.

## Router-side tokenization (Rust)

`--router-tokenize on` (Rust backend, any `--router-policy`; needs
`--router-tokenizer-path`) makes the router tokenize each chat request once and
send the ids to SGLang, so the engine skips its own chat-template render and
tokenization:

- `/v1/chat/completions` gains `input_ids` next to `messages` (SGLang ≥ 0.5.13
  still reads `messages`, `tools` and `chat_template_kwargs` for stop handling,
  tool-call constraints and output parsing). In PD both legs receive the
  prefill worker's ids. `/v1/completions` is never rewritten: a worker
  started with a completion template (FIM) formats the prompt text before
  tokenizing it, which a token prompt would bypass.
- Tokenization runs before the picks, inline for small bodies and on a bounded
  blocking pool for large ones, and kv-aware hashes the same ids.
- Encoding goes through the kv-aware token prefix cache (`--kv-token-cache`,
  shared with kv-aware hashing): a multi-turn conversation only encodes what
  follows the deepest cached special token. If its background check ever
  catches a wrong hit, the cache turns itself off and forwarding stops
  (`reason="token_cache_mismatch"`); routing continues.
- Ids go only to SGLang workers the render probe CONFIRMED
  (`infera_router_render_parity == 1`) and whose reported version (≥ 0.5.13)
  consumes chat `input_ids` — in PD both legs — for text-only chat with string
  content, canonical lower-case roles, assistant tool-call arguments that are
  JSON objects, and no forced `tool_choice`, and only where SGLang hands its
  chat template the body as sent. Everything SGLang rewrites first goes out
  unchanged: `reasoning_effort` (top level or in `chat_template_kwargs`),
  `reasoning` / `thinking` objects, a trailing assistant message (made a user
  turn, or a continued prefix), any `continue_final_message` other than
  `false`, message fields its message models drop or do not declare (a
  `name` on a user message, explicit nulls, `prefix`), message-level `tools`,
  tool results out of `tool_calls` order, and GLM-5.3 templates (rendered in
  Python by SGLang ≥ 0.5.23). So do unverified or diverged workers, an
  instance whose probe has not finished (a restart behind the same worker id
  voids its predecessor's result), multimodal, client-supplied ids, a chat
  body that also carries a `prompt`, `/v1/responses`, and the DeepSeek-V4 /
  DeepSeek-V4.1 / Kimi-K3 native encoders.
- Over NATS, a body the ids would grow past the broker's `max_payload` keeps
  its original form (`reason="transport_payload_limit"`; in PD for both legs).
- An explicit `--router-tokenize off` on the Python launcher also clears
  `$INFERA_ROUTER_TOKENIZE` for the router process.

`/metrics`: `infera_router_tokenize_seconds{exec}`,
`infera_router_tokenize_forward_total{decision,reason}` (the `reason` label
names why a body was left unchanged). The TTFT effect depends on how much of it
is engine-side tokenization for the workload; measure it per deployment.
