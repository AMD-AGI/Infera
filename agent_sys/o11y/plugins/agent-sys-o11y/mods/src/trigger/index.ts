// T — the trigger mod of plugin agent-sys-o11y (design §7): activation, the root pin, the tick, and the
// wiring of the registry normaliser, the schedule, the counters, the spawner and the collector health.
// Active only in a fleet's main session. Imports only the protocol layer and its own modules.
import { P, currentMain, disabled, mainAllowed, configDirOf, fleetDirOf, loadConfig, newId, nowIso, pinPath, prefixOf, readDoc, readEnv, writeDoc, type ConfigState, type Env } from '../../../protocol/ts/index.ts'
import { aliveOf, normalise, type RegCtx } from './registry.ts'
import { dueKick, fresh, isPending, kickText, pickCandidate, questionText, type Pending, type PromptKind, type Schedule } from './schedule.ts'
import { count, type Counts, type JobKind } from './counters.ts'
import { request, resetRequests, type SpawnCtx } from './spawn.ts'
import { sample, sweep } from './otel_health.ts'
import { ROTATE_BYTES } from '../../../protocol/ts/detach.ts'

const UPDATE_CMD = 'as_update_dashboard' // the user asks for a dashboard refresh now (ledger, then the jobs)
const REGISTRY_TICK_MS = 30_000
const WRITER = 'state/trigger.writer.json' // the fleet's single-writer lease: proc "<pid>:<process start>"

// state/trigger.json: seq numbers the trigger_fire records; asked lists the sessions already asked about.
interface State { v: 1; session_id: string; seq: number; schedule: Schedule; next_slow_at: number; counts: Counts; pending: Pending | null
  retry: { kind: PromptKind; text: string; subject?: string } | null; asked: string[]; dead_since: Record<string, number> }

let sessionId = '', active = false, env: Env = {}
let reg: RegCtx | null = null, spawnCtx: SpawnCtx | null = null, cfgState: ConfigState | null = null, st: State | null = null
let pendingLive = false // false: the pending entry was restored from disk and its promise is gone
let ticker: { cancel(): void } | null = null
let started: any = null // the record of the prompt whose turn is running
let lastRegistry = '', writer = false, claiming = false, myProc = '', chain: Promise<unknown> = Promise.resolve()
let sweepCtx: SpawnCtx | null = null // outlives stop(): the collector sweep needs no consent
const childPins = new Set<string>()
const held: [JobKind, string][] = []

const cfg = () => cfgState!.cfg
const abs = (rel: string) => `${reg!.fleet}/${rel}`
const serial = (fn: () => Promise<unknown>) => (chain = chain.then(fn).catch(() => {})) // writes go one at a time

function saveState($: any) {
  if (!writer) return
  const snap = JSON.parse(JSON.stringify(st))
  return serial(() => writeDoc($, abs(P.triggerState), snap))
}

function fire($: any, kind: PromptKind, outcome: string, x: { detail?: string; text?: string; subject?: string } = {}) {
  const seq = ++st!.seq
  const rec = {
    v: 1, id: newId('trig'), ts: nowIso(), seq, kind, outcome, session_id: sessionId,
    ...(x.detail ? { detail: x.detail.slice(0, 500) } : {}), ...(x.text ? { text: x.text } : {}), ...(x.subject ? { subject_session_id: x.subject } : {}),
    counters: { tool_calls: st!.counts.tool_calls, turns: st!.counts.turns, kicks: st!.schedule.kicks },
    writer: { session_id: sessionId, role: 'main', source: 'detected' },
  }
  return writeFire($, rec)
}
function writeFire($: any, rec: any): Promise<any> {
  return serial(() => writeDoc($, abs(`${P.triggers}/${String(rec.seq).padStart(8, '0')}.json`), rec)).then(() => rec)
}

async function reloadConfig($: any) {
  const before = cfgState?.cfg.kick.interval_s
  cfgState = await loadConfig($, abs(P.config('trigger')), 'config.trigger', cfgState)
  if (cfgState.report) $.ui.log(`o11y: config/trigger.json not applied, the previous config stays: ${cfgState.report}`)
  // a new kick interval applies now, not after the kick scheduled with the old one
  if (st && before !== undefined && cfg().kick.interval_s !== before) st.schedule.next_kick_at = Math.min(st.schedule.next_kick_at, Date.now() + cfg().kick.interval_s * 1000)
}

async function submit($: any, kind: PromptKind, text: string, subject?: string, detail?: string) {
  if (!active || !(await stillActive($))) return
  st!.pending = { kind, submitted_at: Date.now(), ...(subject ? { subject } : {}) }
  pendingLive = true
  // not awaited: it resolves when the new turn starts; that turn's completion is added to the record
  const sent = fire($, kind, 'submitted', { text, subject, detail })
  const current = st
  $.prompt.submit({ text }).then(
    (r: any) => current === st && (r?.drop ? ((st!.retry = { kind, text, subject }), fire($, kind, 'refused', { detail: String(r.drop), subject })) : void sent.then((rec) => (started = rec))),
    (err: any) => current === st && fire($, kind, 'failed', { detail: String(err?.message ?? err), subject }),
  ).finally(() => { if (current === st) return (st!.pending = null), saveState($) })
  await sent
}

const taskBook = () => (cfg().task_book.startsWith('/') ? cfg().task_book : `${reg!.launchDir}/${cfg().task_book}`)

async function prompts($: any, now: number, sessions: any[], candidates: any[]) {
  const due = dueKick(st!.schedule, cfg(), now)
  if (due) {
    st!.schedule = due.next
    if (isPending(st!.pending, pendingLive, now, cfg())) await fire($, due.kind, 'skipped_pending', { detail: `${st!.pending!.kind} pending since ${nowIso(st!.pending!.submitted_at)}` })
    else await submit($, due.kind, kickText(due.kind as 'kick' | 'packup', cfg(), taskBook(), sessions))
  }
  if (!st) return
  const c = pickCandidate(candidates, st.asked)
  if (c && !isPending(st!.pending, pendingLive, now, cfg())) {
    st!.asked.push(c.sid)
    await submit($, 'question', questionText(c), c.sid)
  }
}

// /as_update_dashboard: the session updates its ledger (an update prompt, relayed to its children) while the
// jobs read what is there now; they run again when that turn ends, so the display shows what it wrote.
async function updateDashboard($: any) {
  const say = (text: string) => ({ text: `/${UPDATE_CMD}: ${text}`, isTextDisplayOnly: true })
  if (!st || !(await stillActive($))) return say("o11y is not active in this session. Start a main session with an explicit agent_sys performance request.")
  if (!writer) return say('another main session of this fleet holds the writer lease; run it there')
  const sessions = JSON.parse(lastRegistry || '[]')
  const current = st
  const text = kickText('update', cfg(), taskBook(), sessions)
  $.clock.after(1, () => current === st && submit($, 'update', text))
  requestLater($, ['extract', 'log', 'facts'], 'manual')
  return say('asked this session to update its run ledger; extract, log and facts started, and run again when that turn ends')
}

// Requests run on the clock: work started inside an event handler is aborted by Esc.
function requestLater($: any, kinds: JobKind[], reason: string) {
  if (claiming) held.push(...kinds.map((k) => [k, reason] as [JobKind, string])) // made once the claim holds
  const ctx = spawnCtx
  if (writer && ctx) for (const k of kinds) $.clock.after(1, async () => {
    if (ctx !== spawnCtx) return // bump() rechecks consent after any queued writes
    const problem = await request($, ctx, k, reason)
    if (problem) $.ui.log(`o11y: ${problem}`, { to: 'debug' })
  })
}

async function tick($: any) {
  if (!active || !st) return
  try {
    if (!(await stillActive($))) return
    const now = Date.now()
    if (!(await holdWriter($, now))) return
    await reloadConfig($)
    const { sessions, candidates, deadSince } = await normalise($, reg!, st.dead_since, now)
    if (!st || !(await stillActive($))) return
    st.dead_since = deadSince
    await writeRegistry($, sessions)
    await pinChildren($, sessions)
    await prompts($, now, sessions, candidates)
    if (!st) return
    if (now >= st.next_slow_at) {
      while (st.next_slow_at <= now) st.next_slow_at += cfg().log.slow_interval_s * 1000
      requestLater($, ['log'], 'timer')
    }
    const url = await $.env.get('AGENT_SYS_O11Y_OTEL_HEALTH_URL')
    if (url) await sample($, spawnCtx!, url).then(() => sweep($, spawnCtx!))
    await saveState($)
  } catch (err: any) {
    $.ui.log(`o11y: trigger tick: ${err.message}`, { to: 'debug' })
  }
}

// The fleet's single writer (spec §3.2, design §7): the main holding the lease renews it every tick; another main
// of the fleet stays passive (no prompts, requests or shared writes) until the lease is released, unrenewed for
// 3 ticks, or its holder's process is gone. A claim acts from the claimant's next tick, if it still holds then.
async function holdWriter($: any, now: number): Promise<boolean> {
  const w = (await readDoc($, abs(WRITER))).value
  const mine = w?.proc === myProc
  const [pid, start] = String(w?.proc).split(':')
  if (!mine && w && !w.released && now - w.renewed_ms < 3 * REGISTRY_TICK_MS && (await aliveOf($, Number(pid), start))) return (held.length = 0), (claiming = writer = false)
  await serial(() => writeDoc($, abs(WRITER), { proc: myProc, session_id: sessionId, renewed_ms: now }))
  if (!mine) return $.clock.after(2000, () => tick($)), (claiming = true), (writer = false)
  if (!writer) {
    // taking over: continue the fleet's numbering and re-read the shared requests (spawn.ts)
    const s = (await readDoc($, abs(P.triggerState))).value
    st!.seq = Math.max(st!.seq, s?.seq ?? 0)
    resetRequests()
    lastRegistry = ''
    ;(writer = true), (claiming = false)
    for (const [k, r] of held.splice(0)) requestLater($, [k], r)
  }
  return true
}

async function writeRegistry($: any, sessions: any[]) {
  const body = JSON.stringify(sessions)
  if (body === lastRegistry) return
  lastRegistry = body
  await serial(() => writeDoc($, abs(P.sessions), { v: 1, generated_at: nowIso(), main_session_id: sessionId, sessions }))
}

// A registered child's pin (role child) makes the door treat it as a member; it never activates (design §7).
async function pinChildren($: any, sessions: any[]) {
  for (const s of sessions.filter((x) => x.role === 'child' && x.alive && !childPins.has(x.session_id))) {
    childPins.add(s.session_id)
    const p = pinPath(env, s.session_id)
    if ((await readDoc($, p, 'session_pin')).value?.role !== 'child') await writeDoc($, p, { v: 1, session_id: s.session_id, fleet_dir: reg!.fleet, role: 'child', pinned_at: nowIso(), lineage: s.lineage ?? [] })
  }
}

function writePin($: any) {
  return writeDoc($, pinPath(env, sessionId), { v: 1, session_id: sessionId, fleet_dir: reg!.fleet, role: 'main', launch_dir: reg!.launchDir, pinned_at: nowIso(), lineage: reg!.lineage })
}

function stop() {
  ticker?.cancel()
  ticker = null
  active = writer = claiming = pendingLive = false
  held.length = 0
  childPins.clear()
  started = spawnCtx = cfgState = st = null
  lastRegistry = ''
}

async function stillActive($: any): Promise<boolean> {
  const current = reg
  if (!active || !current) return false
  const proc = await currentMain($, env, sessionId)
  if (current !== reg) return false
  if (proc !== myProc) stop()
  return active
}

async function activate($: any) {
  if (await stillActive($) || !(await mainAllowed($))) return
  sessionId = await $.session.id()
  env = await readEnv($)
  const proc = await currentMain($, env, sessionId)
  if (!proc) return
  const { fleet: located, pinned } = await fleetDirOf($, env, sessionId)
  if (pinned?.role === 'child') return
  // After /clear the new id has no pin yet: this process stays in its fleet, even if the root moved.
  const kept = !pinned && reg && myProc === proc ? reg : null
  const fleet = kept?.fleet ?? located
  // /clear changes the session id. Only after checking the new grant may we
  // reconnect the prior ids, and only for this exact process in this fleet.
  const lineage = new Set<string>(pinned?.lineage ?? [])
  if (reg?.fleet === fleet && myProc === proc) {
    for (const id of [...reg.lineage, reg.sessionId]) lineage.add(id)
  } else {
    const previous = (await readDoc($, `${fleet}/${P.sessions}`, 'registry.sessions')).value
    const row = previous?.sessions.find((r: any) => r.role === 'main' && `${r.pid}:${r.proc_start}` === proc)
    if (row) for (const id of [...(row.lineage ?? []), row.session_id]) lineage.add(id)
  }
  lineage.delete(sessionId)
  const launchDir = pinned?.launch_dir ?? kept?.launchDir ?? String(await $.session.root())
  const configDir = configDirOf(env)
  reg = { fleet, launchDir, configDir, sessionId, lineage: [...lineage], env }
  myProc = proc
  active = true
  const ctx: SpawnCtx = {
    fleet, pluginRoot: $.plugin.root,
    env: {
      AGENT_SYS_O11Y_FLEET_DIR: fleet, CLAUDE_CONFIG_DIR: configDir, AGENT_SYS_HOME: prefixOf(env),
      AGENT_SYS_O11Y_WRITER: `${sessionId}:${myProc}`,
    },
    capBytes: () => (cfgState ? cfg().rotate_mb * 1024 * 1024 : ROTATE_BYTES),
    authorized: async () => ctx === spawnCtx && await stillActive($),
  }
  spawnCtx = sweepCtx = ctx
  await writePin($)
  await reloadConfig($)
  const s = (await readDoc($, abs(P.triggerState))).value
  const now = Date.now()
  st = s?.v === 1 && s.session_id === sessionId
    ? { pending: null, retry: null, asked: [], dead_since: {}, ...s }
    : { v: 1, session_id: sessionId, seq: s?.seq ?? 0, schedule: fresh(now, cfg()), next_slow_at: now + cfg().log.slow_interval_s * 1000, counts: { tool_calls: 0, turns: 0 }, pending: null, retry: null, asked: s?.asked ?? [], dead_since: s?.dead_since ?? {} }
  pendingLive = false
  ticker?.cancel()
  ticker = $.clock.every(REGISTRY_TICK_MS, () => tick($))
  await tick($) // the registry is written at once: the door and the display key on it
  $.ui.log(`o11y active (explicit agent_sys request), fleet ${fleet}`)
}

export function register(on: any) {
  on('session.start', async ($: any, e: any, next: any) => {
    if (await disabled($)) return next(e)
    try {
      await $.command.register({ name: UPDATE_CMD, description: 'agent_sys o11y: update the dashboard now (the session updates its run ledger, then the analysis jobs run)', immediate: true })
    } catch (err: any) {
      $.ui.log(`o11y: /${UPDATE_CMD} not registered: ${err.message}`)
    }
    await activate($) // only a matching live grant can restore a plugin reload
    return next(e)
  })

  on('tool.call', async ($: any, e: any, next: any) => {
    const r = await next(e)
    // Counting is local; consent is rechecked where a request launches (spawn.ts), not per call.
    if (!e.agentId && active && st) {
      const c = count(st.counts, 'tool', cfg())
      st.counts = c.counts
      requestLater($, c.kinds, c.reason)
    }
    return r
  })

  on('command.run', { command: UPDATE_CMD }, async ($: any) => updateDashboard($))

  on('turn.start', async ($: any, e: any, next: any) => {
    if (!e.agentId) {
      await activate($) // after the entry hook has checked the submitted text
      if (st?.pending && !pendingLive) st.pending = null
    }
    return next(e)
  })

  on('turn.complete', async ($: any, e: any, next: any) => {
    if (!st || e.agentId || !(await stillActive($))) return next(e)
    if (started && writer) void writeFire($, { ...started, completed_at: nowIso(), completion: e.isAborted ? 'aborted' : 'done' })
    if (started?.kind === 'update') requestLater($, ['extract', 'log', 'facts'], 'manual')
    started = null
    const c = count(st.counts, 'turn', cfg())
    st.counts = c.counts
    requestLater($, c.kinds, c.reason)
    // a refused prompt is retried once, after a turn the user did not abort
    const r = st.retry
    if (r && !e.isAborted && writer) {
      st.retry = null
      const current = st
      $.clock.after(1, () => current === st && submit($, r.kind, r.text, r.subject, 'retry after refusal'))
    }
    return next(e)
  })

  on('session.end', async ($: any, e: any, next: any) => {
    if (active && st && writer && await stillActive($)) {
      // a clean end, written by this session itself: the next main tells it from a crash (registry.ts)
      const ended = JSON.parse(lastRegistry || '[]').map((s: any) => (s.session_id === sessionId ? { ...s, alive: false, active: false, crashed: false } : s))
      lastRegistry = ''
      await writeRegistry($, ended)
      await serial(() => writeDoc($, abs(WRITER), { proc: myProc, session_id: sessionId, renewed_ms: Date.now(), released: true }))
      await saveState($)
    }
    // On /clear or resume this process keeps using the collector.
    const end = e.reason !== 'clear' && e.reason !== 'resume'
    if (sweepCtx && end && (await $.env.get('AGENT_SYS_O11Y_OTEL_HEALTH_URL'))) await sweep($, sweepCtx)
    stop()
    return next(e)
  })
}
