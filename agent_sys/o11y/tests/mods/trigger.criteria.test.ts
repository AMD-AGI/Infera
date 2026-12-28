// Trigger-side acceptance criteria (spec §12; design §12 map), run deterministically against a fake mods API
// with controlled time. Tests load the shipped single-file bundle: each import (with a query) is a fresh
// instance of all trigger state, as a plugin reload is.
import { test, mock } from 'node:test'
import assert from 'node:assert/strict'
import { existsSync, mkdtempSync, readdirSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fakeApi, hooksOf, procStat } from './fake_api.ts'

const PREFIX = '/prefix'
const LAUNCH = '/work/proj'
const CFG = '/cfg'
const FLEET = `${PREFIX}/state/o11y/fleets/-work-proj`
const MAIN_PID = 4242
const CHILD_ENV = `AGENT_SYS_O11Y=child\0AGENT_SYS_O11Y_PARENT_SESSION_ID=sid-main\0AGENT_SYS_O11Y_FLEET_DIR=${FLEET}\0`
let instance = 0

// A main session's world: its Claude record, /proc entries, a fast config.
function world(env: Record<string, string> = {}, authorized = true) {
  const f = fakeApi(mkdtempSync(join(tmpdir(), 'o11y-trig-')), { HOME: '/home/u', AGENT_SYS_HOME: PREFIX, CLAUDE_CONFIG_DIR: CFG, ...env })
  if (authorized) f.put(`${PREFIX}/state/activation/sid-main.json`, { v: 1, session_id: 'sid-main', proc: '4242:100' })
  f.put(LAUNCH + '/.git/HEAD', 'ref: refs/heads/main\n')
  f.put(`/proc/self/stat`, procStat(MAIN_PID, '100'))
  f.put('/proc/self/environ', '')
  f.put(`/proc/${MAIN_PID}/stat`, procStat(MAIN_PID, '100'))
  f.put(`/proc/${MAIN_PID}/environ`, 'TMUX=/tmp/tmux-1/default,1,0\0HOME=/home/u\0')
  f.put(`${CFG}/sessions/${MAIN_PID}.json`, { pid: MAIN_PID, sessionId: 'sid-main', cwd: LAUNCH, procStart: '100', startedAt: 1000, status: 'idle', tmux: 'main:@1.%1' })
  f.put(`${FLEET}/config/trigger.json`, { v: 1, kick: { interval_s: 60 }, packup: { every_n_kicks: 2 }, refresh: { every_n_tool_calls: 2, every_n_turns: 1 }, log: { every_n_tool_calls: 4, every_n_turns: 2, slow_interval_s: 600 } })
  return f
}

async function load() {
  const mod = await import(`../../plugins/agent-sys-o11y/mods/dist/trigger.js?i=${++instance}`)
  return hooksOf(mod.register)
}

const fires = (f: ReturnType<typeof world>) =>
  readdirSync(f.path(`${FLEET}/triggers`)).sort().map((n) => f.get(`${FLEET}/triggers/${n}`))

test('criterion 1: the kick is submitted at its due tick; the recorded text is the submitted text and starts with the marker', async () => {
  mock.timers.enable({ apis: ['Date'], now: 1_000_000 })
  try {
    const f = world()
    const { emit } = await load()
    await emit(f.$, 'session.start')
    mock.timers.tick(59_000)
    await f.tick()
    assert.equal(f.prompts.length, 0)
    mock.timers.tick(1_000)
    await f.tick()
    assert.equal(f.prompts.length, 1)
    const rec = fires(f).find((r) => r.kind === 'kick')
    assert.equal(rec.text, f.prompts[0])
    assert.ok(f.prompts[0].startsWith('[o11y automated kick] '))
    // the kick asks for the dashboard's numbers too: a run above the recorded best gets a best record (incident 12-02)
    assert.match(f.prompts[0], /beats the recorded best, whatever its purpose .* append a best record now/)
    assert.match(f.prompts[0], /refreshes its own records/)
  } finally {
    mock.timers.reset()
  }
})

test('criterion 2: with a prompt queued, a newly due kick is skipped and recorded — also after a reload', async () => {
  mock.timers.enable({ apis: ['Date'], now: 2_000_000 })
  try {
    const f = world()
    f.$.prompt.submit = async ({ text }: any) => (f.prompts.push(text), new Promise(() => {})) // queued forever
    let { emit } = await load()
    await emit(f.$, 'session.start')
    mock.timers.tick(60_000)
    await f.tick()
    mock.timers.tick(60_000)
    await f.tick()
    assert.deepEqual(fires(f).map((r) => r.outcome), ['submitted', 'skipped_pending'])
    ;({ emit } = await load()) // reload: a new module instance, the pending entry only on disk
    f.timers.length = 0
    await emit(f.$, 'session.start')
    mock.timers.tick(60_000)
    await f.tick()
    assert.equal(f.prompts.length, 1, 'never two queued')
    assert.equal(fires(f).at(-1).outcome, 'skipped_pending')
    await emit(f.$, 'turn.start', {}) // the queued prompt's turn starts: the restored entry ends
    mock.timers.tick(60_000)
    await f.tick()
    assert.equal(fires(f).at(-1).outcome, 'submitted')
  } finally {
    mock.timers.reset()
  }
})

test('criterion 3: every 2nd automated kick (config) is a packup; a question does not count', async () => {
  mock.timers.enable({ apis: ['Date'], now: 3_000_000 })
  try {
    const f = world()
    const { emit } = await load()
    await emit(f.$, 'session.start')
    const kinds: string[] = []
    for (let i = 0; i < 4; i++) {
      mock.timers.tick(60_000)
      if (i === 1) {
        // an unregistered session appears: one question in between
        f.put(`/proc/777/stat`, procStat(777, '5'))
        f.put(`/proc/777/environ`, 'TMUX=/tmp/tmux-1/default,1,0\0')
        f.put(`${CFG}/sessions/777.json`, { pid: 777, sessionId: 'sid-x', cwd: LAUNCH, procStart: '5', startedAt: 2000, status: 'idle', tmux: 'x:@2.%2', name: 'x' })
      }
      await f.tick()
    }
    for (const r of fires(f)) kinds.push(r.kind)
    assert.deepEqual(kinds.filter((k) => k !== 'question'), ['kick', 'packup', 'kick', 'packup'])
    assert.equal(kinds.filter((k) => k === 'question').length, 1)
    // the packup prompt names the packup skill as a MUST, for the main and for its children (user 2026-12-02)
    const packup = fires(f).find((r) => r.kind === 'packup').text
    assert.match(packup, /MUST use the experiment-result-packup skill/)
    assert.match(packup, /each MUST use the same packup skill/)
  } finally {
    mock.timers.reset()
  }
})

test('criterion 3: a packup comes earlier when the packup interval elapses before the N-th kick', async () => {
  mock.timers.enable({ apis: ['Date'], now: 3_500_000 })
  try {
    const f = world()
    f.put(`${FLEET}/config/trigger.json`, { v: 1, kick: { interval_s: 60 }, packup: { every_n_kicks: 10, interval_s: 150 } })
    const { emit } = await load()
    await emit(f.$, 'session.start')
    for (let i = 0; i < 4; i++) {
      mock.timers.tick(60_000)
      await f.tick()
    }
    assert.deepEqual(fires(f).map((r) => r.kind), ['kick', 'kick', 'packup', 'kick'])
  } finally {
    mock.timers.reset()
  }
})

test('criterion 4: a child (or any non-true activation value) never activates, even after an agent_sys skill', async () => {
  for (const value of ['child', 'false', '0']) {
    const f = world({ AGENT_SYS_O11Y: value })
    const { emit } = await load()
    await emit(f.$, 'session.start')
    await emit(f.$, 'tool.call', { tool: 'Skill', skill: 'agent-sys-prior-work' })
    await emit(f.$, 'command.run', { command: 'infera-agent-sys', origin: { kind: 'composer' } })
    await f.flushAfter()
    await f.tick()
    assert.equal(f.prompts.length, 0, value)
    assert.equal(f.timers.filter((t) => t.every).length, 0, `${value}: no tick`)
    assert.ok(!f.runs.some((r) => r[0] === 'mv'), `${value}: nothing written`)
  }
})

test('criterion 5: no flag, skill, command, stale grant or pin can authorize a session', async () => {
  for (const flag of [undefined, 'true']) {
    const f = world(flag ? { AGENT_SYS_O11Y: flag } : {}, false)
    f.put(`${PREFIX}/state/o11y/sessions/sid-main.json`, { v: 1, session_id: 'sid-main', fleet_dir: FLEET, role: 'main', pinned_at: new Date().toISOString() })
    const { emit } = await load()
    await emit(f.$, 'session.start')
    await emit(f.$, 'tool.call', { tool: 'Skill', skill: 'agent-sys-entry-explicit:infera-agent-sys' })
    await emit(f.$, 'command.run', { command: 'infera-agent-sys', origin: { kind: 'composer' } })
    await emit(f.$, 'turn.start', { text: 'optimize sglang' })
    f.put(`${PREFIX}/state/activation/sid-main.json`, { v: 1, session_id: 'sid-main', proc: '4242:99' })
    await emit(f.$, 'turn.start')
    await emit(f.$, 'turn.complete')
    await f.flushAfter()
    assert.deepEqual([f.timers, f.runs, f.prompts], [[], [], []])
    f.put(`${PREFIX}/state/activation/sid-main.json`, { v: 1, session_id: 'sid-main', proc: '4242:100' })
    await emit(f.$, 'turn.start', { agentId: 'sub' })
    assert.equal(f.timers.length, 0)
    await emit(f.$, 'turn.start')
    await f.flushAfter()
    assert.equal(f.get(`${FLEET}/registry/sessions.json`).main_session_id, 'sid-main')
    f.session.id = 'sid-cleared'
    await f.tick()
    await emit(f.$, 'turn.start')
    assert.equal(f.timers.length, 0)
    assert.equal(existsSync(f.path(`${PREFIX}/state/o11y/sessions/sid-cleared.json`)), false)
  }
})

test('the project veto beats a valid grant, legacy true, pending analysis and manual update', async () => {
  for (const initiallyDisabled of [true, false]) {
    const f = world({ AGENT_SYS_DISABLED: initiallyDisabled ? 'true' : '0', AGENT_SYS_O11Y: 'true' })
    const { emit } = await load()
    await emit(f.$, 'session.start')
    if (initiallyDisabled) assert.equal(f.runs.length, 0)
    await emit(f.$, 'turn.complete')
    f.env.AGENT_SYS_DISABLED = '1'
    await emit(f.$, 'turn.start')
    await emit(f.$, 'command.run', { command: 'as_update_dashboard' })
    await f.tick()
    await f.flushAfter()
    assert.deepEqual([f.timers, f.prompts], [[], []])
    assert.ok(!f.runs.some(r => r[0] === 'sh'))
  }
})

test('criterion 24: one question per unregistered session; none after a not_in_fleet answer, or no answer', async () => {
  mock.timers.enable({ apis: ['Date'], now: 4_000_000 })
  try {
    const f = world()
    const { emit } = await load()
    await emit(f.$, 'session.start')
    const add = (pid: number, sid: string, server = '/tmp/tmux-1/default') => {
      f.put(`/proc/${pid}/stat`, procStat(pid, '7'))
      f.put(`/proc/${pid}/environ`, `TMUX=${server},9,0\0`)
      f.put(`${CFG}/sessions/${pid}.json`, { pid, sessionId: sid, cwd: `${LAUNCH}/sub`, procStart: '7', startedAt: 5000, status: 'idle', tmux: `${sid}:@3.%3`, name: sid })
    }
    add(801, 'sid-a')
    add(802, 'sid-other-server', '/tmp/tmux-1/other')
    for (let i = 0; i < 3; i++) await f.tick()
    const q = () => fires(f).filter((r) => r.kind === 'question')
    assert.equal(q().length, 1)
    assert.equal(q()[0].subject_session_id, 'sid-a')
    assert.match(q()[0].text, /session_id="sid-a"/)
    // a declined session is never asked
    f.put(`${FLEET}/registry/launches.jsonl`, JSON.stringify({ v: 1, decision: 'not_in_fleet', session_id: 'sid-b', purpose: 'x' }) + '\n')
    add(803, 'sid-b')
    for (let i = 0; i < 3; i++) await f.tick()
    assert.equal(q().length, 1)
  } finally {
    mock.timers.reset()
  }
})

test('criterion 27 (mods side): a torn Claude record keeps the last good value; a crashed former main stays listed', async () => {
  const f = world()
  const { emit } = await load()
  f.put(`/proc/900/stat`, procStat(900, '9'))
  f.put('/proc/900/environ', CHILD_ENV)
  f.put(`${FLEET}/registry/launches.jsonl`, JSON.stringify({ v: 1, decision: 'child', parent_session_id: 'sid-main', name: 'kf', purpose: 'kf campaign' }) + '\n{"torn":')
  f.put(`${CFG}/sessions/900.json`, { pid: 900, sessionId: 'sid-kf', cwd: LAUNCH, procStart: '9', startedAt: 3000, status: 'busy', name: 'kf' })
  await emit(f.$, 'session.start')
  await f.flushAfter() // the writer claim holds from the confirming tick
  const child = () => f.get(`${FLEET}/registry/sessions.json`).sessions.find((s: any) => s.session_id === 'sid-kf')
  assert.equal(child().role, 'child')
  assert.equal(child().purpose, 'kf campaign')
  f.put(`${CFG}/sessions/900.json`, '{"pid": 900, "sessi') // torn mid-write
  await f.tick()
  assert.equal(child().record_stale, true)
  assert.equal(child().status, 'busy')
  // a former main whose record vanished while alive at the last snapshot: crashed
  const reg = f.get(`${FLEET}/registry/sessions.json`)
  reg.sessions.push({ ...reg.sessions[0], session_id: 'sid-old', pid: 555, role: 'main', active: false, alive: true })
  f.put(`${FLEET}/registry/sessions.json`, reg)
  await f.tick()
  const old = f.get(`${FLEET}/registry/sessions.json`).sessions.find((s: any) => s.session_id === 'sid-old')
  assert.equal(old.crashed, true)
  assert.equal(old.active, false)
})

test('a tool call is counted without reading the grant; launching a request rechecks it', async () => {
  const f = world()
  const { emit } = await load()
  await emit(f.$, 'session.start')
  await f.flushAfter()
  const reads: string[] = []
  const read = f.$.fs.read
  f.$.fs.read = async (p: string, o?: any) => (reads.push(p), read(p, o))
  await emit(f.$, 'tool.call', { tool: 'Bash' })
  assert.deepEqual(reads.filter((p) => p.includes('/state/activation/')), [])
  await emit(f.$, 'tool.call', { tool: 'Bash' }) // every_n_tool_calls: 2 requests extract and facts
  await f.flushAfter()
  assert.ok(reads.some((p) => p.includes('/state/activation/')))
})

test('session end sweeps the collector also after consent ended; /clear keeps it', async () => {
  const f = world({ AGENT_SYS_O11Y_OTEL_HEALTH_URL: 'http://127.0.0.1:9/health' })
  f.put('/plugins/agent-sys-o11y/bin/o11y-launch', '')
  const { emit } = await load()
  await emit(f.$, 'session.start')
  await f.flushAfter()
  const sweeps = () => f.runs.filter((r) => r.includes('--sweep')).length
  f.put(PREFIX + '/state/activation/sid-main.json', { v: 1, session_id: 'sid-main', proc: '4242:101' }) // revoked
  await f.tick()
  const before = sweeps()
  await emit(f.$, 'session.end', { reason: 'clear' })
  assert.equal(sweeps(), before)
  await emit(f.$, 'session.end', { reason: 'other' })
  assert.equal(sweeps(), before + 1)
})

test('criterion 6 (trigger side): counting, timing and registering make no model request', async () => {
  mock.timers.enable({ apis: ['Date'], now: 5_000_000 })
  try {
    const f = world()
    let fetches = 0
    f.$.http.fetch = async () => (fetches++, { ok: false })
    f.put(`${FLEET}/config/trigger.json`, { v: 1, kick: { interval_s: 3600 }, refresh: { every_n_tool_calls: 1000, every_n_turns: 1000 }, log: { every_n_tool_calls: 1000, every_n_turns: 1000, slow_interval_s: 86_400 } })
    const { emit } = await load()
    await emit(f.$, 'session.start')
    for (let i = 0; i < 100; i++) {
      await emit(f.$, 'tool.call', { tool: 'Bash' })
      if (i % 10 === 9) await emit(f.$, 'turn.complete', {})
      mock.timers.tick(30_000)
      await f.tick()
    }
    await f.flushAfter()
    assert.equal(f.prompts.length, 0, 'no prompt')
    assert.equal(fetches, 0, 'no HTTP request')
    assert.deepEqual([...new Set(f.runs.map((r) => r[0]))], ['mv'], 'no process but the atomic renames')
    assert.equal(f.get(`${FLEET}/state/trigger.json`).counts.tool_calls, 100)
  } finally {
    mock.timers.reset()
  }
})

test('child pins: every registered child (launched by name or adopted by session_id) is pinned to the fleet, also after its /clear; such a pin never activates', async () => {
  const f = world()
  const { emit } = await load()
  f.put(`/proc/900/stat`, procStat(900, '9'))
  f.put('/proc/900/environ', CHILD_ENV)
  f.put(`/proc/901/stat`, procStat(901, '8'))
  f.put('/proc/901/environ', '')
  f.put(`${FLEET}/registry/launches.jsonl`, [
    { v: 1, decision: 'child', parent_session_id: 'sid-main', name: 'kf', purpose: 'kf campaign' },
    { v: 1, decision: 'child', parent_session_id: 'sid-main', session_id: 'sid-ad', purpose: 'adopted' },
  ].map((r) => JSON.stringify(r)).join('\n') + '\n')
  f.put(`${CFG}/sessions/900.json`, { pid: 900, sessionId: 'sid-kf', cwd: LAUNCH, procStart: '9', startedAt: 3000, status: 'idle', name: 'kf' })
  f.put(`${CFG}/sessions/901.json`, { pid: 901, sessionId: 'sid-ad', cwd: LAUNCH, procStart: '8', startedAt: 3100, status: 'idle' })
  await emit(f.$, 'session.start')
  await f.flushAfter() // the writer claim holds from the confirming tick
  for (const sid of ['sid-kf', 'sid-ad']) {
    const pin = f.get(`${PREFIX}/state/o11y/sessions/${sid}.json`)
    assert.equal(pin.fleet_dir, FLEET, sid)
    assert.equal(pin.role, 'child', sid)
  }
  f.put(`${CFG}/sessions/900.json`, { pid: 900, sessionId: 'sid-kf2', cwd: LAUNCH, procStart: '9', startedAt: 3000, status: 'idle', name: 'kf' }) // its /clear
  await f.tick()
  assert.deepEqual(f.get(`${PREFIX}/state/o11y/sessions/sid-kf2.json`).lineage, ['sid-kf'])

  const c = world({}) // the child's own trigger: no activation variable, its pin from the main
  c.put(`${PREFIX}/state/o11y/sessions/sid-main.json`, { v: 1, session_id: 'sid-main', fleet_dir: FLEET, role: 'child', pinned_at: '2026-11-23T00:00:00Z' })
  const child = await load()
  await child.emit(c.$, 'session.start')
  await child.emit(c.$, 'tool.call', { tool: 'Skill', skill: 'agent-sys-prior-work' })
  await c.flushAfter()
  assert.equal(c.timers.filter((t) => t.every).length, 0, 'no tick')
  assert.ok(!c.runs.some((r) => r[0] === 'mv'), 'nothing written')
})

test('requests: refresh every-N → extract + facts, log every-N → log; all bumps kept (spec §4.4, §4.5)', async () => {
  const f = world()
  const { emit } = await load()
  await emit(f.$, 'session.start')
  for (let i = 0; i < 4; i++) await emit(f.$, 'tool.call', { tool: 'Bash' })
  await emit(f.$, 'tool.call', { tool: 'Bash', agentId: 'sub-1' }) // a subagent's call is not counted
  await f.flushAfter()
  const req = f.get(`${FLEET}/requests/analysis.json`)
  assert.equal(req.extract.seq, 2)
  assert.equal(req.facts.seq, 2)
  assert.equal(req.log.seq, 1)
  assert.ok(f.runs.some((r) => r.includes('/plugins/agent-sys-o11y/server/o11y-run') && r.includes('extract')))
})

test('rotation: spawn.log rotates at config.trigger rotate_mb (passed to the detach wrapper)', async () => {
  const f = world()
  f.put(`${FLEET}/config/trigger.json`, { v: 1, rotate_mb: 3, refresh: { every_n_tool_calls: 1, every_n_turns: 100 } })
  const { emit } = await load()
  await emit(f.$, 'session.start')
  await emit(f.$, 'tool.call', { tool: 'Bash' })
  await f.flushAfter()
  const run = f.runs.find((r) => r[0] === 'sh' && r.includes(`${FLEET}/state/spawn.log`))!
  assert.equal(run[run.indexOf(`${FLEET}/state/spawn.log`) + 1], String(3 * 1024 * 1024))
})

test('spec §3.2: two mains in one fleet — one writer: every submitted prompt is recorded, one session gets them, requests count its calls', async () => {
  mock.timers.enable({ apis: ['Date'], now: 6_000_000 })
  try {
    const root = mkdtempSync(join(tmpdir(), 'o11y-two-'))
    const main = (pid: number, sid: string) => {
      const f = fakeApi(root, { HOME: '/home/u', AGENT_SYS_HOME: PREFIX, CLAUDE_CONFIG_DIR: CFG, AGENT_SYS_O11Y: 'true' }, { id: sid, root: LAUNCH }, pid)
      f.put(`${PREFIX}/state/activation/${sid}.json`, { v: 1, session_id: sid, proc: `${pid}:${pid}` })
      f.put(`/proc/${pid}/stat`, procStat(pid, String(pid)))
      f.put(`/proc/${pid}/environ`, 'TMUX=/tmp/tmux-1/default,1,0\0')
      f.put(`${CFG}/sessions/${pid}.json`, { pid, sessionId: sid, cwd: LAUNCH, procStart: String(pid), startedAt: pid, status: 'idle', tmux: `${sid}:@1.%1` })
      return f
    }
    const a = main(4242, 'sid-a')
    const b = main(4343, 'sid-b')
    a.put(`${FLEET}/config/trigger.json`, { v: 1, kick: { interval_s: 60 }, packup: { every_n_kicks: 2 }, refresh: { every_n_tool_calls: 2, every_n_turns: 1000 }, log: { every_n_tool_calls: 1000, every_n_turns: 1000, slow_interval_s: 86_400 } })
    const A = await load()
    const B = await load()
    await A.emit(a.$, 'session.start')
    await B.emit(b.$, 'session.start')
    for (let round = 0; round < 4; round++) {
      mock.timers.tick(60_000)
      for (const [f, M] of [[a, A], [b, B]] as const) {
        for (let i = 0; i < 4; i++) await M.emit(f.$, 'tool.call', { tool: 'Bash' })
        await f.tick()
        await f.flushAfter()
      }
    }
    const records = readdirSync(a.path(`${FLEET}/triggers`)).length
    assert.equal(records, a.prompts.length + b.prompts.length, 'every submitted prompt has its record')
    assert.ok(a.prompts.length === 0 || b.prompts.length === 0, 'automated prompts go to one main')
    assert.equal(a.get(`${FLEET}/requests/analysis.json`).extract.seq, 8, "the writer's 16 calls at every 2 → 8 requests")
    const passive = a.get(`${FLEET}/registry/sessions.json`).sessions.find((x: any) => x.session_id === 'sid-b')
    assert.deepEqual([passive.role, passive.active], ['main', false], 'the passive main is listed, not active')
    // the writer's process dies: the passive main takes over and continues the numbering
    const before = a.prompts.length
    a.put(`/proc/4242/stat`, procStat(4242, 'reused'))
    for (let round = 0; round < 2; round++) {
      mock.timers.tick(60_000)
      await b.tick()
      await b.flushAfter()
    }
    assert.ok(b.prompts.length > 0, 'the new writer gets the prompts')
    assert.equal(a.prompts.length, before)
    assert.equal(readdirSync(a.path(`${FLEET}/triggers`)).length, a.prompts.length + b.prompts.length, 'no record overwritten')
  } finally {
    mock.timers.reset()
  }
})

test('completion: the turn a kick or packup started completes → its record gets completed_at and completion done|aborted', async () => {
  mock.timers.enable({ apis: ['Date'], now: 7_000_000 })
  try {
    const f = world()
    const { emit } = await load()
    await emit(f.$, 'session.start')
    await f.flushAfter()
    for (const aborted of [false, true]) {
      mock.timers.tick(60_000)
      await f.tick()
      await f.flushAfter()
      const last = () => fires(f).filter((r) => r.kind !== 'question').at(-1)
      assert.equal(last().completed_at, undefined, 'not before the turn completes')
      mock.timers.tick(5_000)
      await emit(f.$, 'turn.complete', { isAborted: aborted })
      await f.flushAfter()
      assert.equal(last().completion, aborted ? 'aborted' : 'done')
      assert.equal(Date.parse(last().completed_at), Date.now())
      assert.equal(last().outcome, 'submitted')
    }
    await emit(f.$, 'turn.complete', { isAborted: false }) // a later, user-started turn changes no record
    assert.equal(fires(f).filter((r) => r.completed_at).length, 2)
  } finally {
    mock.timers.reset()
  }
})

test('child pins: a session whose latest launch decision is not_in_fleet gets no child pin', async () => {
  const f = world()
  const { emit } = await load()
  f.put(`/proc/902/stat`, procStat(902, '6'))
  f.put(`${FLEET}/registry/launches.jsonl`, [
    { v: 1, decision: 'child', session_id: 'sid-x', purpose: 'first answer' },
    { v: 1, decision: 'not_in_fleet', session_id: 'sid-x', purpose: 'corrected' },
  ].map((r) => JSON.stringify(r)).join('\n') + '\n')
  f.put(`${CFG}/sessions/902.json`, { pid: 902, sessionId: 'sid-x', cwd: LAUNCH, procStart: '6', startedAt: 3200, status: 'idle' })
  await emit(f.$, 'session.start')
  await f.flushAfter()
  await f.tick()
  assert.equal(existsSync(f.path(`${PREFIX}/state/o11y/sessions/sid-x.json`)), false)
  assert.equal(f.get(`${FLEET}/registry/sessions.json`).sessions.some((s: any) => s.session_id === 'sid-x'), false)
})

test('/as_update_dashboard: an update prompt to the main session and extract/log/facts now, again when its turn ends', async () => {
  mock.timers.enable({ apis: ['Date'], now: 8_000_000 })
  try {
    const f = world()
    const registered: string[] = []
    const writers: string[] = []
    const run = f.$.process.run
    f.$.process.run = async (argv: string[], options: any) => {
      if (argv.includes('--kind')) writers.push(options.env.AGENT_SYS_O11Y_WRITER)
      return run(argv, options)
    }
    f.$.command.register = async (c: any) => void registered.push(c.name)
    const { emit } = await load()
    await emit(f.$, 'session.start')
    await f.flushAfter()
    assert.ok(registered.includes('as_update_dashboard'))
    const req = () => (existsSync(f.path(`${FLEET}/requests/analysis.json`)) ? f.get(`${FLEET}/requests/analysis.json`) : {})
    const seqs = () => Object.fromEntries(['extract', 'log', 'facts'].map((k) => [k, req()[k]?.seq ?? 0]))
    const before = seqs()
    const out = await emit(f.$, 'command.run', { command: 'as_update_dashboard', args: '' })
    assert.match(out.text, /update/)
    await f.flushAfter()
    assert.deepEqual(writers, Array(3).fill('sid-main:4242:100'))
    assert.ok(f.prompts.at(-1)!.startsWith('[o11y update] '))
    assert.match(f.prompts.at(-1)!, /mcp__plugin_agent-sys-o11y-door_o11y__ledger_append/)
    const rec = fires(f).at(-1)
    assert.equal(rec.kind, 'update')
    assert.equal(rec.text, f.prompts.at(-1))
    const mid = seqs()
    for (const k of ['extract', 'log', 'facts']) {
      assert.equal(mid[k], before[k] + 1, k)
      assert.equal(req()[k].reason, 'manual')
    }
    mock.timers.tick(10_000) // past the spawner's gap
    await emit(f.$, 'turn.complete', { isAborted: false })
    await f.flushAfter()
    assert.equal(fires(f).at(-1).completion, 'done')
    for (const k of ['extract', 'log', 'facts']) assert.ok(seqs()[k] >= mid[k] + 1, k) // the ledger the turn wrote is read
  } finally {
    mock.timers.reset()
  }
})

test('/as_update_dashboard in a session that is not an active main: says so, submits nothing', async () => {
  const f = world({ AGENT_SYS_O11Y: 'off' })
  const { emit } = await load()
  await emit(f.$, 'session.start')
  const out = await emit(f.$, 'command.run', { command: 'as_update_dashboard', args: '' })
  await f.flushAfter()
  assert.match(out.text, /not .*main/)
  assert.equal(f.prompts.length, 0)
})

test('passive sessions require their own live grant even after a previous listing or torn record', async () => {
  const f = world()
  const { emit } = await load()
  const peer = { pid: 901, sessionId: 'peer', cwd: LAUNCH, procStart: '8', status: 'idle' }
  const pin = { v: 1, session_id: 'peer', fleet_dir: FLEET, role: 'main', pinned_at: new Date().toISOString() }
  const grant = { v: 1, session_id: 'peer', proc: '901:8' }
  const grantPath = PREFIX + '/state/activation/peer.json'
  const record = CFG + '/sessions/901.json'
  const listed = () => f.get(FLEET + '/registry/sessions.json').sessions.some((r: any) => r.session_id === 'peer')
  f.put('/proc/901/stat', procStat(901, '8'))
  f.put('/proc/901/environ', '')
  f.put(record, peer)
  f.put(CFG + '/projects/work/peer.jsonl', 'private')
  f.put(PREFIX + '/state/o11y/sessions/peer.json', pin)
  await emit(f.$, 'session.start')
  await f.flushAfter()
  assert.equal(listed(), false)
  for (const state of ['revoked', 'torn', 'reused']) {
    f.put('/proc/901/stat', procStat(901, '8'))
    f.put(grantPath, grant)
    f.put(record, peer)
    await f.tick()
    assert.equal(listed(), true)
    f.put(grantPath, { ...grant, proc: '901:7' })
    if (state === 'torn') f.put(record, '{')
    if (state === 'reused') f.put('/proc/901/stat', procStat(901, '9'))
    await f.tick()
    assert.equal(listed(), false, 'no dead-row fallback after revocation')
  }
})

test('a child is observed only by its own parent until explicitly adopted again', async () => {
  const f = world()
  const { emit } = await load()
  const join = { v: 1, decision: 'child', session_id: 'kid', parent_session_id: 'other' }
  f.put('/proc/901/stat', procStat(901, '8'))
  f.put('/proc/901/environ', '')
  f.put(CFG + '/sessions/901.json', { pid: 901, sessionId: 'kid', cwd: LAUNCH, procStart: '8', status: 'idle' })
  f.put(FLEET + '/registry/launches.jsonl', JSON.stringify(join) + '\n')
  await emit(f.$, 'session.start')
  await f.flushAfter()
  const kid = () => f.get(FLEET + '/registry/sessions.json').sessions.find((r: any) => r.session_id === 'kid')
  assert.equal(kid(), undefined)
  f.put(FLEET + '/registry/launches.jsonl', JSON.stringify({ ...join, parent_session_id: 'sid-main' }) + '\n')
  await f.tick()
  assert.equal(kid().parent_session_id, 'sid-main')
})

test('reauthorization after clear restores lineage only for the same process', async () => {
  const f = world()
  const { emit } = await load()
  await emit(f.$, 'session.start')
  await f.flushAfter()
  const rows = () => f.get(FLEET + '/registry/sessions.json').sessions
  for (const [sid, history] of [['second', ['sid-main']], ['third', ['sid-main', 'second']]] as const) {
    await emit(f.$, 'session.end')
    f.session.id = sid
    f.put(CFG + '/sessions/4242.json', { pid: 4242, sessionId: sid, procStart: '100', status: 'idle' })
    await emit(f.$, 'session.start')
    await emit(f.$, 'turn.start')
    assert.equal(f.timers.length, 0)
    assert.ok(!rows().some((r: any) => r.session_id === sid))
    f.put(PREFIX + '/state/activation/' + sid + '.json', { v: 1, session_id: sid, proc: '4242:100' })
    await emit(f.$, 'turn.start')
    await f.flushAfter()
    assert.deepEqual(rows().find((r: any) => r.session_id === sid).lineage, history)
    assert.deepEqual(f.get(PREFIX + '/state/o11y/sessions/' + sid + '.json').lineage, history)
  }
})

test('children registered before the main /clear stay in the fleet after a fresh grant, under the current id', async () => {
  const f = world()
  const { emit } = await load()
  f.put(`/proc/900/stat`, procStat(900, '9'))
  f.put('/proc/900/environ', CHILD_ENV) // launched by name with the env session_register returned
  f.put(`/proc/901/stat`, procStat(901, '8'))
  f.put('/proc/901/environ', '')
  f.put(`${FLEET}/registry/launches.jsonl`, [
    { v: 1, decision: 'child', parent_session_id: 'sid-main', name: 'kf', purpose: 'kf campaign' },
    { v: 1, decision: 'child', parent_session_id: 'sid-main', session_id: 'sid-ad', purpose: 'adopted' },
  ].map((r) => JSON.stringify(r)).join('\n') + '\n')
  f.put(`${CFG}/sessions/900.json`, { pid: 900, sessionId: 'sid-kf', cwd: LAUNCH, procStart: '9', startedAt: 3000, status: 'idle', name: 'kf' })
  f.put(`${CFG}/sessions/901.json`, { pid: 901, sessionId: 'sid-ad', cwd: LAUNCH, procStart: '8', startedAt: 3100, status: 'idle' })
  await emit(f.$, 'session.start')
  await f.flushAfter()
  await emit(f.$, 'session.end', { reason: 'clear' })
  f.session.id = 'second'
  f.put(CFG + '/sessions/4242.json', { pid: 4242, sessionId: 'second', cwd: LAUNCH, procStart: '100', status: 'idle' })
  await emit(f.$, 'session.start')
  f.put(PREFIX + '/state/activation/second.json', { v: 1, session_id: 'second', proc: '4242:100' })
  await emit(f.$, 'turn.start')
  await f.flushAfter()
  const children = f.get(FLEET + '/registry/sessions.json').sessions.filter((r: any) => r.role === 'child')
  assert.deepEqual(children.map((r: any) => [r.session_id, r.parent_session_id]).sort(), [['sid-ad', 'second'], ['sid-kf', 'second']])
})

test('a /clear keeps the fleet of this process after its project root moved', async () => {
  const f = world()
  const { emit } = await load()
  await emit(f.$, 'session.start')
  await f.flushAfter()
  f.put('/work/other/.git/HEAD', 'ref: refs/heads/main\n')
  f.session.root = '/work/other' // /cd or a worktree move
  await emit(f.$, 'session.end', { reason: 'clear' })
  f.session.id = 'second'
  f.put(CFG + '/sessions/4242.json', { pid: 4242, sessionId: 'second', cwd: '/work/other', procStart: '100', status: 'idle' })
  await emit(f.$, 'session.start')
  f.put(PREFIX + '/state/activation/second.json', { v: 1, session_id: 'second', proc: '4242:100' })
  await emit(f.$, 'turn.start')
  await f.flushAfter()
  const pin = f.get(PREFIX + '/state/o11y/sessions/second.json')
  assert.deepEqual([pin.fleet_dir, pin.launch_dir, pin.lineage], [FLEET, LAUNCH, ['sid-main']])
})

test('a plugin reload recovers lineage only from a matching process start time', async () => {
  for (const start of ['100', '101']) {
    const f = world()
    f.put(FLEET + '/registry/sessions.json', {
      v: 1, generated_at: new Date().toISOString(), main_session_id: 'old',
      sessions: [{ session_id: 'old', lineage: ['first'], pid: 4242, proc_start: start, alive: false, role: 'main', status: 'idle' }],
    })
    const { emit } = await load()
    await emit(f.$, 'session.start')
    await f.flushAfter()
    const pin = f.get(PREFIX + '/state/o11y/sessions/sid-main.json')
    assert.deepEqual(pin.lineage, start === '100' ? ['first', 'old'] : [])
  }
})

test('revoked grants stop updates, queued prompts and deferred analysis', async () => {
  for (const phase of ['manual', 'queued', 'deferred']) {
    const f = world()
    const { emit } = await load()
    const update = () => emit(f.$, 'command.run', { command: 'as_update_dashboard' })
    await emit(f.$, 'session.start')
    await f.flushAfter()
    if (phase === 'queued') await update()
    if (phase === 'deferred') {
      await update()
      await f.flushAfter()
      await update()
      for (const timer of f.timers.filter(t => !t.every && t.ms === 1)) {
        f.timers.splice(f.timers.indexOf(timer), 1)
        await timer.fn()
      }
      assert.ok(f.timers.some(t => !t.every && t.ms > 1))
    }
    f.put(PREFIX + '/state/activation/sid-main.json', { v: 1, session_id: 'sid-main', proc: '4242:101' })
    const launches = () => f.runs.filter(r => r[0] === 'sh').length
    const before = [f.prompts.length, launches()]
    if (phase === 'manual') assert.match((await update()).text, /not active/)
    await f.flushAfter()
    await f.tick()
    assert.deepEqual([f.prompts.length, launches()], before)
    assert.equal(f.timers.length, 0)
  }
})

test('launch veto survives a project override of the effective environment', async () => {
  const f = world({ AGENT_SYS_DISABLED: '0' })
  f.put('/proc/self/environ', 'AGENT_SYS_DISABLED=1\0')
  const { emit } = await load()
  await emit(f.$, 'session.start')
  await emit(f.$, 'turn.start')
  await f.flushAfter()
  assert.equal(f.timers.length, 0)
  assert.equal(existsSync(f.path(FLEET + '/registry/sessions.json')), false)
})

test('a registration with a session id cannot adopt a namesake or reused tmux target', async () => {
  const f = world()
  const { emit } = await load()
  const rec = { v: 1, decision: 'child', parent_session_id: 'sid-main', session_id: 'chosen', name: 'worker', tmux_target: 'worker' }
  f.put(FLEET + '/registry/launches.jsonl', JSON.stringify(rec) + '\n')
  for (const [pid, sid] of [[900, 'chosen'], [901, 'other']] as const) {
    f.put(`/proc/${pid}/stat`, procStat(pid, '8'))
    f.put(`/proc/${pid}/environ`, '')
    f.put(`${CFG}/sessions/${pid}.json`, { pid, sessionId: sid, procStart: '8', name: 'worker', tmux: 'worker:@1.%1', cwd: '/work/' + sid })
  }
  await emit(f.$, 'session.start')
  await f.flushAfter()
  const children = f.get(FLEET + '/registry/sessions.json').sessions.filter((s: any) => s.role === 'child')
  assert.deepEqual(children.map((s: any) => s.session_id), ['chosen'])
  assert.equal(existsSync(f.path(PREFIX + '/state/o11y/sessions/other.json')), false)
})

test('a pre-launch name also requires the child environment for this main and fleet', async () => {
  const f = world()
  const { emit } = await load()
  const join = { v: 1, decision: 'child', parent_session_id: 'sid-main', name: 'worker' }
  f.put(FLEET + '/registry/launches.jsonl', JSON.stringify(join) + '\n')
  const envs = ['', CHILD_ENV.replace('sid-main', 'another'), CHILD_ENV.replace(FLEET, '/other'), CHILD_ENV]
  for (const [i, env] of envs.entries()) {
    const pid = 900 + i
    f.put(`/proc/${pid}/stat`, procStat(pid, '8'))
    f.put(`/proc/${pid}/environ`, env)
    f.put(`${CFG}/sessions/${pid}.json`, { pid, sessionId: 's' + i, procStart: '8', name: 'worker', cwd: LAUNCH })
  }
  await emit(f.$, 'session.start')
  await f.flushAfter()
  const children = f.get(FLEET + '/registry/sessions.json').sessions.filter((s: any) => s.role === 'child')
  assert.deepEqual(children.map((s: any) => s.session_id), ['s3'])
})

test('disabled children stay out of the registry, transcript lookup and pin writes', async () => {
  for (const veto of ['env', 'settings.json', 'settings.local.json', 'worktree']) {
    const f = world()
    const { emit } = await load()
    const sid = 'disabled-' + veto.replaceAll('.', '-')
    const join = { v: 1, decision: 'child', parent_session_id: 'sid-main', session_id: sid }
    f.put(FLEET + '/registry/launches.jsonl', JSON.stringify(join) + '\n')
    f.put('/proc/901/stat', procStat(901, '8'))
    f.put('/proc/901/environ', veto === 'env' ? 'AGENT_SYS_DISABLED=yes\0' : '')
    const settings = { env: { AGENT_SYS_DISABLED: '1' } }
    if (veto === 'worktree') {
      f.put('/other/.git', 'gitdir: /repo/.git/worktrees/a\n')
      f.put('/repo/.git/worktrees/a/commondir', '../..\n')
      f.put('/repo/.claude/settings.local.json', settings)
    } else if (veto !== 'env') f.put('/other/.claude/' + veto, settings)
    f.put(CFG + '/sessions/901.json', { pid: 901, sessionId: sid, cwd: '/other/src', procStart: '8', status: 'idle' })
    const transcript = CFG + '/projects/p/' + sid + '.jsonl'
    f.put(transcript, 'private')
    const exists = f.$.fs.exists
    let looked = false
    f.$.fs.exists = async (p: string) => {
      if (p === transcript) looked = true
      return exists(p)
    }
    await emit(f.$, 'session.start')
    await f.flushAfter()
    assert.equal(looked, false, veto)
    assert.equal(f.get(FLEET + '/registry/sessions.json').sessions.some((s: any) => s.session_id === sid), false, veto)
    assert.equal(existsSync(f.path(PREFIX + '/state/o11y/sessions/' + sid + '.json')), false, veto)
  }
})
