// Display-side acceptance criteria (spec §12; design §12 map), run against a fake mods API.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { mkdtempSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fakeApi, hooksOf, procStat, texts } from './fake_api.ts'

const PREFIX = '/prefix'
const FLEET = `${PREFIX}/state/o11y/fleets/-work-proj`
let instance = 0
const iso = (msAgo: number) => new Date(Date.now() - msAgo).toISOString()
const header = (msAgo: number) => ({ v: 1, generated_at: iso(msAgo), stale_after_s: 900, sources: ['ledger/runs.jsonl'] })

function world(env: Record<string, string> = {}, authorized = true) {
  const f = fakeApi(mkdtempSync(join(tmpdir(), 'o11y-dash-')), { HOME: '/home/u', AGENT_SYS_HOME: PREFIX, ...env })
  f.put('/proc/self/stat', procStat(4242, '100'))
  f.put('/proc/self/environ', '')
  if (authorized) f.put(`${PREFIX}/state/activation/sid-main.json`, { v: 1, session_id: 'sid-main', proc: '4242:100' })
  f.put(`${PREFIX}/state/o11y/sessions/sid-main.json`, { v: 1, session_id: 'sid-main', fleet_dir: FLEET, role: 'main', pinned_at: iso(0) })
  f.put(`${FLEET}/facts/general.json`, {
    ...header(1000),
    task: { task_id: 't', title: 'GLM tput', metric: { name: 'tput', unit: 'tok/s', direction: 'higher' }, baseline: { value: 100 }, target: { value: 200 } },
    best: { value: 150, run_ids: ['r1'], vs_baseline_pct: 50, of_target_pct: 75 },
    spend: { tokens_new: 2_000_000, tokens_cache_read: 9_000_000, wall_s: 3600 },
    progress: { gain_abs: 50, gain_pct: 50, per_hour_pct: 50, per_mtok_pct: 25 },
    machines: [{ node: 'm135', task: 'EP8 decode', session: 'main', source: 'ledger' }],
  })
  f.put(`${FLEET}/facts/detail.json`, {
    ...header(1000),
    current_runs: [{ run_id: 'r2', theme: 'EP8 decode', point: 'explore', machines: ['m135'], session: 'main', started_at: iso(60_000) }],
    recent_runs: [{ run_id: 'r1', theme: 'fused moe', status: 'kept', value: 150, delta_pct: 3, new_best: true }],
    next: [{ theme: 'MTP depth 3' }],
    machines: [{ node: 'm135', runs: 'r2 decode' }],
    now: [{ session_id: 'sid-main', name: 'main', role: 'main', activity: 'run EP8 decode (explore)', status: 'busy' },
      { session_id: 'sid-kf', name: 'kf', role: 'child', activity: 'waiting (permission)', status: 'waiting' }],
  })
  f.put(`${FLEET}/facts/kernelforge.json`, {
    ...header(2 * 3600_000), // older than stale_after_s
    hot_ops: [{ profile_id: 'p', role: 'decode', ops: [{ name: 'fused_moe', share_pct: 31.2 }] }],
    campaigns: [{ campaign_root: '/r', operator_ids: ['fused_moe'], status: 'running', age_s: 600, gain_pct: 7, gain_pct_per_hour: 42, source: 'state' },
      { campaign_root: '/c/x', operator_ids: ['mla'], status: 'running', iterations: 12, best_speedup: 1.31, source: 'reported', problem: 'reported, not readable here: not a directory' }],
    ops: [{ op_id: 'fused_moe', stage: 'campaign' }],
  })
  f.put(`${FLEET}/logs/events.jsonl`, JSON.stringify({ v: 1, ts: iso(0), severity_text: 'WARN', severity_number: 13, event_name: 'o11y.machine.lost', body: 'm137 reclaimed', attributes: {} }) + '\n')
  return f
}

const activeRegistry = (f: any, sid = 'sid-main') =>
  f.put(`${FLEET}/registry/sessions.json`, { v: 1, generated_at: iso(0), main_session_id: sid, sessions: [{ session_id: sid, pid: 1, alive: true, role: 'main', status: 'idle', active: true }] })

// The shipped single-file bundle: each import is a fresh instance of all display state, as a plugin reload is.
// protocol.test.ts checks the bundle is built from the current sources.
async function load() {
  return hooksOf((await import(`../../plugins/agent-sys-o11y-dash/mods/dist/display.js?i=${++instance}`)).register)
}
const pane = async (f: any, emit: any) => texts(await emit(f.$, 'ui.render', { component: 'Pane', requestId: 'o11y' }))
const band = async (f: any, emit: any) => texts(await emit(f.$, 'ui.render', { component: 'AbovePrompt' }))

test('criterion 17: the band appears within one poll of the registry listing the active main; each tab shows its contents, age and stale mark', async () => {
  const f = world()
  const { emit } = await load()
  await emit(f.$, 'session.start')
  await f.tick()
  assert.deepEqual(await band(f, emit), [], 'not active before the registry lists it')
  activeRegistry(f)
  await f.tick() // one poll
  const b = (await band(f, emit)).join(' ')
  assert.match(b, /tput 150 \+50\.0% \(tgt 200\)/)
  assert.match(b, /WARN .* m137 reclaimed/)
  await emit(f.$, 'command.run', { command: 'as_o11y-general', args: '' })
  assert.match((await pane(f, emit)).join('\n'), /updated \dm ago[\s\S]*tokens 2\.0M new \+ 9\.0M cache reads/)
  await emit(f.$, 'command.run', { command: 'as_o11y-detail', args: '' })
  assert.match((await pane(f, emit)).join('\n'), /▶ r2 EP8 decode \[explore\] @m135[\s\S]*next: MTP depth 3/)
  await emit(f.$, 'command.run', { command: 'as_o11y-kf', args: '' })
  const kf = (await pane(f, emit)).join('\n')
  assert.match(kf, /⚠ stale 2h00m/)
  assert.match(kf, /31\.2%  fused_moe/)
  await emit(f.$, 'command.run', { command: 'as_o11y-log', args: '' })
  assert.match((await pane(f, emit)).join('\n'), /WARN  m137 reclaimed/)
})

test('criterion 4 (display side): a vetoed session never shows the display', async () => {
  const f = world({ AGENT_SYS_O11Y: 'child' })
  activeRegistry(f)
  const { emit } = await load()
  await emit(f.$, 'session.start')
  await f.tick()
  assert.deepEqual(await band(f, emit), [])
  const r = await emit(f.$, 'command.run', { command: 'as_o11y', args: '' })
  assert.match(r.text, /AGENT_SYS_O11Y=child/)
})

test('criterion 27 (display side): an invalid facts file shows its problem, the others still render, and it recovers', async () => {
  const f = world()
  activeRegistry(f)
  const { emit } = await load()
  await emit(f.$, 'session.start')
  f.put(`${FLEET}/facts/general.json`, '{"v": 1, "generated_at": ')
  await f.tick()
  assert.match((await pane(f, emit)).join('\n'), /invalid facts\/general\.json/)
  await emit(f.$, 'command.run', { command: 'as_o11y-detail', args: '' })
  assert.match((await pane(f, emit)).join('\n'), /r2 EP8 decode/)
  f.put(`${FLEET}/facts/general.json`, { ...header(0), task: null, best: null, spend: { tokens_new: 1, tokens_cache_read: 0, wall_s: 1 }, progress: { gain_abs: null, gain_pct: null } })
  await f.tick()
  await emit(f.$, 'command.run', { command: 'as_o11y-general', args: '' })
  assert.match((await pane(f, emit)).join('\n'), /task: not recorded yet/)
})

test('criterion 18 (dispatch): every sub-key command reaches its tab, mode, band toggle or form', async () => {
  const f = world()
  activeRegistry(f)
  const opened: any[] = []
  f.$.ui.open = async (o: any) => (opened.push(o), { isPlaced: true })
  const { emit } = await load()
  await emit(f.$, 'session.start')
  await f.tick()
  const snippet = (await import('../../plugins/agent-sys-o11y-dash/keybindings.snippet.json', { with: { type: 'json' } })).default
  const commands = Object.values(snippet.bindings[0].bindings).map((a: any) => a.replace('command:', ''))
  assert.equal(commands.length, 11)
  for (const c of commands) {
    const r = await emit(f.$, 'command.run', { command: c, args: '' })
    assert.deepEqual(r, {}, c)
  }
  assert.ok(opened.some((o) => o.id === 'o11y-menu'))
  for (const t of ['trigger', 'analysis', 'display']) assert.ok(opened.some((o) => o.id === 'o11y-cfg' && o.title.endsWith(t)), t)
  assert.ok(opened.some((o) => o.id === 'o11y' && o.columns === 96), 'wide mode reopened the pane wider')
})

test('config forms: a value outside the schema is refused; a valid one is written whole', async () => {
  const f = world()
  activeRegistry(f)
  const { emit } = await load()
  await emit(f.$, 'session.start')
  await f.tick()
  await emit(f.$, 'command.run', { command: 'as_o11y-cfg-trigger', args: '' })
  const form = await emit(f.$, 'ui.render', { component: 'Pane', requestId: 'o11y-cfg' })
  const field = form.children.find((c: any) => c.key === 'cfg-trigger-kick.interval_s')
  await field.onSubmit('5')
  assert.match(texts(await emit(f.$, 'ui.render', { component: 'Pane', requestId: 'o11y-cfg' }))[0], /not saved: \/kick\/interval_s: must be >= 60/)
  await field.onSubmit('120')
  assert.equal(f.get(`${FLEET}/config/trigger.json`).kick.interval_s, 120)
  f.put(PREFIX + '/state/activation/sid-main.json', { v: 1, session_id: 'sid-main', proc: '4242:101' })
  await field.onSubmit('240')
  assert.equal(f.get(`${FLEET}/config/trigger.json`).kick.interval_s, 120, 'an open form cannot write after revocation')
})

test('config forms: an array field (sources.campaign_roots) is edited as JSON and checked against the schema', async () => {
  const f = world()
  activeRegistry(f)
  const { emit } = await load()
  await emit(f.$, 'session.start')
  await f.tick()
  await emit(f.$, 'command.run', { command: 'as_o11y-cfg-analysis', args: '' })
  const form = await emit(f.$, 'ui.render', { component: 'Pane', requestId: 'o11y-cfg' })
  const field = form.children.find((c: any) => c.key === 'cfg-analysis-sources.campaign_roots')
  assert.equal(field.value, '[]')
  const note = async () => texts(await emit(f.$, 'ui.render', { component: 'Pane', requestId: 'o11y-cfg' }))[0]
  await field.onSubmit('[{"from": "/a"}]')
  assert.match(await note(), /not saved: .*to/)
  await field.onSubmit('not json')
  assert.match(await note(), /not JSON/)
  await field.onSubmit('[{"from": "/a", "to": "/b"}]')
  assert.deepEqual(f.get(`${FLEET}/config/analysis.json`).sources.campaign_roots, [{ from: '/a', to: '/b' }])
})

test('rotation: right after logs/events.jsonl rotated, the log tab continues from events.jsonl.1', async () => {
  const f = world()
  activeRegistry(f)
  const ev = (body: string, sev = 'INFO') => JSON.stringify({ v: 1, ts: iso(0), severity_text: sev, severity_number: 9, event_name: 'o11y.x', body, attributes: {} }) + '\n'
  f.put(`${FLEET}/logs/events.jsonl.1`, ev('before rotation', 'WARN'))
  f.put(`${FLEET}/logs/events.jsonl`, ev('after rotation'))
  const { emit } = await load()
  await emit(f.$, 'session.start')
  await f.tick()
  await emit(f.$, 'command.run', { command: 'as_o11y-log', args: '' })
  const out = (await pane(f, emit)).join('\n')
  assert.match(out, /before rotation[\s\S]*after rotation/)
})

test('tab 0 "all" is the default: a brief of every tab and the configuration in effect', async () => {
  const f = world()
  activeRegistry(f)
  f.put(`${FLEET}/config/trigger.json`, { v: 1, kick: { interval_s: 600 }, packup: { every_n_kicks: 2 }, task_book: 'book.md' })
  const { emit } = await load()
  await emit(f.$, 'session.start')
  await f.tick()
  const out = (await pane(f, emit)).join('\n')
  for (const re of [/── general · \dm ago/, /tput: base 100 · best 150 \+50\.0% · target 200/, /── detail/, /next: MTP depth 3/, /main \[main\]: run EP8 decode \(explore\)\n  ▶ r2 EP8 decode \[explore\] @m135\nkf \[child\]: waiting \(permission\)/, /machines \(1\):\n  m135 EP8 decode · main/,
    /Forge campaigns 2 \(2 running, 1 not readable here\)\noperators tracked 1/,
    /── KernelForge · stale 2h00m/, /prefill: not focused/, /decode: fused_moe 31%/, /── log/, /WARN  m137 reclaimed/, /── config in effect/,
    /kick 10m · packup \/2 kicks or 1h00m/, /task book book\.md/, /refresh \/10 calls \/3 turns · rotate 100 MB/, /log \/\d+ calls \/\d+ turns · slow \d+m/, /extract sonnet\/medium · log \S+\/\S+/]) assert.match(out, re)
  assert.doesNotMatch(out, /common\/mix/)
  // sections set apart: a blank line before every section header but the first
  const lines = out.split('\n')
  const heads = lines.map((l, i) => [l, i] as const).filter(([l]) => l.startsWith('── '))
  assert.equal(heads.length, 5)
  for (const [, i] of heads.slice(1)) assert.equal(lines[i - 1].trim(), '', `blank line before ${lines[i]}`)
  const width = Math.max(...out.split('\n').map((l) => l.length))
  assert.ok(width <= 50, `fits the 50-column narrow pane (${width} columns)`)
})

test('KernelForge tab: hot ops for prefill and decode always, "not focused" without a profile, other roles under common/mix', async () => {
  const f = world()
  activeRegistry(f)
  const kf = f.get(`${FLEET}/facts/kernelforge.json`)
  kf.hot_ops = [{ profile_id: 'p1', role: 'prefill', ops: [{ name: 'gemm_a', share_pct: 40 }] }, { profile_id: 'p2', role: 'mixed', ops: [{ name: 'attn_m', share_pct: 12.5 }] }]
  f.put(`${FLEET}/facts/kernelforge.json`, kf)
  const { emit } = await load()
  await emit(f.$, 'session.start')
  await f.tick()
  await emit(f.$, 'command.run', { command: 'as_o11y-kf', args: '' })
  assert.match((await pane(f, emit)).join('\n'), /hot ops \(prefill\):\n +40\.0% +gemm_a\nhot ops \(decode\):\n +not focused\nhot ops \(common\/mix\):\n +12\.5% +attn_m/)
})

test('detail.child_next: each child\'s own next point, in the detail and all tabs', async () => {
  const f = world()
  activeRegistry(f)
  const d = f.get(`${FLEET}/facts/detail.json`)
  d.child_next = [{ session_id: 'sid-kf', name: 'dsv41-kf', next: [{ theme: 'fused indexer v2' }, { theme: 'mla decode', blocked_on: 'profile' }] }]
  f.put(`${FLEET}/facts/detail.json`, d)
  const { emit } = await load()
  await emit(f.$, 'session.start')
  await f.tick()
  assert.match((await pane(f, emit)).join('\n'), /next: MTP depth 3\ndsv41-kf next: fused indexer v2/)
  await emit(f.$, 'command.run', { command: 'as_o11y-detail', args: '' })
  assert.match((await pane(f, emit)).join('\n'), /next: MTP depth 3\n  dsv41-kf next: fused indexer v2/)
})

test('narrow pane: the tab row (five tabs, mode, level) fits its 50 columns', async () => {
  const f = world()
  activeRegistry(f)
  const { emit } = await load()
  await emit(f.$, 'session.start')
  await f.tick()
  await emit(f.$, 'command.run', { command: 'as_o11y-log', args: '' }) // the log tab adds the level button
  const tree = await emit(f.$, 'ui.render', { component: 'Pane', requestId: 'o11y' })
  const row = tree.children[0]
  const width = row.children.reduce((n: number, b: any) => n + `${b.hotkey}: ${b.label}`.length, 0) + (row.children.length - 1) * row.columnGap
  assert.ok(width <= 50, `${width} columns`)
})

test('detail: what each session does now comes first; general: machines in use; KF: campaigns not readable here are named', async () => {
  const f = world()
  activeRegistry(f)
  const { emit } = await load()
  await emit(f.$, 'session.start')
  await f.tick()
  await emit(f.$, 'command.run', { command: 'as_o11y-detail', args: '' })
  const det = await pane(f, emit)
  assert.deepEqual(det.slice(1, 5), ['sessions:', 'main [main]: run EP8 decode (explore)', '  ▶ r2 EP8 decode [explore] @m135', 'kf [child]: waiting (permission)'])
  await emit(f.$, 'command.run', { command: 'as_o11y-general', args: '' })
  assert.match((await pane(f, emit)).join('\n'), /machines \(1\):\n  m135 EP8 decode · main/)
  await emit(f.$, 'command.run', { command: 'as_o11y-kf', args: '' })
  const kf = (await pane(f, emit)).join('\n')
  assert.match(kf, /Forge campaigns \(2\):/)
  assert.match(kf, /mla running it 12 best 1\.31x · reported, not readable here \(not a directory\)/)
  assert.match(kf, /operators tracked \(1\):/)
  const g = f.get(`${FLEET}/facts/general.json`)
  g.machines = []
  f.put(`${FLEET}/facts/general.json`, g)
  await f.tick()
  await emit(f.$, 'command.run', { command: 'as_o11y-general', args: '' })
  assert.match((await pane(f, emit)).join('\n'), /machines: none recorded/)
})

test('a facts file failing its schema on one value is still shown, with the problem on top', async () => {
  const f = world()
  activeRegistry(f)
  const d = f.get(`${FLEET}/facts/detail.json`)
  d.machines = [{ node: 'm135', source: 'from-a-newer-analyzer' }] // an enum value this display does not know
  f.put(`${FLEET}/facts/detail.json`, d)
  const { emit } = await load()
  await emit(f.$, 'session.start')
  await f.tick()
  await emit(f.$, 'command.run', { command: 'as_o11y-detail', args: '' })
  const out = (await pane(f, emit)).join('\n')
  assert.match(out, /! invalid facts\/detail\.json: .*source/)
  assert.match(out, /main \[main\]: run EP8 decode \(explore\)/)
  assert.match((await pane(f, emit)).join('\n'), /next: MTP depth 3/)
})

test('detail: open runs are grouped under the session that runs them (newest first, "+N more" in narrow)', async () => {
  const f = world()
  activeRegistry(f)
  const d = f.get(`${FLEET}/facts/detail.json`)
  d.current_runs.push(
    { run_id: 'r3', theme: 'tool2 per-op', session: 'main', started_at: iso(1000), hypothesis: 'h3' },
    { run_id: 'r4', theme: 'forge r4', session: 'sid-kf', started_at: iso(5000) },
    { run_id: 'r5', theme: 'umbrella', session: null, started_at: iso(9000) },
  )
  f.put(`${FLEET}/facts/detail.json`, d)
  const { emit } = await load()
  await emit(f.$, 'session.start')
  await f.tick()
  await emit(f.$, 'command.run', { command: 'as_o11y-detail', args: '' })
  const narrow = (await pane(f, emit)).slice(1, 9)
  assert.deepEqual(narrow, [
    'sessions:', 'main [main]: run EP8 decode (explore)', '  ▶ r3 tool2 per-op', '    +1 more',
    'kf [child]: waiting (permission)', '  ▶ r4 forge r4',
    '(session not recorded)', '  ▶ r5 umbrella',
  ])
  await emit(f.$, 'command.run', { command: 'as_o11y-mode', args: 'wide' })
  const wide = (await pane(f, emit)).join('\n')
  assert.match(wide, /main \[main\]: run EP8 decode \(explore\)\n  ▶ r3 tool2 per-op\n      hyp: h3\n  ▶ r2 EP8 decode \[explore\] @m135\nkf \[child\]/)
  await emit(f.$, 'command.run', { command: 'as_o11y-all', args: '' })
  assert.match((await pane(f, emit)).join('\n'), /main \[main\]: run EP8 decode \(explore\)\n  ▶ r3 tool2 per-op\n    \+1 more\nkf \[child\]: waiting \(permission\)\n  ▶ r4 forge r4/)
})

test('detail and all tabs: cyan only on section headers; a bold "sessions:" subheader heads the sessions block', async () => {
  const f = world()
  activeRegistry(f)
  const { emit } = await load()
  await emit(f.$, 'session.start')
  await f.tick()
  const textsOf = (n: any): any[] => (!n || typeof n !== 'object' ? [] : [...(n.type === 'Text' ? [n] : []), ...(n.children ?? []).flatMap(textsOf)])
  for (const tab of ['all', 'detail']) {
    await emit(f.$, 'command.run', { command: `as_o11y-${tab}`, args: '' })
    const ts = textsOf(await emit(f.$, 'ui.render', { component: 'Pane', requestId: 'o11y' }))
    for (const t of ts) if (t.color === 'cyan' || t.color === 'blue') assert.match(t.children[0], /^── /, `${tab}: ${t.children[0]}`)
    const i = ts.findIndex((t) => t.children[0] === 'sessions:')
    assert.ok(i >= 0 && ts[i].bold === true && !ts[i].color, `${tab}: bold, uncoloured "sessions:"`)
    assert.match(ts[i + 1].children[0], /^main \[main\]: /)
  }
})

test('display stays dormant despite stale registry and pin, starts on consent and stops at /clear', async () => {
  for (const disabled of [true, false]) {
    const f = world({ AGENT_SYS_DISABLED: disabled ? 'yes' : 'off', AGENT_SYS_O11Y: 'true' }, disabled)
    activeRegistry(f)
    const { emit } = await load()
    await emit(f.$, 'session.start')
    await emit(f.$, 'turn.start')
    await f.tick()
    assert.equal(f.timers.length, 0)
    assert.deepEqual(await band(f, emit), [])
    if (disabled) continue
    f.put(`${PREFIX}/state/activation/sid-main.json`, { v: 1, session_id: 'sid-main', proc: '4242:100' })
    await emit(f.$, 'turn.start')
    await f.tick()
    assert.ok((await band(f, emit)).length)
    f.session.id = 'sid-cleared'
    await f.tick()
    assert.equal(f.timers.length, 0)
    assert.deepEqual(await band(f, emit), [])
  }
})

test('revoked grants stop the display on poll, command and turn start', async () => {
  for (const event of ['poll', 'command.run', 'turn.start']) {
    const f = world()
    const { emit } = await load()
    activeRegistry(f)
    await emit(f.$, 'session.start')
    await f.tick()
    assert.ok((await band(f, emit)).length)
    f.put(PREFIX + '/state/activation/sid-main.json', { v: 1, session_id: 'sid-main', proc: '4242:101' })
    if (event === 'poll') await f.tick()
    else await emit(f.$, event, { command: 'as_o11y', args: '' })
    assert.equal(f.timers.length, 0)
    assert.deepEqual(await band(f, emit), [])
    assert.deepEqual(await pane(f, emit), [])
  }
})
