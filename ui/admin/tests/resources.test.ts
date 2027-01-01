import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import test from 'node:test';
import {
  bytes, currentModel, liveUntil, measure, mergeResources, modelKey, modelsWithRates, percent, resourcePolling, resourceReader, stale, timeOf, trend,
  type Model, type ResourceReport, type Sample,
} from '../src/resources.ts';
import { adminServer } from './vite-unit.ts';

test('unknown telemetry stays distinct from zero, tiny readings and binary units', () => {
  for (const missing of [null, undefined, NaN, Infinity]) {
    assert.equal(bytes(missing), '—');
    assert.equal(measure(missing, '%'), '—');
    assert.equal(timeOf(missing), '—');
  }
  assert.equal(timeOf(1e16), '—');
  assert.equal(bytes(-1), '—');
  assert.equal(bytes(0, true), '0 B/s');
  assert.equal(bytes(1024 * 1536, true), '1.5 MiB/s');
  assert.equal(bytes(1024 ** 4), '1 TiB');
  assert.equal(measure(0, '%'), '0%');
  assert.equal(measure(.01, ' tok/s'), '<0.1 tok/s');
  assert.equal(percent(0, 100), 0);
  assert.equal(percent(1, 4), 25);
  assert.equal(percent(1, 0), null);
  assert.equal(percent(null, 2), null);
});

test('models must be loaded with fresh observations at the host sampling time', () => {
  assert.equal(stale(1, 16), false);
  assert.equal(stale(1, 16.1), true);
  assert.equal(stale(17, 16), true);
  assert.equal(stale(null, 1), true);
  const sample = { at: 22 };
  assert.equal(currentModel(sample, { status: 'loaded', at: 7 }), true);
  assert.equal(currentModel(sample, { status: 'loaded', at: 6 }), false);
  assert.equal(currentModel(sample, { status: 'loaded', at: 23 }), false);
  for (const status of ['unavailable', 'loading', 'unloaded', 'sleeping']) {
    assert.equal(currentModel(sample, { status, at: 22 }), false);
  }
});

test('trends respect real time, missing readings, window boundaries and sampling gaps', () => {
  const samples = [
    { at: 14, cpuPercent: 80 }, { at: 15, cpuPercent: 0 }, { at: 20, cpuPercent: 100 },
    { at: 25, cpuPercent: null }, { at: 30, cpuPercent: 50 }, { at: 75, cpuPercent: 30 },
  ];
  const plot = trend(samples, s => s.cpuPercent, 60, 5, 100);
  assert.deepEqual(plot.points.map(p => p.at), [15, 20, 30, 75]);
  assert.deepEqual(plot.points.map(p => p.x), [0, 26.7, 80, 320]);
  assert.deepEqual(plot.points.map(p => p.y), [47, 3, 25, 33.8]);
  assert.equal(plot.line.match(/M/g)?.length, 3);
  assert.equal(plot.fill.match(/Z/g)?.length, 3);
  assert.deepEqual(trend(samples, () => null, 60, 5), { points: [], fill: '', line: '' });
});

test('a first reading is centered and short histories use the available time span', () => {
  const samples: Sample[] = [{ at: 1, cpuPercent: 0 }];
  const positions = () => trend(samples, s => s.cpuPercent, 900, 5).points.map(p => p.x);
  assert.deepEqual(positions(), [160]);
  samples.push({ at: 6, cpuPercent: 8 }, { at: 16, cpuPercent: 12 });
  assert.deepEqual(positions(), [0, 106.7, 320]);
});

test('retain historical charts after unload but skip empty metrics for status-only models', () => {
  const main: Model = { role: 'main', name: 'main' };
  const samples: Sample[] = [
    { at: 1, models: [{ ...main, status: 'loaded', at: 1, generationTps: 0 }] },
    { at: 180, models: [
      { ...main, status: 'sleeping', at: 180, generationTps: 8 },
      { role: 'embedding', name: 'embeddings', status: 'loaded', at: 180, context: 32768, slots: 4 },
    ] },
  ];
  assert.deepEqual([...modelsWithRates(samples, 900).keys()], [modelKey(main)]);
  assert.equal(modelsWithRates(samples, 60).size, 0);
});

test('model charts never join different workers, repeated or sleeping model samples', () => {
  const primary: Model = { role: 'main', name: 'primary' };
  function sample(at: number, overrides: Model = {}): Sample {
    const model = { ...primary, at, status: 'loaded', generation: 'a', promptTps: 7, ...overrides };
    return { at, models: [{ ...model, name: 'other', promptTps: 19 }, model] };
  }
  const samples = [
    sample(10), sample(15, { at: 10 }), sample(20, { promptTps: 0 }),
    sample(25, { generation: 'b' }), sample(30, { generation: 'b' }), sample(35, { status: 'sleeping' }),
  ];
  const rates = modelsWithRates(samples, 900).get(modelKey(primary)!)!;
  const plot = trend(rates, row => row.promptTps, 900, 5, undefined, 320, samples);
  assert.deepEqual(plot.points.map(p => [p.at, p.value]), [[10, 7], [20, 0], [25, 7], [30, 7]]);
  assert.equal(plot.line.match(/M/g)?.length, 3);
});

test('status-only embeddings cannot borrow rates from a same-name main model', () => {
  const main: Model = { role: 'main', name: 'same', status: 'loaded', at: 1, promptTps: 12 };
  const embedding: Model = { role: 'embedding', name: 'same', status: 'loaded', at: 1, slots: 4 };
  const sample = { at: 1, models: [main, embedding] };
  const rates = modelsWithRates([sample], 60);
  assert.deepEqual([...rates.keys()], [modelKey(main)]);
  assert.notEqual(modelKey(main), modelKey(embedding));
  assert.equal(rates.get(modelKey(main)!)?.[0].promptTps, 12);
  assert.equal(rates.has(modelKey(embedding)!), false);
  const untagged = { ...main, role: null };
  assert.equal(modelsWithRates([{ at: 1, models: [untagged] }], 60).size, 0);
  assert.equal(modelKey(untagged), undefined);
});

test('same-name models keep independent worker boundaries and stale observations across row reordering', () => {
  const main: Model = { role: 'main', name: 'same', status: 'loaded', generation: 'a', generationTps: 1 };
  const embedding: Model = { ...main, role: 'embedding', promptTps: 2 };
  const samples: Sample[] = [
    { at: 20, models: [{ ...main, at: 20 }, { ...embedding, at: 20 }] },
    { at: 25, models: [{ ...embedding, at: 25 }, { ...main, at: 25, generation: 'b' }] },
    { at: 30, models: [{ ...main, at: 30, generation: 'b' }, { ...embedding, at: 10 }] },
    { at: 35, models: [{ ...embedding, at: 35 }, { ...main, at: 35, generation: 'b' }] },
  ];
  assert.equal(modelsWithRates(samples, 60).size, 2);
  assert.deepEqual([...modelsWithRates([samples[2]], 60).keys()], [modelKey(main)]);
  const indexed = modelsWithRates(samples, 60);
  const plot = (model: Model) => trend(indexed.get(modelKey(model)!)!,
    row => model.role === 'embedding' ? row.promptTps : row.generationTps, 60, 5);
  assert.deepEqual(plot(main).points.map(p => [p.at, p.value]), [[20, 1], [25, 1], [30, 1], [35, 1]]);
  assert.deepEqual(plot(embedding).points.map(p => [p.at, p.value]), [[20, 2], [25, 2], [35, 2]]);
  assert.equal(plot(main).line.match(/M/g)?.length, 2);
  assert.equal(plot(embedding).line.match(/M/g)?.length, 2);
});

const worker: Model = {
  role: 'main', name: 'worker', generation: 'a', status: 'loaded', statusAt: 99, at: 96, slotsAt: 98,
  promptTps: 0, generationTps: 0, nativeGenerationTps: 15, queued: 2, highWater: 1234,
  slots: 8, used: 4321, context: 10000, liveActive: 2, liveUsed: 7500, idleCached: 1250, idleReportedSlots: 4,
  livePromptTps: 0, liveGenerationTps: 43.5, liveIntervalMs: 500, liveAt: 100, liveStatus: 'live',
  livePromptWindowMs: 2985, liveGenerationWindowMs: 2500,
};

test('live readings expire independently of settlement, including slow and throttled sampling', () => {
  for (const [liveIntervalMs, lifetime] of [[100, 1.5], [500, 1.5], [1700, 5.1], [5000, 15], [8000, 15]]) {
    const model = {...worker, at: 1, liveIntervalMs};
    assert.equal(liveUntil(model, 100), 100 + lifetime);
    assert.equal(liveUntil(model, 100 + lifetime), 100 + lifetime);
    assert.equal(liveUntil(model, 100 + lifetime + .001), undefined);
    assert.equal(liveUntil(model, 99), undefined);
  }
  for (const liveStatus of ['waiting', 'stale', 'error', 'sleep', 'disabled', 'unsafe', 'unverified', null] as const) {
    assert.equal(liveUntil({...worker, liveStatus}, 100), undefined);
  }
  for (const change of [{status: 'unavailable'}, {status: 'sleeping'}, {role: null},
    {liveAt: null}, {liveIntervalMs: NaN}, {liveIntervalMs: 0}] as const) {
    assert.equal(liveUntil({...worker, ...change}, 100), undefined);
  }
  assert.equal(liveUntil({...worker, liveStatus: 'partial'}, 100), 101.5);
  assert.equal(liveUntil({...worker, role: 'embedding', liveStatus: 'partial'}, 100), 101.5);
});

test('short embedding requests survive missed slot samples without joining a reloaded worker or the main role', () => {
  const row = (at: number, promptTps: number | null, generation: string, livePromptTps?: number): Sample => ({
    at, models: [
      {...worker, at, liveAt: at, liveStatus: 'error', promptTps: 45},
      {...worker, role: 'embedding', at, liveAt: at, generation, promptTps, livePromptTps,
        liveStatus: livePromptTps == null ? 'partial' : 'live'},
    ],
  });
  const samples = [row(100, null, 'a'), row(105, 14, 'a'), row(110, 0, 'a', 0), row(115, 5, 'b', 2)];
  const live = modelsWithRates(samples, 60, 'live');
  assert.deepEqual([...live.keys()], ['embedding:worker']);
  assert.deepEqual(live.get('embedding:worker')!.map(p => p.promptTps), [0, 2]);
  const settled = modelsWithRates(samples, 60);
  const embedding = settled.get('embedding:worker')!;
  assert.deepEqual(embedding.map(p => p.promptTps), [14, 0, 5]);
  assert.deepEqual(embedding.map(p => p.breakBefore), [true, false, true]);
  assert.ok(embedding.every(p => p.generationTps === undefined));
  assert.ok(settled.get('main:worker')!.every(p => p.promptTps === 45));
});

test('live history uses the observation timestamp, retains first samples and breaks at discontinuities', () => {
  function row(at: number, override: Partial<Model> = {}): Sample {
    return {at, intervalMs: 100, models: [{...worker, liveAt: at, ...override}]};
  }
  const samples = [
    row(100, {liveAt: 99.9}), row(100.1, {liveAt: 99.9, liveUsed: 8750}),
    row(100.4, {liveGenerationTps: 0}), row(100.6, {liveStatus: 'error'}),
    row(100.7), row(100.8, {generation: 'b'}), row(101, {generation: 'b', liveAt: 100.75}),
    row(101.7, {generation: 'b'}), row(102, {generation: 'b', liveStatus: 'partial', liveGenerationTps: null}),
    row(102.5, {generation: 'b'}), row(103, {generation: 'b', liveAt: 104}),
  ];
  const tracks = modelsWithRates(samples, 60, 'live').get('main:worker')!;
  const generation = trend(tracks, r => r.generationTps, 60, 5, undefined, 320, samples);
  assert.deepEqual(generation.points.map(p => p.at), [99.9, 100.4, 100.7, 100.8, 100.75, 101.7, 102.5]);
  assert.equal(generation.points[1].value, 0);
  assert.equal(generation.line.match(/M/g)?.length, 6);
  const prefill = trend(tracks, r => r.promptTps, 60, 5, undefined, 320, samples);
  assert.equal(prefill.line.match(/M/g)?.length, 5);
  assert.ok(prefill.points.every(p => !p.value));
  const old = row(102, {liveAt: undefined, liveStatus: undefined, liveGenerationTps: undefined,
    generationTps: 85, livePromptTps: undefined});
  assert.equal(modelsWithRates([old], 60, 'live').size, 0);
  assert.equal(modelsWithRates([old], 60, 'native').get('main:worker')?.[0].generationTps, 85);
});

test('live cadence changes break the line even when a host tick repeats the last observation', () => {
  function row(at: number, liveIntervalMs: number, liveAt = at, value: number | null = 0): Sample {
    return {at, intervalMs: 100, models: [{...worker, at, liveAt, liveIntervalMs,
      liveStatus: value == null ? 'partial' : 'live', livePromptTps: value, liveGenerationTps: value}]};
  }
  const first = row(100, 100, 100, 12);
  const chart = (samples: Sample[], source: 'native' | 'live' = 'live') => {
    const rates = modelsWithRates(samples, 60, source).get('main:worker')!;
    return trend(rates, r => r.generationTps, 60, 5, undefined, 320, samples);
  };
  for (const repeated of [false, true]) {
    const next = (ms: number) => [first, repeated ? row(100.1, ms, 100, 12) : row(100.1, ms),
      row(100.2, ms, 100.13), row(100.3, ms, 100.23)];
    const changed = chart(next(200));
    assert.equal(changed.line.match(/M/g)?.length, 2);
    assert.deepEqual(changed.points.map(p => p.value), repeated ? [12, 0, 0] : [12, 0, 0, 0]);
    assert.equal(chart(next(100)).line.match(/M/g)?.length, 1);
    assert.equal(chart(next(200), 'native').line.match(/M/g)?.length, 1);
  }
  const partial = chart([first, row(100.1, 200, 100.1, null), row(100.2, 200, 100.1), row(100.3, 200)]);
  assert.deepEqual(partial.points.map(p => p.at), [100, 100.1, 100.3]);
  assert.equal(partial.line.match(/M/g)?.length, 2);
});

test('a full ten minute live chart remains pixel bounded and separate from native updates', () => {
  const samples = Array.from({length: 6000}, (_, i) => ({
    at: i / 10, intervalMs: 100, models: [{...worker, at: Math.floor(i / 50) * 5,
      liveAt: i / 10, liveIntervalMs: 100, liveGenerationTps: i % 120}],
  }));
  const live = modelsWithRates(samples, 600, 'live').get('main:worker')!;
  const native = modelsWithRates(samples, 600, 'native').get('main:worker')!;
  assert.equal(live.length, 6000);
  assert.equal(native.length, 120);
  const line = trend(live, p => p.generationTps, 600, 5, undefined, 320, samples);
  assert.equal(line.line.match(/M/g)?.length, 1);
  assert.ok(line.points.length <= 642);
  assert.equal(Math.max(...line.points.map(p => p.value)), 119);
});

test('pixel buckets preserve both extrema, end points and gaps even inside one pixel', () => {
  const data = [2, 100, 1, 50, 30, 10, 0, 90, 40];
  const rows = data.map((value, i) => ({ value, at: i / 10, breakBefore: i === 4 }));
  const chart = trend(rows, row => row.value, 600, .1, 100, 1);
  assert.deepEqual(chart.points.map(p => p.value), [2, 100, 1, 50, 30, 0, 90, 40]);
  assert.equal(chart.line.match(/M/g)?.length, 2);
  const dense = Array.from({length: 6000}, (_, i) => ({ at: i / 10, value: i % 100 }));
  assert.ok(trend(dense, p => p.value, 600, .1, 100, 150).points.length <= 302);
});

test('cadence changes keep original host intervals and distinguish sub-second and cross-day points', () => {
  const rows = [{ at: 0, intervalMs: 5000 }, { at: 5, intervalMs: 5000 },
    { at: 5.1, intervalMs: 100, breakBefore: true }, { at: 5.2, intervalMs: 100 }];
  const plot = trend(rows, () => 1, 600, .1);
  assert.equal(plot.line.match(/M/g)?.length, 2);
  const day = new Date(2026, 0, 1).getTime() / 1000;
  assert.notEqual(timeOf(day + .11, day), timeOf(day + .19, day));
  assert.match(timeOf(day - .1, day), /^12\/31 /);
});

test('slots change between independent model observations without repeating or disconnecting rates', () => {
  const rows: Sample[] = Array.from({ length: 101 }, (_, i) => {
    const at = i / 10 + 1;
    return { at, models: [{ at: Math.floor((at - 1) / 5) * 5 + .9, status: 'loaded', generation: 55,
      promptTps: i, used: i, slotsAt: at, role: 'main', name: 'test' }] };
  });
  const rates = modelsWithRates(rows, 60).get('main:test')!;
  assert.deepEqual(rates.map(r => r.promptTps), [0, 50, 100]);
  assert.deepEqual(rates.map(r => r.at), [.9, 5.9, 10.9]);
  const plot = trend(rates, row => row.promptTps, 60, 5);
  assert.equal(plot.line.match(/M/g)?.length, 1);
  rows[60].breakBefore = true;
  assert.equal(modelsWithRates(rows, 60).get('main:test')?.at(-1)?.breakBefore, true);
});

const response = (at: number[], extra: Partial<ResourceReport> = {}): ResourceReport => ({
  intervalSeconds: .1, stale: false, cursor: 'a', reset: false, windowMinutes: 1, revision: 'origin',
  storage: { state: 'ok', lastWriteAt: 0, dropped: 0 }, samples: at.map(at => ({ at })), ...extra,
});

test('empty deltas preserve the array until expiry, reset discards stale points and rollbacks', () => {
  const initial = response([1, 2, 3]);
  const idle = mergeResources(initial, response([], { cursor: 'b' }));
  assert.equal(idle.samples, initial.samples);
  assert.equal(idle.cursor, 'b');
  assert.deepEqual(mergeResources(idle, response([], { snapshotAt: 63 })).samples, []);
  assert.deepEqual(mergeResources(idle, response([61])).samples, response([2, 3, 61]).samples);
  const rollback = response([0], { reset: true });
  assert.equal(mergeResources(idle, rollback), rollback);
  const revised = response([1], { revision: 'new' });
  assert.equal(mergeResources(idle, revised), revised);
  const dense = response(Array.from({ length: 6000 }, (_, i) => i / 1000));
  const merged = mergeResources(dense, response([6]));
  assert.equal(merged.samples?.length, 6000);
  assert.equal(merged.samples?.[0].at, .001);
});

test('rapid read failures back off, cap their delay and resume at the active cadence', t => {
  t.mock.timers.enable({ apis: ['setInterval'] });
  let calls = 0;
  const polling = resourcePolling(() => calls++);
  polling.start(100);
  assert.equal(calls, 1);
  for (const delay of [1000, 2000, 4000, 8000, 10000, 10000]) {
    const before = calls;
    polling.settled(100, true);
    t.mock.timers.tick(delay - 1);
    assert.equal(calls, before);
    t.mock.timers.tick(1);
    assert.equal(calls, before + 1);
  }
  polling.settled(100, false);
  t.mock.timers.tick(100);
  assert.equal(calls, 8);
  polling.settled(100, true);
  polling.start(100);
  assert.equal(calls, 9, 'manual retry does not wait for the cooldown');
  polling.settled(500, false);
  t.mock.timers.tick(499);
  assert.equal(calls, 9);
  t.mock.timers.tick(1);
  assert.equal(calls, 10);
  polling.stop();
  polling.settled(100, true);
  t.mock.timers.tick(10000);
  assert.equal(calls, 10, 'a late completion cannot restart a hidden page');
});

test('only one read runs per page and cancellation ignores both late data and failures', async () => {
  const signals: AbortSignal[] = [], accepted: ResourceReport[] = [], errors: unknown[] = [];
  const reads = Array.from({ length: 3 }, () => Promise.withResolvers<ResourceReport>());
  const reader = resourceReader(signal => reads[signals.push(signal) - 1].promise,
    row => accepted.push(row), err => errors.push(err));
  const first = reader.read();
  await reader.read();
  assert.equal(signals.length, 1);
  reader.cancel();
  assert.equal(signals[0].aborted, true);
  const second = reader.read();
  reads[0].resolve(response([], { stale: true }));
  await first;
  await reader.read();
  assert.equal(signals.length, 2);
  reader.cancel();
  const latest = reader.read();
  reads[2].resolve(response([]));
  await latest;
  reads[1].reject(new Error('late'));
  await second;
  assert.deepEqual(accepted, [response([])]);
  assert.deepEqual(errors, []);
});

test('a stalled resource read is aborted, reported once and retried without adopting stale data', async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const slow = Promise.withResolvers<ResourceReport>();
  const fresh = response([]);
  const events: unknown[] = [];
  let first: AbortSignal | undefined;
  const reader = resourceReader(async signal => {
    if (first) return fresh;
    first = signal;
    return slow.promise;
  }, row => events.push(row), err => events.push(err));
  const pending = reader.read();
  t.mock.timers.tick(11999);
  assert.equal(first?.aborted, false);
  t.mock.timers.tick(1);
  assert.equal(first?.aborted, true);
  assert.ok(events[0] instanceof Error);
  await reader.read();
  slow.resolve({ ...fresh, stale: true });
  await pending;
  t.mock.timers.tick(12000);
  assert.deepEqual(events.slice(1), [fresh]);
});

test('damaged and externally modified settings keep the active values and disable writes', async t => {
  const vite = await adminServer(t);
  const { render } = await vite.ssrLoadModule('svelte/server');
  const { default: ResourceSettings } = await vite.ssrLoadModule('/src/ResourceSettings.svelte');
  const html = render(ResourceSettings, { props: {
    t: (_zh: string, en: string) => en,
    config: {
      settings: { windowMinutes: 9, intervalMs: 1300 }, defaults: { windowMinutes: 5, intervalMs: 500 },
      ranges: { windowMinutes: { min: 1, max: 10, step: 1 }, intervalMs: { min: 100, max: 5000, step: 100 } },
      revision: 'a', activeRevision: 'a', invalid: true,
    },
  } }).body;
  assert.match(html, /<fieldset[^>]*disabled/);
  assert.match(html, /value="9"/);
  assert.match(html, /value="1\.3"/);
  assert.match(html, /Saving is disabled/);
  assert.match(html, /Recheck settings/);
  assert.match(html, /Repair or move/);
  assert.match(html, /resource-monitor\.json/);
});

test('model cards distinguish live, settled and passive data including zero, loss and expiry', async t => {
  const vite = await adminServer(t);
  const { render } = await vite.ssrLoadModule('svelte/server');
  const { default: ResourceModel } = await vite.ssrLoadModule('/src/ResourceModel.svelte');
  const card = (overrides: Partial<Model>, now = 100, scheduling?: object, hostOld = false) => render(ResourceModel, { props: {
    t: (_zh: string, en: string) => en, name: 'worker', status: 'Loaded', hostOld, scheduling,
    samples: [{at: 100}], seconds: 300, model: {...worker, ...overrides}, now,
  } }).body;
  const live = card({});
  assert.match(live, /Live busy slots.*2 \/ 8/s);
  assert.doesNotMatch(live, /Foreground demand/);
  const pressure = { parallelForeground: 3, parallelBudget: 5, parallelActive: 6, parallelBatch: 6 };
  const draining = card({role: 'embedding'}, 100, pressure);
  assert.match(draining, /Live busy slots.*2 \/ 8.*Foreground demand.*3.*Background limit.*5.*Background in flight.*6.*Last batch inputs.*6/s);
  assert.doesNotMatch(draining, /Foreground waiting/);
  const batch = {candidates: 10, compatible: 7, preparedWidth: 6, width: 6, parallelSubmitted: 4};
  const busy = card({active: 8}, 100, {...pressure, ...batch});
  assert.match(busy, /Live busy slots.*2 \/ 8.*Candidates \/ compatible \/ capacity.*10 \/ 7 \/ 6.*Last batch width.*6/s);
  assert.match(busy, /Background in flight.*6.*Submitted in flight.*4.*Native active.*8.*Native queued.*2/s);
  assert.match(card({}, 100, {candidates: 0}), /Candidates \/ compatible \/ capacity.*0 \/ — \/ —/s);
  assert.doesNotMatch(card({role: 'embedding'}, 100, batch), /Candidates|Submitted in flight|Last batch width/);
  assert.doesNotMatch(card({}, 100, batch, true), /Candidates|Submitted in flight|Last batch width/);
  assert.match(card({}, 100, {...pressure, parallelForegroundWaiting: 0}), /gateway slot assignment.*Foreground waiting.*0/s);
  assert.match(card({role: 'embedding'}, 100, {...pressure, parallelForegroundWaiting: 2}),
    /batched or sent.*Foreground waiting.*2/s);
  assert.doesNotMatch(card({}, 100, pressure), /Last batch inputs/);
  assert.doesNotMatch(card({}, 100, pressure, true), /Foreground demand/);
  assert.doesNotMatch(card({status: 'unavailable'}, 100, pressure), /Live busy slots|Foreground demand/);
  assert.match(card({}, 102, pressure), /Live busy slots.*— \/ 8/s);
  assert.match(live, /Live prefill throughput.*0 tok\/s.*2,985 ms.*Live generation throughput.*43.5 tok\/s.*2,500 ms/s);
  assert.match(live, /7,500.*10,000.*75%/s);
  assert.match(live, /Reported idle cache.*1,250 tokens.*4 \/ 6/s);
  assert.match(live, /Live sampling interval.*500 ms.*Live observation.*Native observation/s);
  assert.doesNotMatch(live, /4,321/);
  const stale = card({}, 102);
  assert.match(stale, /Live reading expired.*Live generation throughput.*—.*Native average.*15 tok\/s/s);
  assert.doesNotMatch(stale, /43.5 tok\/s|7,500|1,250 tokens|4,321/);
  const partial = card({liveStatus: 'partial', liveUsed: 0, liveActive: 0, liveGenerationTps: null,
    idleCached: null, idleReportedSlots: 0});
  assert.match(partial, /Partial live reading.*Live generation throughput.*—.*0%.*Reported idle cache.*—.*0 \/ 8/s);
  assert.match(card({liveUsed: 11000}), /110%.*width: ?100%/s);
  assert.match(card({liveStatus: 'sleep'}), /sleep is enabled/);
  assert.match(card({liveStatus: 'unsafe'}), /avoid logging/);
  assert.match(card({liveStatus: 'unverified'}), /conditions not verified/);
  for (const liveStatus of ['sleep', 'disabled', 'unverified', 'unsafe', undefined] as const) {
    const compact = card({liveStatus, liveAt: null});
    assert.match(compact, /Settled generation throughput.*0 tok\/s.*Passive context estimate.*4,321 tokens.*Passive observation/s);
    assert.doesNotMatch(compact, /Live generation throughput|43.5 tok\/s|7,500/);
  }
  assert.doesNotMatch(card({liveStatus: 'error', at: 80, slotsAt: 80}), /1,234 tokens|4,321|43.5 tok\/s|15 tok\/s/);

  const embedding = {...worker, role: 'embedding', promptTps: 78, livePromptTps: 6} as const;
  const active = card(embedding);
  assert.match(active, /Input throughput.*78 tok\/s.*Active slot input rate.*6 tok\/s.*7,500.*10,000.*75%/s);
  assert.match(active, /Native sequence high-water mark.*1,234 tokens.*Native active.*—.*Native queued.*2.*Slots.*8/s);
  assert.doesNotMatch(active, /generation throughput|generation average|43.5 tok\/s|15 tok\/s/i);
  const short = card({...embedding, liveStatus: 'partial', livePromptTps: null, liveActive: 0, liveUsed: 0});
  assert.match(short, /Input throughput.*78 tok\/s.*Active slot input rate.*—.*0%/s);
  const noSlots = card({...embedding, active: 1}, 102);
  assert.match(noSlots, /Live reading expired.*Input throughput.*78 tok\/s.*Active slot input rate.*—.*Native active.*1/s);
  assert.doesNotMatch(noSlots, /7,500|6 tok\/s/);
  const noMetrics = card({...embedding, at: null});
  assert.match(noMetrics, /Input throughput.*—.*Active slot input rate.*6 tok\/s/s);
  assert.doesNotMatch(noMetrics, /78 tok\/s|1,234 tokens/);
  const waiting = card({...embedding, liveStatus: 'waiting', liveAt: null, promptTps: null});
  assert.match(waiting, /Waiting for live sample.*Input throughput.*—.*Active slot input rate.*—/s);
  assert.doesNotMatch(card({...embedding, status: 'unavailable'}), /generation|78 tok\/s|6 tok\/s|Native observation/i);
});

test('the resource panel compiles for browsers and exposes only measured points to the keyboard', async t => {
  const vite = await adminServer(t);
  // Svelte can type-check a snippet while preserving invalid optional parameters in the client output.
  for (const component of ['Resources', 'ResourceModel']) {
    const panel = await vite.transformRequest('/src/' + component + '.svelte');
    assert.ok(panel);
    const result = spawnSync(process.execPath, ['--input-type=module', '--check'], { input: panel.code, encoding: 'utf8' });
    assert.equal(result.status, 0, result.stderr);
  }
  const { render } = await vite.ssrLoadModule('svelte/server');
  const { default: ResourceTrend } = await vite.ssrLoadModule('/src/ResourceTrend.svelte');
  const chart = (samples: Sample[]) => render(ResourceTrend, { props: {
    samples, label: 'CPU', metric: (s: Sample) => s.cpuPercent, format: (n: number) => measure(n, '%'),
    interval: 5, seconds: 900, ceiling: 100,
  } }).body;
  const html = chart([{ at: 10, cpuPercent: 25 }, { at: 15, cpuPercent: 0 }]);
  assert.match(html, /<svg/);
  assert.match(html, /type="range"/);
  assert.match(html, /aria-label="CPU"/);
  assert.match(html, /aria-valuetext="[^"]+ · 0%"/);
  assert.doesNotMatch(chart([{ at: 20, cpuPercent: null }]), /<input|NaN|undefined/);
});
