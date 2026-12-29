import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import test from 'node:test';
import {
  bytes, currentModel, measure, mergeResources, modelKey, modelsWithRates, percent, resourcePolling, resourceReader, stale, timeOf, trend,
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
  assert.deepEqual(plot.points.map(p => [p.at, p.value]), [[10, 7], [20, 0], [30, 7]]);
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
  const embedding: Model = { ...main, role: 'embedding', generationTps: 2 };
  const samples: Sample[] = [
    { at: 20, models: [{ ...main, at: 20 }, { ...embedding, at: 20 }] },
    { at: 25, models: [{ ...embedding, at: 25 }, { ...main, at: 25, generation: 'b' }] },
    { at: 30, models: [{ ...main, at: 30, generation: 'b' }, { ...embedding, at: 10 }] },
    { at: 35, models: [{ ...embedding, at: 35 }, { ...main, at: 35, generation: 'b' }] },
  ];
  assert.equal(modelsWithRates(samples, 60).size, 2);
  assert.deepEqual([...modelsWithRates([samples[2]], 60).keys()], [modelKey(main)]);
  const indexed = modelsWithRates(samples, 60);
  const plot = (model: Model) => trend(indexed.get(modelKey(model)!)!, row => row.generationTps, 60, 5);
  assert.deepEqual(plot(main).points.map(p => [p.at, p.value]), [[20, 1], [30, 1], [35, 1]]);
  assert.deepEqual(plot(embedding).points.map(p => [p.at, p.value]), [[20, 2], [25, 2], [35, 2]]);
  assert.equal(plot(main).line.match(/M/g)?.length, 2);
  assert.equal(plot(embedding).line.match(/M/g)?.length, 2);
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

test('the resource panel compiles for browsers and exposes only measured points to the keyboard', async t => {
  const vite = await adminServer(t);
  // Svelte can type-check a snippet while preserving invalid optional parameters in the client output.
  const panel = await vite.transformRequest('/src/Resources.svelte');
  assert.ok(panel);
  const result = spawnSync(process.execPath, ['--input-type=module', '--check'], { input: panel.code, encoding: 'utf8' });
  assert.equal(result.status, 0, result.stderr);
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
