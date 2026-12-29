import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import test from 'node:test';
import {
  bytes, currentModel, measure, modelKey, modelTrend, modelsWithRates, percent, resourceReader, stale, timeOf, trend,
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
  assert.equal(stale(null, 1), true);
  const sample = { at: 22 };
  assert.equal(currentModel(sample, { status: 'loaded', at: 7 }), true);
  assert.equal(currentModel(sample, { status: 'loaded', at: 6 }), false);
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
  assert.deepEqual([...modelsWithRates(samples, 900)], [modelKey(main)]);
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
  const plot = trend(samples, modelTrend(primary, 'promptTps'), 900, 5);
  assert.deepEqual(plot.points.map(p => [p.at, p.value]), [[10, 7], [20, 0], [30, 7]]);
  assert.equal(plot.line.match(/M/g)?.length, 3);
});

test('status-only embeddings cannot borrow rates from a same-name main model', () => {
  const main: Model = { role: 'main', name: 'same', status: 'loaded', at: 1, promptTps: 12 };
  const embedding: Model = { role: 'embedding', name: 'same', status: 'loaded', at: 1, slots: 4 };
  const sample = { at: 1, models: [main, embedding] };
  const rates = modelsWithRates([sample], 60);
  assert.deepEqual([...rates], [modelKey(main)]);
  assert.notEqual(modelKey(main), modelKey(embedding));
  assert.equal(modelTrend(main, 'promptTps')(sample), 12);
  assert.equal(modelTrend(embedding, 'promptTps')(sample) ?? null, null);
  const untagged = { ...main, role: null };
  assert.equal(modelsWithRates([{ at: 1, models: [untagged] }], 60).size, 0);
  assert.equal(modelTrend(untagged, 'promptTps')(sample), null);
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
  assert.deepEqual([...modelsWithRates([samples[2]], 60)], [modelKey(main)]);
  const plot = (model: Model) => trend(samples, modelTrend(model, 'generationTps'), 60, 5);
  assert.deepEqual(plot(main).points.map(p => [p.at, p.value]), [[20, 1], [30, 1], [35, 1]]);
  assert.deepEqual(plot(embedding).points.map(p => [p.at, p.value]), [[20, 2], [25, 2], [35, 2]]);
  assert.equal(plot(main).line.match(/M/g)?.length, 2);
  assert.equal(plot(embedding).line.match(/M/g)?.length, 2);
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
  reads[0].resolve({ intervalSeconds: 5, stale: true });
  await first;
  await reader.read();
  assert.equal(signals.length, 2);
  reader.cancel();
  const latest = reader.read();
  reads[2].resolve({ intervalSeconds: 5, stale: false });
  await latest;
  reads[1].reject(new Error('late'));
  await second;
  assert.deepEqual(accepted, [{ intervalSeconds: 5, stale: false }]);
  assert.deepEqual(errors, []);
});

test('a stalled resource read is aborted, reported once and retried without adopting stale data', async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const slow = Promise.withResolvers<ResourceReport>();
  const fresh = { intervalSeconds: 5, stale: false };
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
