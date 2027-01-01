import type { JointProgress, ParallelProgress } from './materials';

export type Reading = number | null | undefined;

export type LiveStatus = 'waiting' | 'live' | 'partial' | 'stale' | 'error' | 'sleep' | 'disabled' | 'unsafe' | 'unverified';

export interface Model {
  role?: 'main' | 'embedding' | null;
  name?: string | null;
  status?: string | null;
  generation?: string | number | null;
  at?: Reading;
  statusAt?: Reading;
  slotsAt?: Reading;
  liveStatus?: LiveStatus | null;
  liveAt?: Reading;
  liveIntervalMs?: Reading;
  livePromptWindowMs?: Reading;
  liveGenerationWindowMs?: Reading;
  livePromptTps?: Reading;
  liveGenerationTps?: Reading;
  liveActive?: Reading;
  liveUsed?: Reading;
  idleCached?: Reading;
  idleReportedSlots?: Reading;
  active?: Reading;
  queued?: Reading;
  slots?: Reading;
  context?: Reading;
  used?: Reading;
  highWater?: Reading;
  promptTps?: Reading;
  generationTps?: Reading;
  nativePromptTps?: Reading;
  nativeGenerationTps?: Reading;
}

interface Gpu {
  pci?: string | null;
  usage?: Reading;
  vramUsed?: Reading;
  vramTotal?: Reading;
  temperature?: Reading;
  hotspot?: Reading;
  memoryTemperature?: Reading;
  powerWatts?: Reading;
  linkSpeed?: string | null;
  linkWidth?: Reading;
  linkAt?: Reading;
}

interface Volume {
  roles?: string[] | null;
  total?: Reading;
  free?: Reading;
}

export interface Observation {
  at: number;
  breakBefore?: boolean;
  intervalMs?: number;
}

export interface Sample extends Observation {
  volumesAt?: Reading;
  volumesStale?: boolean;
  cpuPercent?: Reading;
  logicalCpus?: Reading;
  ramTotal?: Reading;
  ramUsed?: Reading;
  ramAvailable?: Reading;
  readBps?: Reading;
  writeBps?: Reading;
  volumes?: Volume[] | null;
  gpus?: Gpu[] | null;
  models?: Model[] | null;
}

interface RecentRequest {
  previousRun?: boolean;
  at?: Reading;
  route?: string | null;
  status?: Reading;
  outcome?: string | null;
  durationMs?: Reading;
  requestBytes?: Reading;
  responseBytes?: Reading;
}

export interface MonitorValues {
  windowMinutes: number;
  intervalMs: number;
}

export interface MonitorSettings {
  settings: MonitorValues;
  defaults: MonitorValues;
  ranges: Record<keyof MonitorValues, { min: number; max: number; step: number }>;
  revision: string;
  activeRevision: string;
  invalid: boolean;
}

export interface ResourceReport {
  scheduling?: Record<string, ParallelProgress>;
  jointProgress?: JointProgress;
  cursor: string;
  snapshotAt?: number;
  reset: boolean;
  revision: string;
  windowMinutes: number;
  storage: { state: 'ok' | 'pending' | 'degraded'; lastWriteAt: Reading; dropped: number };
  intervalSeconds: number;
  stale: boolean;
  samples?: Sample[] | null;
  requests?: RecentRequest[] | null;
  requestsAt?: Reading;
  requestsStale?: boolean;
  services?: { id: string; status?: string | null; restarts?: Reading }[] | null;
  servicesAt?: Reading;
  servicesStale?: boolean;
}

const decimal = new Intl.NumberFormat('en-US', { maximumFractionDigits: 1 });
const clock = new Intl.DateTimeFormat('en-GB', {
  hour: '2-digit', minute: '2-digit', second: '2-digit', fractionalSecondDigits: 3, hourCycle: 'h23',
});

export function known(value: Reading): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

export function measure(value: Reading, unit = '') {
  if (!known(value)) return '—';
  const text = value > 0 && value < 0.1 ? '<0.1' : decimal.format(value);
  return text + unit;
}

const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB', 'PiB', 'EiB'];
export function bytes(value: Reading, rate = false) {
  if (!known(value) || value < 0) return '—';
  let index = 0;
  while (value >= 1024 && index < units.length - 1) {
    value /= 1024;
    index++;
  }
  return measure(value, ' ' + units[index] + (rate ? '/s' : ''));
}

export function timeOf(at: Reading, reference = Date.now() / 1000) {
  if (!known(at)) return '—';
  const date = new Date(at * 1000);
  if (!Number.isFinite(date.getTime())) return '—';
  const crossDay = date.toDateString() !== new Date(reference * 1000).toDateString();
  const day = crossDay ? date.getMonth() + 1 + '/' + date.getDate() + ' ' : '';
  return day + clock.format(date);
}

export function stale(at: Reading, now: number) {
  return !known(at) || at > now || now - at > 15;
}

export function percent(used: Reading, total: Reading): Reading {
  if (!known(used) || !known(total) || used < 0 || total <= 0) return null;
  return used / total * 100;
}

export function currentModel(sample: Sample, model: Model) {
  return model.status === 'loaded' && !stale(model.at, sample.at);
}

// Worker generations change on reload. The chart belongs to the role and model ID.
export function modelKey({ role, name }: Model) {
  if (name && (role === 'main' || role === 'embedding')) return role + ':' + name;
}

export function liveUntil(model: Model, now: number) {
  const { liveAt, liveStatus, liveIntervalMs } = model;
  if ((model.role !== 'main' && model.role !== 'embedding') || model.status !== 'loaded'
    || (liveStatus !== 'live' && liveStatus !== 'partial')
    || !known(liveAt) || liveAt < 0 || liveAt > now || !known(liveIntervalMs)
    || !Number.isSafeInteger(liveIntervalMs) || liveIntervalMs < 100) return;
  const until = liveAt + Math.min(15, Math.max(1.5, 3 * liveIntervalMs / 1000));
  if (now <= until) return until;
}

export interface Rate extends Observation {
  promptTps?: Reading;
  generationTps?: Reading;
}

// Index each source by its own observation clock. Repeated host snapshots do
// not extend a rate or reconnect a line across a missing or failed reading.
export function modelsWithRates(samples: Sample[], seconds: number, source: 'native' | 'live' = 'native') {
  const series = new Map<string, Rate[]>();
  const previous = new Map<string, {
    index: number; at: number; generation: Model['generation']; intervalMs: number; gap: boolean;
  }>();
  const start = (samples.at(-1)?.at ?? 0) - seconds;
  const live = source === 'live';
  for (const [index, sample] of samples.entries()) {
    for (const model of sample.models ?? []) {
      const at = live ? model.liveAt : model.at;
      if (!known(at) || at < start || !(live ? liveUntil(model, sample.at) : currentModel(sample, model))) continue;
      const key = modelKey(model);
      if (!key) continue;
      const promptTps = live ? model.livePromptTps : model.promptTps;
      const generationTps = model.role === 'embedding' ? undefined : live ? model.liveGenerationTps : model.generationTps;
      if (!known(promptTps) && !known(generationTps)) continue;
      const intervalMs = live ? model.liveIntervalMs! : 5000;
      const before = previous.get(key);
      // A change in eligible workers can reset the live counter window
      // while the host cadence, generation and last timestamp stay the same.
      const gap = sample.breakBefore || before?.gap || before?.index !== index - 1 || before.intervalMs !== intervalMs;
      if (before && before.generation === model.generation && at === before.at) {
        before.index = index;
        before.intervalMs = intervalMs;
        before.gap = gap;
        continue;
      }
      previous.set(key, { index, generation: model.generation, at, intervalMs, gap: false });
      const points = series.get(key) ?? [];
      points.push({
        at, promptTps, generationTps, intervalMs,
        breakBefore: gap || model.generation == null || before?.generation !== model.generation || at < before.at,
      });
      series.set(key, points);
    }
  }
  return series;
}

export type Metric<T = Sample> = (sample: T) => Reading;

export function trendStart(samples: Observation[], seconds: number) {
  if (!samples.length) return undefined;
  return Math.max(samples[0].at, samples[samples.length - 1].at - seconds);
}

interface Vertex extends Observation {
  value: number;
}

export function trend<T extends Observation>(
  samples: T[], metric: Metric<T>, seconds: number, interval: number, ceiling?: number, width = 320,
  timeline: Observation[] = samples,
) {
  const end = timeline.at(-1)?.at ?? 0;
  // A worker can be observed just before the first host sampling tick.
  const start = Math.max(end - seconds, Math.min(timeline[0]?.at ?? end, samples[0]?.at ?? end));
  const span = end - start;
  const series: Vertex[] = [];
  let low: Vertex, high: Vertex, last: Vertex | undefined;
  let bucket = -1, peak = 0;

  // Within a continuous segment, keep the extrema of each pixel in time
  // order. Always retain both ends of the segment, even in a single pixel.
  function flush(end: boolean) {
    if (!last) return;
    const first = low.at < high.at ? low : high;
    const second = first === low ? high : low;
    if (series.at(-1) !== first) series.push(first);
    if (first !== second) series.push(second);
    if (end && series.at(-1) !== last) series.push(last);
  }

  for (const sample of samples) {
    const { at } = sample;
    if (at < start) continue;
    const value = metric(sample);
    if (!known(value) || value < 0) {
      flush(true);
      last = undefined;
      continue;
    }
    const step = sample.intervalMs ? sample.intervalMs / 1000 : interval;
    const begins = !last || !!sample.breakBefore || at <= last.at || at - last.at > step * 1.5;
    const pixel = span ? Math.floor((at - start) * Math.max(width - 1, 0) / span) : 0;
    const vertex = { at, value, breakBefore: begins };
    if (begins || bucket !== pixel) {
      flush(begins);
      low = high = vertex;
      bucket = pixel;
      if (begins) series.push(vertex);
    } else {
      if (value < low!.value) low = vertex;
      if (value > high!.value) high = vertex;
    }
    peak = Math.max(peak, value);
    last = vertex;
  }
  flush(true);
  peak = ceiling ?? peak;
  const points = [];
  let line = '', fill = '';
  for (const { at, value, breakBefore } of series) {
    const x = span ? Math.round((at - start) * 3200 / span) / 10 : 160;
    const y = 47 - (peak ? Math.round(Math.min(value / peak, 1) * 440) / 10 : 0);
    const pair = x + ',' + y;
    if (breakBefore) {
      if (points.length) fill += 'V47Z';
      fill += 'M' + x + ',47';
    }
    line += (breakBefore ? 'M' + pair + 'l0,0' : 'L' + pair);
    fill += 'L' + pair;
    points.push({ at, value, x, y });
  }
  return { line, fill: fill && fill + 'V47Z', points };
}

export function mergeResources(previous: ResourceReport | undefined, next: ResourceReport): ResourceReport {
  const history = previous?.samples;
  if (!history?.length || next.reset || previous?.revision !== next.revision) return next;
  const delta = next.samples ?? [];
  const latest = next.snapshotAt ?? delta.at(-1)?.at ?? history[history.length - 1].at;
  const cutoff = latest - next.windowMinutes * 60;
  let first = Math.max(0, history.length + delta.length - 6000);
  while (first < history.length && history[first].at <= cutoff) first++;
  const kept = first ? history.slice(first) : history;
  return { ...next, samples: delta.length ? kept.concat(delta) : kept };
}

// Failures on either endpoint share the same cooldown. Restart the timer
// after each failure so a slow unsuccessful read gets the full delay too.
export function resourcePolling(refresh: () => void) {
  let timer: ReturnType<typeof setInterval> | undefined;
  let period = 500;

  function stop() {
    clearInterval(timer);
    timer = undefined;
  }

  function schedule(ms: number) {
    stop();
    period = ms;
    timer = setInterval(refresh, ms);
  }

  function start(ms: number) {
    schedule(ms);
    refresh();
  }

  function settled(ms: number, failed: boolean) {
    if (timer === undefined) return;
    if (failed) schedule(Math.min(10_000, Math.max(1000, period * 2, ms)));
    else if (period !== ms) schedule(ms);
  }

  return { start, stop, settled };
}

export function resourceReader<T>(
  load: (signal: AbortSignal) => Promise<T>,
  accept: (report: T) => void,
  fail: (error: unknown) => void,
) {
  let current: AbortController | null = null;
  let timer: ReturnType<typeof setTimeout>;

  function cancel() {
    clearTimeout(timer);
    current?.abort();
    current = null;
  }

  async function read() {
    if (current) return;
    const request = new AbortController();
    current = request;
    timer = setTimeout(() => {
      cancel();
      fail(new Error('Resource snapshot timeout'));
    }, 12_000);
    try {
      const result = await load(request.signal);
      if (current === request) accept(result);
    } catch (error) {
      if (current === request) fail(error);
    } finally {
      if (current === request) {
        clearTimeout(timer);
        current = null;
      }
    }
  }
  return { read, cancel };
}
