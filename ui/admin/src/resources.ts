export type Reading = number | null | undefined;

export interface Model {
  role?: 'main' | 'embedding' | null;
  name?: string | null;
  status?: string | null;
  generation?: string | number | null;
  at?: Reading;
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
}

interface Volume {
  roles?: string[] | null;
  total?: Reading;
  free?: Reading;
}

export interface Sample {
  at: number;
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
  at?: Reading;
  route?: string | null;
  status?: Reading;
  outcome?: string | null;
  durationMs?: Reading;
  requestBytes?: Reading;
  responseBytes?: Reading;
}

export interface ResourceReport {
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
  hour: '2-digit', minute: '2-digit', second: '2-digit', hourCycle: 'h23',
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

export function timeOf(at: Reading) {
  if (!known(at) || !Number.isFinite(new Date(at * 1000).getTime())) return '—';
  return clock.format(at * 1000);
}

export function stale(at: Reading, now: number) {
  return !known(at) || now - at > 15;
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

export function modelsWithRates(samples: Sample[], seconds: number) {
  const keys = new Set<string>();
  const start = (samples.at(-1)?.at ?? 0) - seconds;
  for (const sample of samples) {
    if (sample.at < start) continue;
    for (const model of sample.models ?? []) {
      const key = modelKey(model);
      if (key && currentModel(sample, model) &&
          (known(model.promptTps) || known(model.generationTps))) keys.add(key);
    }
  }
  return keys;
}

// Model and host samples arrive independently. A repeated model observation
// must not extend a throughput measurement into another interval.
export function modelTrend(target: Model, field: 'promptTps' | 'generationTps') {
  const key = modelKey(target);
  const matches = (model: Model) => modelKey(model) === key;
  return (sample: Sample, previous?: Sample) => {
    const model = key && sample.models?.find(matches);
    if (!model || !currentModel(sample, model)) return null;
    const before = previous?.models?.find(matches);
    if (before && (model.generation == null || model.generation !== before.generation ||
      (known(before.at) && known(model.at) && model.at <= before.at))) return null;
    return model[field];
  };
}

export type Metric = (sample: Sample, previous?: Sample) => Reading;

export function trendStart(samples: Sample[], seconds: number) {
  if (!samples.length) return undefined;
  return Math.max(samples[0].at, samples[samples.length - 1].at - seconds);
}

export function trend(samples: Sample[], metric: Metric, seconds: number, interval: number, ceiling?: number) {
  const start = trendStart(samples, seconds) ?? 0;
  const span = (samples.at(-1)?.at ?? 0) - start;
  const series = samples.map((sample, i) => ({
    at: sample.at, value: metric(sample, samples[i - 1]),
  })).filter(row => row.at >= start);
  const peak = ceiling ?? Math.max(0, ...series.map(p => known(p.value) ? p.value : 0));
  const points = [];
  let line = '', fill = '', last: number | null = null;
  // Time, not sample index, determines the horizontal position. Close each
  // filled segment separately so gaps never look like observed zeroes.
  for (const { at, value } of series) {
    if (!known(value) || value < 0) {
      last = null;
      continue;
    }
    const x = span ? Math.round((at - start) * 3200 / span) / 10 : 160;
    const y = 47 - (peak ? Math.round(Math.min(value / peak, 1) * 440) / 10 : 0);
    const begins = last === null || at <= last || at - last > interval * 1.5;
    const pair = x + ',' + y;
    if (begins) {
      if (points.length) fill += 'V47Z';
      fill += 'M' + x + ',47';
    }
    line += (begins ? 'M' + pair + 'l0,0' : 'L' + pair);
    fill += 'L' + pair;
    points.push({ at, value, x, y });
    last = at;
  }
  return { line, fill: fill && fill + 'V47Z', points };
}

export function resourceReader(
  load: (signal: AbortSignal) => Promise<ResourceReport>,
  accept: (report: ResourceReport) => void,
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
