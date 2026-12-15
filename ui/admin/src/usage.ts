export type Language = 'zh' | 'en';
export type View = 'daily' | 'weekly' | 'cumulative';
export type Coverage = 'observed' | 'partial' | 'gap' | 'uncertain';
type CellCoverage = Coverage | 'unknown' | 'future';

export interface Tokens {
  input: number;
  cached: number;
  output: number;
  total: number;
}

export interface UsageReport {
  year: number;
  years: number[];
  timezone: string;
  today: string;
  observedSince: string | null;
  lifetimeTokens: number;
  peakDailyTokens: number;
  peakUncertain: boolean;
  longestStreak: number;
  currentStreak: number;
  days: (Tokens & {
    date: string;
    coverage: Coverage;
    hasObservation: boolean;
    active: boolean;
    gap?: boolean;
    uncertain?: boolean;
    cachedAvailable?: boolean;
  })[];
  models: (Tokens & { date: string; model: string; cachedAvailable?: boolean })[];
  openingTokens: number;
  longestTaskMs: number | null;
  completedTasks: number;
  incompleteTasks: number;
}

export interface CalendarCell {
  start: string;
  end: string;
  column: number;
  row: number;
  value: number | null;
  coverage: CellCoverage;
  gap: boolean;
  uncertain: boolean;
  partial: boolean;
}

const dayMs = 86400000;
const isoDate = (stamp: number) => new Date(stamp).toISOString().slice(0, 10);

// The API buckets by civil date in the deployment timezone. UTC arithmetic
// advances those date labels without depending on the browser timezone or DST.
export function calendar(report: UsageReport, view: View): CalendarCell[] {
  const days = new Map(report.days.map((day) => [day.date, day]));
  const first = Date.UTC(report.year, 0, 1);
  const end = Date.UTC(report.year + 1, 0, 1);
  const offset = (new Date(first).getUTCDay() + 6) % 7;
  const cells: CalendarCell[] = [];
  let cumulative = report.openingTokens;
  for (let stamp = first, slot = offset; stamp < end; stamp += dayMs, slot++) {
    const date = isoDate(stamp);
    const day = days.get(date);
    const future = date > report.today;
    const observed = day?.hasObservation && !future;
    if (observed) cumulative += day.total;
    cells.push({
      start: date,
      end: date,
      column: Math.floor(slot / 7),
      row: slot % 7,
      coverage: future ? 'future' : observed ? day.coverage : 'unknown',
      value: observed ? (view === 'cumulative' ? cumulative : day.total) : null,
      gap: Boolean(day?.gap || day?.coverage === 'gap'),
      uncertain: Boolean(day?.uncertain || day?.coverage === 'uncertain'),
      partial: day?.coverage === 'partial' || day?.cachedAvailable === false,
    });
  }
  if (view !== 'weekly') return cells;
  const buckets = new Map<number, CalendarCell[]>();
  for (const cell of cells) {
    const week = buckets.get(cell.column) ?? [];
    week.push(cell);
    buckets.set(cell.column, week);
  }
  return [...buckets.values()].map((week) => {
    const elapsed = week.filter((day) => day.coverage !== 'future');
    const known = elapsed.filter((day) => day.value !== null);
    let coverage: CellCoverage = 'observed';
    if (elapsed.length === 0) coverage = 'future';
    else if (known.length === 0) coverage = 'unknown';
    else if (elapsed.some((day) => day.uncertain)) coverage = 'uncertain';
    else if (known.length !== elapsed.length || known.some((day) => day.coverage === 'gap'))
      coverage = 'gap';
    else if (known.some((day) => day.coverage === 'partial')) coverage = 'partial';
    return {
      start: week[0].start,
      end: (elapsed.at(-1) ?? week[week.length - 1]).end,
      row: 0,
      column: week[0].column,
      coverage,
      value: known.length ? known.reduce((sum, day) => sum + (day.value ?? 0), 0) : null,
      gap: coverage === 'gap' || elapsed.some((day) => day.gap),
      uncertain: coverage === 'uncertain' || elapsed.some((day) => day.uncertain),
      partial: coverage === 'partial' || elapsed.some((day) => day.partial),
    };
  });
}

export function modelBreakdown(report: UsageReport, cell: CalendarCell) {
  const groups = new Map<string, Tokens & { cachedAvailable: boolean }>();
  if (cell.value === null) return [];
  const observedDates = new Set(
    report.days.filter((day) => day.hasObservation).map((day) => day.date),
  );
  for (const row of report.models) {
    if (row.date < cell.start || row.date > cell.end || !observedDates.has(row.date)) continue;
    const tokens = groups.get(row.model) ?? {
      input: 0,
      cached: 0,
      output: 0,
      total: 0,
      cachedAvailable: true,
    };
    tokens.input += row.input;
    tokens.cached += row.cached;
    tokens.output += row.output;
    tokens.total += row.total;
    if (row.cachedAvailable === false) tokens.cachedAvailable = false;
    groups.set(row.model, tokens);
  }
  return [...groups]
    .map(([model, totals]) => ({ model, ...totals }))
    .sort((a, b) => b.total - a.total || a.model.localeCompare(b.model));
}

export function intensity(value: number | null, maximum: number) {
  if (!value || maximum <= 0) return 0;
  return Math.max(1, Math.min(4, Math.ceil(4 * Math.sqrt(value / maximum))));
}

export const compactTokens = new Intl.NumberFormat('en-US', {
  notation: 'compact',
  maximumFractionDigits: 1,
});

export function duration(ms: number | null) {
  if (ms === null) return '—';
  const seconds = Math.floor(ms / 1000);
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  if (hours) return `${hours}h${minutes ? ` ${minutes}m` : ''}`;
  if (minutes) return `${minutes}m${seconds % 60 ? ` ${seconds % 60}s` : ''}`;
  return ms > 0 && !seconds ? '<1s' : `${seconds}s`;
}
