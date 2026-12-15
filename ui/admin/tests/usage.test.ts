import assert from 'node:assert/strict';
import test from 'node:test';
import { calendar, compactTokens, duration, modelBreakdown } from '../src/usage.ts';
import type { UsageReport } from '../src/usage.ts';

const tokens = (input: number, cached: number, output: number) => ({
  input,
  cached,
  output,
  total: input + cached + output,
});
const report: UsageReport = {
  year: 2024,
  years: [2024],
  today: '2024-03-02',
  observedSince: '2024-02-28',
  timezone: 'Asia/Singapore',
  lifetimeTokens: 125,
  peakDailyTokens: 10,
  peakUncertain: true,
  openingTokens: 100,
  longestTaskMs: 3600000,
  longestStreak: 2,
  currentStreak: 1,
  incompleteTasks: 1,
  completedTasks: 2,
  days: [
    {
      date: '2024-02-28',
      coverage: 'observed',
      hasObservation: true,
      active: true,
      ...tokens(7, 2, 1),
    },
    {
      date: '2024-02-29',
      coverage: 'uncertain',
      hasObservation: true,
      active: false,
      gap: true,
      ...tokens(5, 0, 4),
    },
    {
      date: '2024-03-01',
      coverage: 'observed',
      hasObservation: true,
      active: false,
      ...tokens(0, 0, 0),
    },
    {
      date: '2024-03-02',
      coverage: 'partial',
      hasObservation: true,
      cachedAvailable: false,
      active: true,
      ...tokens(3, 0, 3),
    },
  ],
  models: [
    { date: '2024-02-28', model: 'alpha', ...tokens(7, 2, 1) },
    { date: '2024-02-29', model: 'alpha', ...tokens(5, 0, 4) },
    { date: '2024-03-02', model: 'beta', cachedAvailable: false, ...tokens(3, 0, 3) },
  ],
};

test('civil-date calendar handles leap years and distinguishes missing, zero and future', () => {
  const cells = calendar(report, 'daily');
  assert.equal(cells.length, 366);
  assert.equal(cells[0].row, 0);
  const byDate = new Map(cells.map((cell) => [cell.start, cell]));
  assert.equal(byDate.get('2024-02-29')?.row, 3);
  assert.equal(byDate.get('2024-02-26')?.value, null);
  assert.equal(byDate.get('2024-02-26')?.coverage, 'unknown');
  assert.equal(byDate.get('2024-03-01')?.value, 0);
  assert.equal(byDate.get('2024-03-03')?.coverage, 'future');
});

test('weekly reporting starts on Monday, exposes all quality flags, and keeps model groups separate', () => {
  const week = calendar(report, 'weekly').find((cell) => cell.start === '2024-02-26')!;
  assert.equal(week.end, report.today);
  assert.equal(week.value, 25);
  assert.equal(week.coverage, 'uncertain');
  assert.ok(week.uncertain && week.gap && week.partial);
  assert.deepEqual(modelBreakdown(report, week), [
    { model: 'alpha', cachedAvailable: true, ...tokens(12, 2, 5) },
    { model: 'beta', cachedAvailable: false, ...tokens(3, 0, 3) },
  ]);
});

test('the old balance carries into observed cumulative dates without filling unknown days', () => {
  const cells = calendar(report, 'cumulative');
  assert.equal(cells[0].value, null);
  assert.equal(cells.find((cell) => cell.start === '2024-02-28')?.value, 110);
  assert.equal(cells.find((cell) => cell.start === '2024-03-01')?.value, 119);
  assert.equal(cells.find((cell) => cell.start === report.today)?.value, 125);
  assert.equal(cells.find((cell) => cell.start === '2024-03-03')?.value, null);
});

test('gap-only records retain their flags without showing zero or carrying the cumulative balance', () => {
  const sparse: UsageReport = {
    ...report,
    days: [
      {
        date: '2024-02-14',
        coverage: 'gap',
        hasObservation: false,
        active: false,
        ...tokens(0, 0, 0),
      },
      {
        date: '2024-02-22',
        coverage: 'uncertain',
        hasObservation: false,
        active: false,
        ...tokens(0, 0, 0),
      },
    ],
    models: [],
  };
  for (const view of ['daily', 'cumulative', 'weekly'] as const) {
    const cells = calendar(sparse, view);
    const gap = cells.find((cell) => cell.start <= '2024-02-14' && cell.end >= '2024-02-14')!;
    const boundary = cells.find((cell) => cell.start <= '2024-02-22' && cell.end >= '2024-02-22')!;
    assert.equal(gap.coverage, 'unknown');
    assert.equal(gap.value, null);
    assert.equal(gap.gap, true);
    assert.equal(boundary.coverage, 'unknown');
    assert.equal(boundary.value, null);
    assert.equal(boundary.uncertain, true);
    assert.deepEqual(modelBreakdown(sparse, gap), []);
    assert.ok(cells.every((cell) => cell.value === null));
  }
});

test('a week with both an actual empty-model scrape and a separate gap keeps its observed zero', () => {
  const sparse: UsageReport = {
    ...report,
    days: [
      {
        date: '2024-02-28',
        coverage: 'gap',
        hasObservation: false,
        active: false,
        ...tokens(0, 0, 0),
      },
      {
        date: '2024-02-29',
        coverage: 'observed',
        hasObservation: true,
        active: false,
        ...tokens(0, 0, 0),
      },
    ],
    models: [],
  };
  const week = calendar(sparse, 'weekly').find((cell) => cell.start === '2024-02-26')!;
  assert.equal(week.value, 0);
  assert.equal(week.coverage, 'gap');
  assert.deepEqual(modelBreakdown(sparse, week), []);
  const cumulative = calendar(sparse, 'cumulative');
  assert.equal(cumulative.find((cell) => cell.start === '2024-02-28')!.value, null);
  assert.equal(cumulative.find((cell) => cell.start === '2024-02-29')!.value, sparse.openingTokens);
});

test('compact token counts use English suffixes and one fractional digit', () => {
  const samples = [0, 999, 1_000, 10_000, 787_898, 1_000_000, 1_000_000_000];
  assert.deepEqual(samples.map(value => compactTokens.format(value)), [
    '0', '999', '1K', '10K', '787.9K', '1M', '1B',
  ]);
});

test('task duration uses English units and distinguishes missing, zero and sub-second tasks', () => {
  assert.equal(duration(null), '—');
  assert.equal(duration(0), '0s');
  assert.equal(duration(999), '<1s');
  assert.equal(duration(26_000), '26s');
  assert.equal(duration(65_000), '1m 5s');
  assert.equal(duration(23 * 60_000), '23m');
  assert.equal(duration(60 * 60_000), '1h');
  assert.equal(duration(65 * 60_000), '1h 5m');
});
