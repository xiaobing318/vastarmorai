<script lang="ts">
  import { tick } from 'svelte';
  import { calendar, compactTokens, duration, intensity, modelBreakdown } from './usage';
  import type { CalendarCell, Language, UsageReport, View } from './usage';
  import './usage.css';

  let {
    data,
    language,
    onyear,
    loading,
  }: {
    data: UsageReport;
    language: Language;
    onyear: (year: number) => void;
    loading: boolean;
  } = $props();

  const labels = {
    zh: {
      heading: '用量统计',
      year: '日历年份',
      lifetime: '累计已观测 Token',
      peak: '单日峰值',
      peakUncertain: '峰值受采样覆盖或日期归属影响',
      longest: '最长任务',
      longestStreak: '最长连续活跃',
      currentStreak: '当前连续活跃',
      calendar: 'Token 活动日历',
      daily: '日',
      weekly: '周',
      cumulative: '累计',
      observed: '已观测',
      gap: '采样缺口',
      uncertain: '跨日归属不确定',
      partial: '指标不完整',
      unknown: '无观测数据',
      future: '未来日期',
      lower: 'Token 来自 llama-server，累计值为已观测下限。任务时长按正式聊天页面中的每条需求计算。',
      tasks: '项已完成任务',
      incomplete: '项未完整记录',
      first: '开始采集',
      weekStart: '周一为每周起点',
      baseline: '年初已观测累计',
      less: '少',
      more: '多',
      model: '模型',
      input: '未缓存输入',
      cached: '缓存输入',
      output: '生成输出',
      total: '合计',
      breakdown: '按模型查看',
      noRows: '该时段没有模型采样明细。',
      tally: '已观测 Token',
      until: '截至所选日期的累计',
      keyboard: '使用方向键选择日期，Home 和 End 跳至两端。',
      weekdays: ['一', '二', '三', '四', '五', '六', '日'],
      loading: '正在更新…',
    },
    en: {
      heading: 'Usage analytics',
      year: 'Calendar year',
      lifetime: 'Lifetime tokens observed',
      peak: 'Peak daily tokens',
      peakUncertain: 'Peak affected by sampling coverage or day attribution',
      longest: 'Longest task',
      longestStreak: 'Longest active streak',
      currentStreak: 'Current active streak',
      calendar: 'Token activity',
      daily: 'Daily',
      weekly: 'Weekly',
      cumulative: 'Cumulative',
      observed: 'Observed',
      gap: 'Sampling gap',
      uncertain: 'Day attribution uncertain',
      partial: 'Partial metrics',
      unknown: 'No observations',
      future: 'Future date',
      lower: 'Token counts come from llama-server and show an observed lower bound. Task duration covers each request in the chat UI.',
      tasks: 'completed',
      incomplete: 'incomplete',
      first: 'Tracking since',
      weekStart: 'Weeks start on Monday',
      baseline: 'Observed balance at year start',
      less: 'Less',
      more: 'More',
      model: 'Model',
      input: 'Uncached input',
      cached: 'Cached input',
      output: 'Generated',
      total: 'Total',
      breakdown: 'Usage by model',
      noRows: 'No model samples for this period.',
      tally: 'Observed tokens',
      until: 'Cumulative through selection',
      keyboard: 'Use the arrow keys to explore. Home and End jump to either end.',
      weekdays: ['M', 'T', 'W', 'T', 'F', 'S', 'S'],
      loading: 'Updating…',
    },
  };
  const views: View[] = ['daily', 'weekly', 'cumulative'];
  const qualityKeys = ['unknown', 'gap', 'partial', 'uncertain'] as const;
  let view = $state<View>('daily');
  let chosenDate = $state('');
  let plot: HTMLDivElement;
  let l = $derived(labels[language]);
  let locale = $derived(language === 'zh' ? 'zh-CN' : 'en-US');
  let format = $derived(new Intl.NumberFormat(locale));
  let cells = $derived(calendar(data, view));
  let months = $derived.by(() => {
    const firstDayOffset = (new Date(Date.UTC(data.year, 0, 1)).getUTCDay() + 6) % 7;
    const formatter = new Intl.DateTimeFormat(locale, { month: 'short', timeZone: 'UTC' });
    return Array.from({ length: 12 }, (_, month) => {
      const start = Date.UTC(data.year, month, 1);
      const index = (start - Date.UTC(data.year, 0, 1)) / 86400000;
      return {
        label: formatter.format(start),
        column: 1 + Math.floor((index + firstDayOffset) / 7),
      };
    });
  });
  let years = $derived([...new Set([...data.years, data.year])].sort((a, b) => b - a));
  let max = $derived(Math.max(0, ...cells.map((cell) => cell.value ?? 0)));
  let selected = $derived.by(() => {
    const elapsed = cells.filter((cell) => cell.coverage !== 'future');
    return (
      elapsed.find((cell) => cell.start <= chosenDate && chosenDate <= cell.end) ??
      elapsed.filter((cell) => cell.value !== null).at(-1) ??
      elapsed.at(-1)
    );
  });
  let breakdown = $derived(selected ? modelBreakdown(data, selected) : []);
  const period = (cell: CalendarCell) =>
    cell.start === cell.end ? cell.start : `${cell.start} – ${cell.end}`;
  const quality = (cell: CalendarCell) => {
    const values = new Set([l[cell.coverage]]);
    if (cell.gap) values.add(l.gap);
    if (cell.uncertain) values.add(l.uncertain);
    if (cell.partial) values.add(l.partial);
    return [...values].join(' · ');
  };
  const describe = (cell: CalendarCell) =>
    [period(cell), cell.value === null ? '' : `${format.format(cell.value)} Token`, quality(cell)]
      .filter(Boolean)
      .join(' · ');

  function changeView(next: View) {
    if (selected) chosenDate = selected.start;
    view = next;
  }

  async function navigate(event: KeyboardEvent, index: number) {
    let next: number;
    const stride = view === 'weekly' ? 1 : 7;
    switch (event.key) {
      case 'ArrowLeft':
        next = index - stride;
        break;
      case 'ArrowRight':
        next = index + stride;
        break;
      case 'ArrowUp':
        next = index - 1;
        break;
      case 'ArrowDown':
        next = index + 1;
        break;
      case 'Home':
        next = 0;
        break;
      case 'End':
        next = cells.filter((cell) => cell.coverage !== 'future').length - 1;
        break;
      default:
        return;
    }
    event.preventDefault();
    const target = cells[next];
    if (!target || target.coverage === 'future') return;
    chosenDate = target.start;
    await tick();
    plot?.querySelector<HTMLButtonElement>(`[data-date="${target.start}"]`)?.focus();
  }
</script>

<section class="usage-page" aria-busy={loading}>
  <header class="usage-heading">
    <div>
      <h1>{l.heading}</h1>
      <p>{l.lower}</p>
    </div>
    <div class="usage-year">
      {#if loading}<span role="status">{l.loading}</span>{/if}
      <label>
        <span class="usage-sr">{l.year}</span>
        <select value={data.year} onchange={(event) => onyear(Number(event.currentTarget.value))}>
          {#each years as year}<option value={year}>{year}</option>{/each}
        </select>
      </label>
    </div>
  </header>

  <div class="usage-metrics">
    <div>
      <span>{l.lifetime}</span><strong
        title={data.observedSince ? format.format(data.lifetimeTokens) : l.unknown}
        >{data.observedSince ? compactTokens.format(data.lifetimeTokens) : '—'}</strong
      >
    </div>
    <div>
      <span>{l.peak}</span><strong
        title={data.observedSince ? format.format(data.peakDailyTokens) : l.unknown}
        >{data.observedSince ? compactTokens.format(data.peakDailyTokens) : '—'}</strong
      >
      {#if data.peakUncertain && data.observedSince}<small>{l.peakUncertain}</small>{/if}
    </div>
    <div>
      <span>{l.longest}</span><strong>{duration(data.longestTaskMs)}</strong>
      <small
        >{format.format(data.completedTasks)}
        {l.tasks} · {format.format(data.incompleteTasks)}
        {l.incomplete}</small
      >
    </div>
    <div>
      <span>{l.longestStreak}</span><strong
        >{data.observedSince ? data.longestStreak : '—'} <em lang="en">days</em></strong
      >
    </div>
    <div>
      <span>{l.currentStreak}</span><strong
        >{data.observedSince ? data.currentStreak : '—'} <em lang="en">days</em></strong
      >
    </div>
  </div>

  <div class="usage-panel">
    <div class="usage-panel-head">
      <h2>{l.calendar}</h2>
      <div class="usage-views" role="group" aria-label={l.calendar}>
        {#each views as option}<button
            type="button"
            aria-pressed={view === option}
            onclick={() => changeView(option)}>{l[option]}</button
          >{/each}
      </div>
    </div>
    <p class="usage-subtitle">
      {data.timezone} · {l.weekStart}{#if data.observedSince}
        · {l.first} {data.observedSince}{/if}
    </p>
    {#if view === 'cumulative'}<p class="usage-subtitle">
        {l.baseline} · {data.observedSince && Number(data.observedSince.slice(0, 4)) < data.year
          ? format.format(data.openingTokens) + ' Token'
          : l.unknown}
      </p>{/if}
    <p class="usage-sr" id="usage-calendar-help">{l.keyboard}</p>
    <div class="usage-scroll" bind:this={plot}>
      <div class="usage-chart" style={`--weeks:${cells.at(-1)!.column + 1}`}>
        <div class="usage-months" aria-hidden="true">
          {#each months as month}<span style={`grid-column:${month.column}`}>{month.label}</span
            >{/each}
        </div>
        {#if view !== 'weekly'}
          <div class="usage-weekdays" aria-hidden="true">
            {#each l.weekdays as day, i}<span>{[0, 2, 4, 6].includes(i) ? day : ''}</span>{/each}
          </div>
        {/if}
        <div
          class="usage-grid"
          class:weekly={view === 'weekly'}
          role="group"
          aria-label={l.calendar}
          aria-describedby="usage-calendar-help"
        >
          {#each cells as cell, i (cell.start)}
            <button
              type="button"
              class="usage-cell"
              data-date={cell.start}
              data-level={cell.value === null ? undefined : intensity(cell.value, max)}
              data-coverage={cell.coverage}
              style={`grid-column:${cell.column + 1};grid-row:${cell.row + 1}`}
              aria-pressed={cell === selected}
              aria-label={describe(cell)}
              title={describe(cell)}
              tabindex={cell === selected ? 0 : -1}
              disabled={cell.coverage === 'future'}
              onfocus={() => (chosenDate = cell.start)}
              onclick={() => (chosenDate = cell.start)}
              onkeydown={(event) => navigate(event, i)}
            ></button>
          {/each}
        </div>
      </div>
    </div>
    <div class="usage-legend">
      <div class="usage-quality">
        {#each qualityKeys as key}
          <span><i class="usage-swatch" data-coverage={key} aria-hidden="true"></i>{l[key]}</span>
        {/each}
      </div>
      <div class="usage-scale" aria-hidden="true">
        <span>{l.less}</span>
        {#each [0, 1, 2, 3, 4] as level}<i class="usage-swatch" data-level={level}></i>{/each}<span
          >{l.more}</span
        >
      </div>
    </div>
  </div>

  <section class="usage-panel usage-breakdown" aria-label={l.breakdown}>
    <div class="usage-panel-head">
      <div>
        <h2>{l.breakdown}</h2>
        {#if selected}<p class="usage-subtitle">{period(selected)} · {quality(selected)}</p>{/if}
      </div>
      {#if selected?.value != null}<div class="usage-selected-total">
          <span>{view === 'cumulative' ? l.until : l.tally}</span><strong
            >{format.format(selected.value)}</strong
          >
        </div>{/if}
    </div>
    {#if breakdown.length}
      <div class="usage-table-scroll">
        <table>
          <thead
            ><tr>
              <th scope="col">{l.model}</th><th scope="col">{l.input}</th><th scope="col"
                >{l.cached}</th
              ><th scope="col">{l.output}</th><th scope="col">{l.total}</th>
            </tr></thead
          ><tbody>
            {#each breakdown as row (row.model)}
              <tr
                ><th scope="row">{row.model}</th><td>{format.format(row.input)}</td><td
                  >{row.cachedAvailable ? format.format(row.cached) : '—'}</td
                ><td>{format.format(row.output)}</td><td
                  >{format.format(row.total)}{row.cachedAvailable ? '' : ' · ' + l.partial}</td
                ></tr
              >
            {/each}
          </tbody>
        </table>
      </div>
    {:else}<p class="usage-empty">{l.noRows}</p>{/if}
  </section>
</section>
