<script lang="ts">
  import { showMore } from './material-pages';
  import { untrack } from 'svelte';
  import { readableError, type api, type Localize } from './api';
  import { bytes, editionHint, label, linkedIncomplete, linkedSummary, readMaterial, readReport, root, taskStatus, timestamp,
    type Edition, type Overview, type Task } from './materials';
  import MaterialCoverage from './MaterialCoverage.svelte';
  import MaterialCollection from './MaterialCollection.svelte';

  let { t, request, data, revision, items, initial }: {
    t: Localize; request: typeof api; data: Overview; items: Edition[];
    revision: number; initial: string;
  } = $props();
  let tasks = $state.raw<Task[] | null>(null), listError = $state<unknown>(null);
  let selected = $state(untrack(() => initial)), report = $state.raw<Task['report']>();
  let failure = $state<unknown>(null), type = $state(''), limit = $state(25), reload = $state(0);
  const key = $derived([revision, data.taskId, data.revision, data.lastCheckedAt, data.lastSupplementAt, reload].join('/'));
  const changes = $derived(report?.changes ?? []);
  const matching = $derived(type ? changes.filter(change => change.kind === type) : changes);
  const published = $derived(items.find(item => item.version === (report?.published ?? report?.version)
    && item.versionName === report?.versionName));
  const pruned = $derived(report?.prunedVersions?.map((version, i) => ({
    version, versionName: report?.prunedVersionNames?.[i] ?? '',
  })) ?? []);

  $effect(() => {
    void key;
    const controller = new AbortController(), { signal } = controller;
    listError = null;
    readMaterial<{ items: Task[] }>(request, root + '/history', signal)
      .then(result => { if (!signal.aborted) tasks = result.items; })
      .catch(e => { if (!signal.aborted) listError = e; });
    return () => controller.abort();
  });

  $effect(() => {
    if (!selected) return;
    void reload;
    const controller = new AbortController(), { signal } = controller;
    report = undefined;
    failure = null;
    type = '';
    limit = 25;
    readReport(request, selected, signal)
      .then(result => { if (!signal.aborted) report = result.report ?? {}; })
      .catch(e => { if (!signal.aborted) failure = e; });
    return () => controller.abort();
  });
</script>

<section class="panel" aria-label={t('更新历史', 'History')}>
  <header class="panel-title">
    <div>
      <h2>{t('更新历史', 'History')}</h2>
      <p class="quiet">{t('保留最近 30 次任务，时间均为北京时间。', 'The last 30 tasks are stored. Times are in Beijing time.')}</p>
    </div>
    <div class="actions">
      <button onclick={() => reload++}>{t('刷新', 'Refresh')}</button>
    </div>
  </header>
  {#if listError}
    <p class="feedback error" role="alert">{readableError(listError, t)}</p>
  {:else if tasks}
    {#if selected && !tasks.some(task => task.id === selected)}
      <p class="feedback warning" role="status">
        {t('所选任务未列在最近记录中，请按任务号核对。', 'This task is outside the recent history. Check the task ID.')} · {selected}
        {#if failure}{readableError(failure, t)}{/if}
      </p>
    {/if}
    {#each tasks as task (task.id)}
      {@const partial = task.report?.complete === false || linkedIncomplete(task.report?.external)}
      <article>
        <button disabled={task.status === 'running'} class="task" aria-expanded={selected === task.id}
          onclick={() => selected = selected === task.id ? '' : task.id}>
          <span class="chevron" class:open={selected === task.id}></span>
          <strong>{label(task.kind, t)}</strong>
          <span class="quiet">{timestamp(task.startedAt)}</span>
          <span class="summary">
            {#if task.report?.versionName}{task.report.versionName}{/if}
            {#if task.report?.complete === false && task.kind !== 'supplement'}<small>{t('主站未完成', 'Website incomplete')}</small>{/if}
            {#if task.report?.external}
              <small class:attention={linkedIncomplete(task.report.external)}>{linkedSummary(task.report.external, t)}</small>
            {/if}
            {#if task.report?.pendingReviewCount != null}
              <small>{t('目录待核验', 'Listings to verify')} {task.report.pendingReviewCount}</small>
            {/if}
          </span>
          <span class="status" class:running={task.status === 'success' && !partial}
            class:failed={task.status === 'failed' || task.status === 'interrupted'}>
            <span></span>{taskStatus(task, t)}
          </span>
        </button>
        {#if selected === task.id}
          <div class="report">
            {#if failure}
              <p class="feedback error" role="alert">{readableError(failure, t)}</p>
            {:else if report}
              {@const unknown = t('创建时间未知', 'Creation time unknown')}
              {@const hint = published && editionHint(published, items, t)}
              <div class="actions">
                <span>{t('结束时间', 'Finished')} {timestamp(task.finishedAt)}</span>
                {#if task.kind === 'rollback' && report.version}
                  <strong> · {t('已切换至', 'Switched to')} {report.versionName || unknown}</strong>
                {:else if report.published}
                  <strong> · {report.complete === false ? t('已部分发布', 'Partially published') : t('已发布', 'Published')} {report.versionName || unknown}</strong>
                {/if}
                {#if hint}<span class="status">{hint}</span>{/if}
              </div>
              <p class="quiet">{t('任务 ID', 'Task ID')} <span class="mono">{task.id}</span></p>
              {#if pruned.length}
                <p class="quiet">{t('已轮换版本', 'Pruned versions')}
                  {#each pruned as item, i}
                    {@const marker = editionHint(item, pruned, t)}
                    {i ? t('、', ', ') : ''}{item.versionName || unknown}{#if marker} <span class="status">{marker}</span>{/if}
                  {/each}
                </p>
              {/if}
              {#if report.error}<p class="feedback error">{report.error}</p>{/if}
              {#if report.counts}
                <p class="quiet">
                  {#if report.counts.pages != null}{report.counts.pages} {t('个网页', 'pages')} · {/if}
                  {report.counts.records ?? '—'} {t('条记录', 'records')}
                  {#if report.counts.assets != null} · {report.counts.assets} {t('份原件', 'files')}{/if}
                  {#if report.counts.bytes != null} · {bytes(report.counts.bytes)}{/if}
                </p>
              {/if}
              {#if report.complete === false && task.kind !== 'supplement'}
                <p class="feedback warning">{t('检查未完成，本次结果不能用于确认下架。', 'Incomplete check. This run cannot confirm removals.')}</p>
              {/if}
              {#if report.errors?.length}
                <details class="feedback error">
                  <summary>{t('异常详情', 'Errors')} · {report.errors.length}</summary>
                  <ul>{#each report.errors as message}<li>{message}</li>{/each}</ul>
                </details>
              {/if}
              {#if report.collection}
                <MaterialCollection {t} stats={report.collection} />
              {/if}
              {#if report.coverage || report.discovery || report.external || report.pendingReviewCount != null}
                <MaterialCoverage {t} crawl={report.coverage} discovery={report.discovery} pending={report.pendingReviewCount}
                  external={report.external} />
              {/if}
              {#if changes.length}
                <div class="actions filters" role="group" aria-label={t('变化类型', 'Change type')}>
                  {#each ['', ...new Set(changes.map(change => change.kind))] as kind}
                    <button aria-pressed={type === kind} onclick={() => { type = kind; limit = 25; }}>
                      {kind ? label(kind, t) : t('全部变化', 'All changes')}
                      · {kind ? changes.filter(change => change.kind === kind).length : changes.length}
                    </button>
                  {/each}
                </div>
                {#key type}
                  {#each matching.slice(0, limit) as change}
                    <details class="change">
                      <summary data-page-start><strong>{label(change.kind, t)}</strong> {change.path || change.source}</summary>
                      {#if change.source}<p class="quiet">{t('来源', 'Source')} {change.source}</p>{/if}
                      <pre>{#each (change.detail ?? '').split('\n') as line}<span class:removed={line.startsWith('-')} class:added={line.startsWith('+')}>{line + '\n'}</span>{/each}</pre>
                    </details>
                  {/each}
                {/key}
                {#if matching.length > limit}
                  <button class="text-action" onclick={event => showMore(event.currentTarget, () => limit += 25)}>{t('查看更多', 'Show more')}</button>
                {/if}
              {:else if ['update', 'scheduled', 'check'].includes(task.kind) && task.status === 'success'
                && report.complete === true && !report.published && !report.error}
                <p class="quiet">{linkedIncomplete(report.external)
                  ? t('主站没有发现变化。', 'No website changes detected.') : t('没有发现变化。', 'No changes detected.')}</p>
              {/if}
            {:else}
              <p class="quiet" role="status">{t('正在载入…', 'Loading…')}</p>
            {/if}
          </div>
        {/if}
      </article>
    {:else}
      <p class="empty">{t('尚未执行资料任务。', 'No tasks yet.')}</p>
    {/each}
  {:else}
    <p class="center-state" role="status">{t('正在载入…', 'Loading…')}</p>
  {/if}
</section>

<style>
  header { display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; font-size: 14px; }
  article + article { border-top: 1px solid var(--line); }
  .task {
    padding: 15px var(--inset);
    border: none;
    display: grid;
    grid-template-columns: auto 1fr 1.4fr 2fr auto;
    align-items: center;
    text-align: left;
    font-size: 14px;
    gap: 6px 16px;
    width: 100%;
  }
  .task[aria-expanded=true] { color: var(--green); background: #f4f8f4; }
  .summary { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 12px; font-variant-numeric: tabular-nums; }
  .summary small { color: var(--muted); font-size: 13px; }
  .summary .attention { color: #944117; }
  .report { padding: 16px var(--inset); overflow-wrap: anywhere; font-size: 14px; line-height: 1.6; }
  ul { padding-left: 18px; max-height: 14rem; overflow-y: auto; }
  .filters { margin: 16px 0; }
  .filters button { padding: 6px 10px; font-size: 13px; }
  .filters button[aria-pressed=true] { color: var(--green); background: var(--wash); border-color: var(--green); }
  .change { border-top: 1px solid var(--line); padding: 10px 0; }
  .change strong { margin-right: 6px; }
  pre { white-space: pre-wrap; max-height: 45vh; overflow-y: auto; font-size: 13px; }
  .added { background: #e2f4e6; color: #165323; }
  .removed { background: #ffebe6; color: #8a2c24; }
  @media (max-width: 840px) {
    .task { grid-template-columns: auto minmax(0, 1fr) auto; }
    .task .quiet { grid-row: 2; grid-column: 2 / 4; }
    .summary { grid-row: 3; grid-column: 2 / 4; }
    .summary:empty { display: none; }
  }
</style>
