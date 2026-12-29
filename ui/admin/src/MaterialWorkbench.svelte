<script lang="ts">
  import type { api, Localize } from './api';
  import { bytes, editionHint, label, libraryError, readMaterial, root, taskStatus, timestamp,
    type Edition, type Library, type Overview, type Task } from './materials';
  import { reviewTotals, type ReviewScope } from './material-reviews';
  import MaterialTextGaps from './MaterialTextGaps.svelte';
  import type { ReviewCounts } from './review-sheets';
  import { caption } from './knowledge';
  import { knowledgeStatus } from './knowledge-status.svelte';
  import { viewLabel, type View } from './material-views';

  let { t, request, data, library, active, latest, revision, navigate, reviewQueues }: {
    t: Localize; request: typeof api; data: Overview; library: Library; active: Edition; latest: Edition;
    reviewQueues: { official?: ReviewCounts; manual?: ReviewCounts };
    revision: number; navigate: (view: View, id?: string, scope?: ReviewScope) => void;
  } = $props();

  const feed = knowledgeStatus(() => request, () => library.revision);
  const imports = $derived(!feed.error && feed.status?.revision === library.revision ? feed.status : undefined);
  const manual = $derived(reviewTotals(reviewQueues.manual));
  const official = $derived(reviewTotals(reviewQueues.official));
  const held = $derived(imports?.jobs.filter(job => job.status === 'failed' || job.status === 'paused').length);
  const conflicts = $derived(imports?.batches?.filter(batch => batch.status === 'conflict').length);
  const jobs = $derived(imports?.jobs.slice(0, 3));
  const vision = $derived(data.visionProgress);
  let history = $state.raw<Task[]>(), failure = $state<unknown>(), retry = $state(0);
  const key = $derived([revision, retry, data.taskId, data.revision, data.lastCheckedAt, data.lastSupplementAt].join('/'));

  $effect(() => {
    void key;
    const controller = new AbortController(), { signal } = controller;
    failure = undefined;
    readMaterial<{ items: Task[] }>(request, root + '/history', signal)
      .then(result => { if (!signal.aborted) history = result.items.slice(0, 3); })
      .catch(error => { if (!signal.aborted) failure = error; });
    return () => controller.abort();
  });
</script>

{#snippet edition(item: Edition)}
  {@const hint = editionHint(item, library.items, t)}
  <strong>{item.versionName}</strong>{#if hint}<small>{hint}</small>{/if}
{/snippet}

{#snippet link(view: View, title: string, count: number | null | undefined, scope: ReviewScope = 'pending')}
  <button class="todo" data-target={view} data-review={view === 'reviews' || view === 'importReviews' ? scope : undefined}
    onclick={() => navigate(view, '', scope)}>
    <span>{title}</span>
    <b class:attention={scope === 'pending' && !!count}>{count ?? '—'}</b>
    <i class="chevron"></i>
  </button>
{/snippet}

<div class="workbench">
  <section class="panel summary">
    <div class="editions">
      <div>
        <span class="status running"><span></span>{t('当前服务版本', 'Active version')}</span>
        {@render edition(active)}
      </div>
      <div>
        <span>{t('最新创建版本', 'Newest version')}</span>
        {@render edition(latest)}
      </div>
    </div>
    <div class="totals">
      <div>
        <span>{t('可引用资料', 'Citable documents')}</span>
        <strong>{data.citableCount ?? '—'} <small>/ {active.documentCount}</small></strong>
        <span>{t('正文已核验 ', 'Verified ')}{active.verifiedCount}</span>
      </div>
      <div>
        <span>{t('原件容量', 'Stored originals')}</span>
        <strong>{bytes(active.assetBytes)}</strong>
        <span>{active.assetCount}{t(' 份原件', ' originals')}</span>
      </div>
    </div>
    <div class="actions">
      <button class="primary" onclick={() => navigate('knowledge')}>{t('录入资料', 'Import materials')}</button>
      <button onclick={() => navigate('browse')}>{t('查看官网资料', 'Browse website materials')}</button>
    </div>
  </section>
  <section class="panel queue">
    <header><h2>{t('待办', 'Needs attention')}</h2>
      <button class="text-action" onclick={() => navigate('reviews')}>{viewLabel('reviews', t, true)} <i class="chevron"></i></button>
    </header>
    {@render link('reviews', t('官网需处理', 'Website decisions and conflicts'), official.pending)}
    {@render link('importReviews', t('录入需处理', 'Import decisions and conflicts'), manual.pending)}
    {#if reviewQueues.official?.conflict || reviewQueues.manual?.conflict}
      <p class="conflicts">{t('其中证据冲突', 'Including conflicts')} · {t('官网', 'Website')} {reviewQueues.official?.conflict}
        · {t('录入', 'Imports')} {reviewQueues.manual?.conflict}</p>
    {/if}
    {@render link('jobs', t('录入任务失败或暂停', 'Failed or paused import jobs'), held)}
    {#if conflicts}{@render link('jobs', t('撤销冲突', 'Undo conflicts'), conflicts)}{/if}
    {#if data.visionStatus === 'unavailable' || vision?.unreleased}
      {@render link('analysis', t('理解服务异常', 'Analysis service issue'), vision?.unreleased || undefined)}
    {/if}
    {#if data.reviewCounts?.cacheUnavailable}
      <p class="feedback warning" role="status">
        {t('官网原件识别缓存暂不可用。请检查资料服务日志。', 'Website recognition cache unavailable. Check the materials service logs.')}
      </p>
    {/if}
    <details class="other">
      <summary>{t('已搁置、受限与资料覆盖', 'Deferred, restricted and coverage')}</summary>
      {@render link('reviews', t('官网已搁置', 'Deferred website facts'), official.deferred, 'deferred')}
      {@render link('importReviews', t('录入已搁置', 'Deferred imports'), manual.deferred, 'deferred')}
      {@render link('reviews', t('官网受限事实', 'Restricted website facts'), official.restricted, 'restricted')}
      {@render link('importReviews', t('录入受限事实', 'Restricted import facts'), manual.restricted, 'restricted')}
      {#key library.revision}<MaterialTextGaps {t} {request} revision={library.revision} />{/key}
      {@render link('coverage', t('目录待核验', 'Listings to verify'), data.pendingReviewCount)}
      {@render link('coverage', t('外链待补采', 'Linked sources to fetch'), data.external?.pending)}
    </details>
    {#if feed.error}
      <p class="feedback error" role="alert">{libraryError(feed.error, t)}
        <button class="text-action" onclick={feed.refresh}>{t('重试', 'Retry')}</button>
      </p>
    {/if}
  </section>
  <section class="panel recent">
    <header>
      <h2>{t('最近任务', 'Recent tasks')}</h2>
      <span>{t('北京时间', 'Beijing time')}</span>
    </header>
    <div class="columns">
      <div>
        <button class="subhead" onclick={() => navigate('history')}>{t('官网和版本更新', 'Website and version updates')} <i class="chevron"></i></button>
        {#if failure}
          <p class="feedback error" role="alert">{libraryError(failure, t)}
            <button class="text-action" onclick={() => retry++}>{t('重试', 'Retry')}</button>
          </p>
        {:else if history}
          {#each history as task (task.id)}
            <button class="task-row" onclick={() => navigate('history', task.status === 'running' ? '' : task.id)}>
              <span>{label(task.kind, t)} <small>{timestamp(task.startedAt)}</small></span>
              <span class="status" class:running={task.status === 'success' && task.report?.complete !== false && task.report?.external?.complete !== false}
                class:failed={['failed', 'interrupted'].includes(task.status)}><span></span>{taskStatus(task, t)}</span>
            </button>
          {:else}
            <p class="quiet">{t('暂无官网更新记录。', 'No website updates yet.')}</p>
          {/each}
        {:else}
          <p class="quiet" role="status">{t('正在载入…', 'Loading…')}</p>
        {/if}
      </div>
      <div>
        <button class="subhead" onclick={() => navigate('jobs')}>{viewLabel('jobs', t)} <i class="chevron"></i></button>
        {#if jobs}
          {#each jobs as job (job.id)}
            <button class="task-row" onclick={() => navigate('jobs')}>
              <span>{job.dataset} <small>{caption(job.action, t)}{#if job.total} · {job.done} / {job.total}{/if}</small></span>
              <span class="status" class:running={job.status === 'completed'} class:failed={job.status === 'failed'}>
                <span></span>{caption(job.status, t)}
              </span>
            </button>
          {:else}
            <p class="quiet">{t('暂无录入任务。', 'No import jobs yet.')}</p>
          {/each}
        {:else}
          <p class="quiet">{feed.error ? t('录入状态暂不可用', 'Import status unavailable') : t('正在载入…', 'Loading…')}</p>
        {/if}
      </div>
    </div>
  </section>
  <div class="foot">
    <button onclick={() => navigate('analysis')}>
      {viewLabel('analysis', t)}
      {#if data.visionStatus} · {label(data.visionStatus, t)}{/if}
      {#if vision?.total} · {vision.done} / {vision.total}{/if}<i class="chevron"></i>
    </button>
    <button onclick={() => navigate('collection')}>
      {viewLabel('collection', t)}{#if data.nextAt} · {t('下次运行', 'Next run')} {timestamp(data.nextAt)}{/if}<i class="chevron"></i>
    </button>
  </div>
</div>

<style>
  .workbench { display: grid; gap: 18px; grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr);
    font-size: 14px; color: var(--muted); font-variant-numeric: tabular-nums; }
  section { padding: var(--inset); min-width: 0; }
  .summary { display: grid; gap: 20px; background: linear-gradient(115deg, #edf7ef, #fff); border-color: #cbded1; }
  .totals, .editions, .columns { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; }
  .totals { border-top: 1px solid #d2e0d6; padding-top: 18px; }
  .totals span, .editions span, .recent header span { font-size: 13px; }
  .summary strong { display: block; font-weight: 650; font-size: clamp(15px, 1.45vw, 19px); margin-block: 6px; color: var(--ink); }
  .totals strong { font-size: clamp(20px, 2.3vw, 28px); }
  .totals div:first-child strong { color: var(--green); }
  small { font-size: 13px; font-weight: 450; color: var(--muted); }
  header, .foot, .task-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; justify-content: space-between; }
  header { margin-bottom: 12px; color: var(--ink); }
  .queue { padding-block: 14px; }
  .conflicts { color: #8e440f; margin: 0 0 10px; }
  .other summary { padding: 11px 0; border-top: 1px solid var(--line); }
  .other b.attention { color: var(--muted); }
  .todo, .task-row, .subhead, .foot button { width: 100%; padding: 11px 0; text-align: left; font-size: 14px;
    border: 0; border-top: 1px solid var(--line); border-radius: 0; background: transparent; }
  .todo { display: grid; align-items: center; grid-template-columns: 1fr auto auto; gap: 14px; }
  .chevron { margin-right: 4px; color: #63816f; }
  b { color: var(--muted); font-size: 16px; }
  .attention { color: #8e440f; }
  .recent, .foot { grid-column: 1 / -1; }
  .subhead, .foot button { color: var(--green); }
  .subhead i, .foot i { margin-left: 6px; }
  .columns { gap: 12px 40px; }
  .columns small { margin-left: 6px; display: inline-block; }
  .foot button { width: auto; border: 0; padding: 8px 0; }
  @media (max-width: 940px) {
    .workbench { grid-template-columns: minmax(0, 1fr); gap: 12px; }
  }
  @media (max-width: 630px) {
    .columns, .editions { grid-template-columns: minmax(0, 1fr); gap: 10px; }
    .totals { gap: 8px; }
    .summary { gap: 14px; }
    .actions button { flex-grow: 1; }
  }
</style>
