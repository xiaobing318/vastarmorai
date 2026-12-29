<script lang="ts">
  import { onMount, tick } from 'svelte';
  import { ApiError, type api, type Localize } from './api';
  import { bytes, editionHint, label, libraryError, linkedIncomplete, linkedSummary, readMaterial, readReport, root, writeMaterial, taskStatus, timestamp,
    type Edition, type Filters, type Library, type Overview, type ReviewDecision, type Task } from './materials';
  import { reviewScopes, reviewTotals, scopeLabel, type ReviewScope } from './material-reviews';
  import { validCounts, type ReviewCounts, type Sheets } from './review-sheets';
  import MaterialSchedule from './MaterialSchedule.svelte';
  import MaterialBrowser from './MaterialBrowser.svelte';
  import MaterialHistory from './MaterialHistory.svelte';
  import MaterialVersions from './MaterialVersions.svelte';
  import MaterialDownload from './MaterialDownload.svelte';
  import MaterialCoverage from './MaterialCoverage.svelte';
  import MaterialReviews from './MaterialReviews.svelte';
  import MaterialKnowledge from './MaterialKnowledge.svelte';
  import OfficialAnalysisQueue from './OfficialAnalysisQueue.svelte';
  import MaterialPreview from './MaterialPreview.svelte';
  import MaterialWorkbench from './MaterialWorkbench.svelte';
  import { moveFocus, primary, primaryView, tasks, viewLabel, website, type View } from './material-views';

  let { t, request, onreload }: {
    t: Localize; request: typeof api; onreload: () => Promise<unknown>;
  } = $props();
  let data = $state.raw<Overview>();
  let polling: AbortController | undefined;
  let readError = $state<unknown>(null), commandError = $state<unknown>(null);
  let submitting = $state(false);
  let view = $state<View>('workbench');
  let reviewFilter = $state<ReviewScope>('pending');
  let importScope = $state<ReviewScope>();
  const main = $derived(primaryView(view));
  const official = $derived(main === 'browse');
  const secondary = $derived(official ? website : main === 'reviews' ? tasks : []);
  let filters = $state<Filters>({ section: '', status: '', q: '', source: '' });
  let archive = $state(false);
  let search = $state({q: '', source: ''}), importSearch = $state({q: '', source: ''});
  let imported = $state<Filters>({ section: 'Knowledge', status: '', q: '', source: '' });
  let submitted = $state(''), historyId = $state('');
  let requestedRevision = $state('');
  let outcome = $state.raw<Task>();
  let reportError = $state<unknown>(null);
  let library = $state.raw<Library>();
  // A null pin follows publications, an explicit version stays fixed until the user changes it.
  let pinned = $state.raw<Edition | null>(null);
  const active = $derived(library?.items.find(item => item.version === library?.version));
  const latest = $derived(library?.items.find(item => item.version === library?.latestVersion));
  const selected = $derived(pinned === null ? latest : library?.items.find(item => item.version === pinned?.version));
  let revision = $state(0);
  const busy = $derived(!!readError || submitting || !!submitted || !!data?.running);
  const controller = new AbortController();
  let dialog = $state<HTMLDialogElement>();
  let target = $state.raw<{ from: Edition; to: Edition; snapshot: Library }>();

  let reviewQueues = $state.raw<{ official?: ReviewCounts; manual?: ReviewCounts }>({});
  let reviewError = $state<unknown>(), retryQueues = $state(0);
  const queueTarget = $derived(view === 'workbench' ? 'both' : official && view !== 'collection' ? 'official' : '');
  let refreshQueues: (() => void) | undefined;

  // Request summary counts only on screens that use them. A single document
  // suffices because totals are computed across all pages and all filters.
  $effect(() => {
    void retryQueues;
    const version = active?.version, pinned = library?.revision;
    reviewQueues = {};
    reviewError = undefined;
    if (!version || !pinned || !queueTarget) return;
    const reader = new AbortController(), { signal } = reader;
    let loading = false;
    async function counts(origin: string) {
      const query = new URLSearchParams({ origin, version: String(version), revision: pinned!,
        state: 'pending', page: '1', pageSize: '1' });
      const result = await readMaterial<Sheets>(request, root + '/review-sheets?' + query, signal);
      if (result.version !== version || result.revision !== pinned || !Number.isSafeInteger(result.epoch) || !validCounts(result.totals))
        throw new ApiError(409, 'stale_revision', '');
      return result;
    }
    const both = queueTarget === 'both';
    // Private evidence can change independently of the public library revision.
    // Reuse the overview poll and skip a tick if a slow directory is still loading.
    refreshQueues = async () => {
      if (loading || signal.aborted || library?.revision !== pinned) return;
      loading = true;
      try {
        const [site, imports] = await Promise.all([counts('official'), both ? counts('manual') : undefined]);
        if (signal.aborted) return;
        if (imports && site.epoch !== imports.epoch) throw new ApiError(409, 'stale_revision', '');
        reviewQueues = { official: site.totals, manual: imports?.totals };
        reviewError = undefined;
      } catch (error) {
        if (signal.aborted) return;
        reviewQueues = {};
        reviewError = error;
      } finally {
        loading = false;
      }
    };
    refreshQueues();
    return () => {
      reader.abort();
      refreshQueues = undefined;
    };
  });

  async function poll() {
    if (controller.signal.aborted) return;
    polling?.abort();
    const current = new AbortController();
    polling = current;
    const signal = AbortSignal.any([controller.signal, current.signal]);
    try {
      const status = () => readMaterial<Overview | { available: false }>(request, root + '/status', signal);
      let result = await status();
      let versions = library;
      if (result.available && versions?.revision !== result.revision) {
        versions = await readMaterial<Library>(request, root + '/versions', signal);
        if (versions.revision !== result.revision) result = await status();
      }
      if (signal.aborted) return;
      if (!result.available) throw new ApiError(503, 'materials_unavailable', '');
      if (!versions || versions.revision !== result.revision) throw new ApiError(409, 'stale_revision', '');
      if (versions.revision !== library?.revision) dialog?.close();
      if (data?.running && !result.running) revision++;
      library = versions;
      data = result;
      refreshQueues?.();
      readError = null;
      // Another administrator's job can start between polls. Match only the returned task ID.
      if (submitted && (!result.running || result.taskId !== submitted)) {
        try {
          const task = await readReport(request, submitted, signal);
          if (signal.aborted) return;
          reportError = null;
          if (task.status !== 'running') {
            outcome = task;
            submitted = '';
            revision++;
          }
        } catch (e) {
          if (!signal.aborted) reportError = e;
        }
      }
    } catch (e) {
      if (!signal.aborted) {
        readError = e;
        dialog?.close();
      }
    } finally {
      if (polling === current) polling = undefined;
    }
  }
  onMount(() => {
    function refresh() {
      if (!document.hidden && !polling && !submitting) void poll();
    }
    void poll();
    const timer = window.setInterval(refresh, 5000);
    document.addEventListener('visibilitychange', refresh);
    return () => {
      controller.abort();
      document.removeEventListener('visibilitychange', refresh);
      window.clearInterval(timer);
    };
  });

  async function run(action: 'check' | 'update' | 'rollback' | 'review' | 'supplement' | 'understand', review?: ReviewDecision) {
    if (busy || !data || (action === 'rollback' && !target) || (action === 'review' && !review)) return;
    submitting = true;
    polling?.abort();
    reportError = null;
    outcome = undefined;
    historyId = '';
    commandError = null;
    requestedRevision = '';
    try {
      if (action === 'understand') {
        // This queues idle work on the active library, without a synchronous task report.
        const revision = data.revision;
        const result = await writeMaterial<{ accepted: boolean }>(request, root + '/understand', { revision }, controller.signal);
        if (!result?.accepted) throw new ApiError(0, 'materials_write_unknown', '');
        if (!controller.signal.aborted) {
          requestedRevision = revision;
          await poll();
        }
        return;
      }
      const body = action === 'rollback' && target ? {
        version: target.from.version, targetVersion: target.to.version, revision: target.snapshot.revision,
      } : review ?? {};
      const result = await writeMaterial<{ taskId: string }>(request, root + '/' + action, body, controller.signal);
      if (typeof result?.taskId !== 'string' || !result.taskId.trim()) throw new ApiError(0, 'materials_write_unknown', '');
      if (!controller.signal.aborted) {
        submitted = result.taskId;
        await poll();
      }
    } catch (e) {
      if (!controller.signal.aborted) {
        commandError = e;
        if (action === 'review') revision++;
        await poll();
      }
    } finally {
      submitting = false;
    }
  }
  async function settingsChanged() {
    await Promise.all([poll(), onreload()]);
  }
  async function navigate(next: View, id = '', scope?: ReviewScope) {
    const previous = document.activeElement;
    if (next === 'history') historyId = id;
    if (next === 'reviews' && next !== view) reviewFilter = scope ?? 'pending';
    if (next === 'importReviews' && next !== view) importScope = scope;
    view = next;
    await tick();
    if (view === next && previous && !previous.isConnected && document.activeElement === document.body) {
      const key = next === 'browse' ? 'official' : next;
      document.querySelector<HTMLButtonElement>('.materials [data-view="' + key + '"][aria-pressed="true"]')?.focus();
    }
  }
  function browse(version: number) {
    const item = library?.items.find(item => item.version === version);
    if (item) pinned = item === latest ? null : item;
  }
  function confirmRollback(item: Edition) {
    if (busy || !active || !library || active.version === item.version) return;
    target = { from: active, to: item, snapshot: library };
    dialog?.showModal();
  }
</script>

{#snippet edition(item: Edition, snapshot: Library)}
  {@const hint = editionHint(item, snapshot.items, t)}
  {item.versionName}{#if hint} <small>{hint}</small>{/if}
{/snippet}

<div class="materials">
  <header class="page-heading">
    <div class="title">
      <h1>{t('资料库', 'Materials')}</h1>
      {#if active && library && view !== 'workbench'}
        <span>{t('当前版本', 'Active')} · {@render edition(active, library)}</span>
      {/if}
    </div>
    {#if data}
      <button data-view="versions" aria-pressed={view === 'versions'} onclick={() => navigate('versions')}>
        <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true">
          <path d="M3 4h18v5H3zM5 9v11h14V9M9 13h6" />
        </svg>
        {viewLabel('versions', t)}
      </button>
    {/if}
  </header>
  {#if data}
    <div class="sources" role="group" aria-label={t('资料库导航', 'Library navigation')}>
      {#each primary as key}
        <button data-view={key === 'browse' ? 'official' : key === 'reviews' ? 'tasks' : key} aria-pressed={main === key}
          onkeydown={moveFocus} onclick={() => navigate(key)}>{viewLabel(key, t, true)}</button>
      {/each}
    </div>
  {/if}
  {#if readError}
    <div class="feedback error" role="alert">
      {libraryError(readError, t)}
      {#if data}{t('当前显示上次读取的状态。', 'Showing the last known state.')}{/if} <button class="text-action" onclick={() => poll()}>{t('重试', 'Retry')}</button>
    </div>
  {/if}
  {#if reviewError && queueTarget}
    <p class="feedback error" role="alert">
      {t('审核统计暂不可用', 'Review counts unavailable')} · {libraryError(reviewError, t)}
      <button class="text-action" onclick={() => retryQueues++}>{t('重试', 'Retry')}</button>
    </p>
  {/if}
  {#if commandError}
    <p class="feedback error" role="alert">
      {libraryError(commandError, t)}
    </p>
  {/if}
  {#if !data && !readError}
    <p class="center-state" role="status">{t('正在载入…', 'Loading…')}</p>
  {/if}

  {#if data && library}
    {#if !readError && data.running}
      {@const progress = data.progress}
      <div class="feedback success actions" role="status">
        <span class="status running"><span></span>{label(data.action || 'running', t)}</span>
        {#if progress.phase}{label(progress.phase, t)}{/if}
        {#if progress.done != null}
          {progress.done}{#if progress.total} / {progress.total}{/if}
        {/if}
        {#if progress.bytes} · {bytes(progress.bytes)}{/if}
        {#if data.taskId}<small class="task-id">{t('任务', 'Task')} {data.taskId}</small>{/if}
      </div>
    {/if}
    {#if reportError && submitted}
      <div class="feedback actions warning" role="alert">
        {t('结果未知', 'Outcome unknown')} · {t('任务', 'Task')} {submitted} · {libraryError(reportError, t)}
        <button class="text-action" onclick={poll}>{t('按任务号查询', 'Check by task ID')}</button>
        <button class="text-action" onclick={() => { navigate('history', submitted); submitted = ''; reportError = null; }}>
          {t('转到更新记录核对', 'Check in history')}
        </button>
      </div>
    {:else if submitted && !data.running}
      <p class="feedback warning" role="status">{t('正在核对任务结果', 'Checking task result')} · {submitted}</p>
    {:else if outcome}
      {@const warning = outcome.status !== 'success' || outcome.report?.complete === false || linkedIncomplete(outcome.report?.external)}
      <div class="feedback actions" class:warning class:success={!warning} role="status">
          {label(outcome.kind, t)} · {taskStatus(outcome, t)}
          {#if outcome.report?.complete === false && outcome.kind !== 'supplement'} · {t('主站未完成', 'Website incomplete')}{/if}
          {#if outcome.report?.external} · {linkedSummary(outcome.report.external, t)}{/if}
          {#if outcome.report?.versionName} · {outcome.report.versionName}{/if}
          {#if outcome.report?.error} · {outcome.report.error}{/if}
        <button class="text-action" onclick={() => navigate('history', outcome?.id)}>{t('查看更新历史', 'View history')}</button>
      </div>
    {:else if !readError && data.error && !commandError && !submitted}
      <p class="feedback error" role="alert">{data.error}</p>
    {/if}

    {#if view === 'workbench' && active && latest}
      <MaterialWorkbench {t} {request} {data} {library} {active} {latest} {revision} {navigate} {reviewQueues} />
    {:else if view === 'workbench'}
      <p class="feedback warning" role="alert">{t('版本信息不完整，请核对资料库。', 'Incomplete version information. Check the library.')}</p>
    {/if}
    {#if secondary.length}
      <div class="switcher">
        <div role="group" aria-label={viewLabel(main, t, true)}>
          {#each secondary as key}
            <button data-view={key} aria-pressed={view === key} onkeydown={moveFocus}
              onclick={() => navigate(key)}>{viewLabel(key, t)}</button>
          {/each}
        </div>
      </div>
    {/if}
    {#if official && view !== 'collection'}
      <div class="official-tools">
        <p class="quiet">{t('检查差异只生成报告。立即更新会发布核验通过的官网资料。', 'Check for changes to preview differences. Update now publishes verified content from the official site.')}</p>
        <div class="actions">
          <button disabled={busy} onclick={() => run('check')}>{label('check', t)}</button>
          <button class="supplement" disabled={busy} onclick={() => run('supplement')}>{label('supplement', t)}</button>
          <button class="primary" disabled={busy} onclick={() => run('update')}>{t('立即更新', 'Update now')}</button>
        </div>
      </div>
      <div class="times">
        <span>{t('最近完整更新', 'Last complete update')} <b>{timestamp(data.lastCompleteUpdateAt ?? null)}</b></span>
        <span>{t('最近检查', 'Last check')} <b>{timestamp(data.lastCheckedAt)}</b></span>
        <span>{t('最近外链补采', 'Last linked source fetch')} <b>{timestamp(data.lastSupplementAt ?? null)}</b></span>
        <span>{t('北京时间', 'Beijing time')}</span>
      </div>
      <div class="backfill">
        <button class="understand" disabled={busy} onclick={() => run('understand')}>
          {t('补建官网理解副本', 'Analyze archived website materials')}
        </button>
        <span class="quiet" role="status">
          {#if requestedRevision === library.revision}
            {t('已提交补建请求。请查看资料理解进度和资料详情。',
              'Request accepted. Check analysis progress and document details for results.')}
          {:else}
            {t('仅处理当前服务版本中已保存的官网资料。官网更新后会自动处理。',
              'Uses official materials stored in the active version. Website updates trigger analysis automatically.')}
          {/if}
        </span>
      </div>
    {/if}
    {#if official && data.localChanges?.length}
      <details class="feedback warning">
        <summary>{t('检测到本地资料差异，请核对迁移记录。', 'Local changes detected. Check the migration report.')} · {data.localChanges.length}</summary>
        <ul>{#each data.localChanges as path}<li>{path}</li>{/each}</ul>
      </details>
    {/if}
    {#if official && view !== 'collection' && (data.coverage || data.reviewCounts || data.external)}
      {@const totals = reviewTotals(reviewQueues.official)}
      <div class="evidence">
        {#each reviewScopes as scope}
          <button data-review={scope} onclick={() => navigate('reviews', '', scope)}>{scopeLabel(scope, t)} <b>{totals[scope] ?? '—'}</b></button>
        {/each}
        <button onclick={() => view = 'coverage'}>{t('目录待核验', 'Listings to verify')} <b>{data.pendingReviewCount ?? '—'}</b></button>
        <button onclick={() => view = 'coverage'}>{t('受限资料', 'Restricted documents')} <b>{active?.restrictedCount ?? '—'}</b></button>
        <button onclick={() => view = 'coverage'}>{t('来源冲突', 'Source conflicts')}
          <b>{data.coverage ? Object.values(data.coverage).reduce((total, item) => total + item.conflicts, 0) : '—'}</b>
        </button>
        <button onclick={() => view = 'coverage'}>{t('外链访问受限', 'Blocked links')} <b>{data.external?.blocked ?? '—'}</b></button>
        <button onclick={() => view = 'coverage'}>{t('外链待补采', 'Queued links')} <b>{data.external?.pending ?? '—'}</b></button>
      </div>
    {/if}
    <div class="selection" hidden={view !== 'browse' && view !== 'versions'}>
      <label>
        {t('浏览版本', 'Browse version')}
        <select value={pinned?.version ?? library.latestVersion} onchange={event => browse(Number(event.currentTarget.value))}>
          {#if pinned && !selected}
            <option value={pinned.version} disabled>{pinned.versionName} · {t('已轮换', 'Expired')}</option>
          {/if}
          {#each library.items as item (item.version)}
            {@const hint = editionHint(item, library.items, t)}
            <option value={item.version}>{item.versionName}{hint ? ' · ' + hint : ''}
              {item === latest ? t(' · 最新', ' · Latest') : ''}{item === active ? t(' · 使用中', ' · Active') : ''}</option>
          {/each}
        </select>
      </label>
      {#if selected && selected !== active}
        <span class="quiet">{t('此版本只读。问答、审核与采集仍基于当前服务版本。', 'Read-only edition. Chat, reviews and collection use the active version.')}</span>
      {/if}
    </div>
    {#if !selected && (view === 'browse' || view === 'versions')}
      <p class="feedback warning" role="alert">{t('所选资料版本已轮换，请重新选择。', 'The selected version has expired. Choose another version.')}</p>
    {/if}
    {#if view === 'browse' || view === 'versions'}
      <div class="switcher">
        {#if view === 'versions'}
          <button data-view="archive" disabled={!selected} aria-pressed={archive} onclick={() => archive = !archive}>
            {t('浏览录入资料', 'Browse imports')}
          </button>
        {/if}
        <MaterialDownload {t} {request} revision={library.revision} edition={selected} {latest} disabled={busy} />
      </div>
    {/if}
    {#if view === 'knowledge' || view === 'importReviews' || view === 'jobs'}
      <section class="panel knowledge-pane" aria-label={viewLabel(view, t)}>
        <MaterialKnowledge {t} {request} mode={view} {importScope} revision={library.revision} {active} {busy} overview={data} overviewError={readError} onrefresh={poll} />
      </section>
    {:else if view === 'analysis' && active}
      <section class="panel" aria-label={viewLabel(view, t)}>
        <OfficialAnalysisQueue {t} {request} revision={library.revision} edition={active} disabled={busy} />
      </section>
    {:else if view === 'history'}
      {#key historyId}
        <MaterialHistory {t} {request} {data} {revision} items={library.items} initial={historyId} />
      {/key}
    {:else if view === 'coverage'}
      <MaterialCoverage {t} overview={data} queues={reviewQueues.official} crawl={data.lastCoverage} discovery={data.discovery}
        pending={data.pendingReviewCount} external={data.external} onreviews={scope => navigate('reviews', '', scope)} />
    {:else if view === 'reviews' && active}
      <MaterialReviews {t} {request} {active} {busy} revision={library.revision} initial={reviewFilter}
        refreshToken={revision} onrefresh={poll} onreview={decision => run('review', decision)} />
    {:else if view === 'versions'}
      {#if archive && selected}
        {#key selected.version + '/' + library.revision}
          <MaterialBrowser {t} {request} data={selected} revision={library.revision} origin="manual" bind:filters={imported} bind:query={importSearch} />
        {/key}
      {/if}
      <p class="quiet scope">{t('备份与回退同时涉及官网和录入资料。离线副本无法接收导出后的更正或撤销。', 'Backups and rollbacks include official and imported materials. Offline copies cannot receive later corrections or withdrawals.')}</p>
      <MaterialVersions {t} {library} {busy} activate={confirmRollback} browse={item => {
        browse(item.version);
        view = 'browse';
      }} />
    {:else if view === 'browse' && selected}
      {#key selected.version + '/' + library.revision}
        <MaterialBrowser {t} {request} data={selected} revision={library.revision} bind:filters bind:query={search} />
      {/key}
    {/if}
  {/if}
  {#if data || readError instanceof ApiError && readError.code === 'materials_unavailable'}
    <section hidden={!!data && view !== 'settings' && view !== 'collection'} aria-label={viewLabel(view === 'collection' ? view : 'settings', t)}>
      <MaterialSchedule {t} {request} overview={readError ? null : data ?? null} {busy} offline={!!readError}
        group={view === 'settings' || !data ? 'shared' : 'official'} onreload={settingsChanged} />
      {#if data && view === 'settings'}<MaterialPreview {t} {request} {data} {readError} {poll} />{/if}
    </section>
  {/if}
</div>

<dialog class="account-dialog" bind:this={dialog} aria-labelledby="rollback-title">
  <h2 id="rollback-title">{t('切换服务版本', 'Switch active version')}</h2>
  {#if target}
    <p class="impact">{t('将问答资料从', 'Switch live answers from')} {@render edition(target.from, target.snapshot)}
      {t('切换至', 'to')} {@render edition(target.to, target.snapshot)}{t('。已失效的事实仍受限制。', '. Restrictions on invalidated facts remain in place.')}</p>
    <p class="quiet">{t('将同时切换官网资料和后台录入资料，影响之后的问答、审核与更新。',
      'The switch affects both website and imported materials for future answers, reviews and updates.')}</p>
    <div class="actions">
      <button onclick={() => dialog?.close()}>{t('取消', 'Cancel')}</button>
      <button class="primary" disabled={busy || !data} onclick={() => { dialog?.close(); void run('rollback'); }}>
        {t('确认切换', 'Confirm switch')}
      </button>
    </div>
  {/if}
</dialog>

<style>
  .materials { --inset: clamp(16px, 2.1vw, 26px); overflow-wrap: anywhere; }
  .knowledge-pane { padding: var(--inset); }
  .page-heading, .switcher { flex-wrap: wrap; }
  .page-heading { margin-bottom: 18px; }
  .title, .official-tools { display: flex; align-items: center; flex-wrap: wrap; gap: 12px; }
  .title span { padding-left: 14px; border-left: 1px solid var(--line); color: var(--muted); font-size: 14px; overflow-wrap: anywhere; }
  .page-heading button { display: inline-flex; align-items: center; gap: 8px; font-size: 14px; }
  .sources { display: flex; flex-wrap: wrap; gap: 4px 8px; margin-bottom: 20px; border-bottom: 1px solid var(--line); }
  .sources button { background: transparent; border-radius: 0; border: 0; padding: 11px 14px; color: var(--muted);
    font-size: 15px; border-bottom: 3px solid transparent; }
  .sources button[aria-pressed=true] { color: var(--green); border-color: var(--green); font-weight: 680; }
  .page-heading button[aria-pressed=true] { background: var(--wash); color: var(--green); border-color: var(--green); }
  .official-tools { justify-content: space-between; margin-bottom: 14px; }
  .materials > .feedback { margin: 14px 0; }
  ul { max-height: 15rem; overflow-y: auto; padding-left: 18px; }
  .times { display: flex; flex-wrap: wrap; gap: 8px 24px; align-items: baseline; padding-bottom: 12px;
    font-size: 13px; color: var(--muted); font-variant-numeric: tabular-nums; }
  .times b { color: var(--ink); font-weight: 550; white-space: nowrap; }
  .backfill { display: flex; align-items: center; flex-wrap: wrap; gap: 8px 14px; padding-bottom: 12px; font-size: 13px; }
  .backfill span { flex: 1 1 17rem; }
  .understand { padding: 7px 12px; font-size: 14px; }
  .task-id { overflow-wrap: anywhere; }
  .evidence { display: flex; flex-wrap: wrap; gap: 2px 12px; margin: 10px 0 18px; }
  .evidence button { font-size: 13px; background: none; border-color: transparent; color: var(--muted); padding: 6px; }
  .evidence b { color: var(--green); margin-left: 5px; }
  .selection, .selection label { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; font-size: 14px; }
  .scope { margin: 12px 0; }
  .selection { margin-top: 24px; justify-content: space-between; }
  .selection[hidden] { display: none; }
  .selection label, select { max-width: 100%; }
  .selection label { font-weight: 600; }
  select { font-weight: 450; font-variant-numeric: tabular-nums; }
  .switcher { margin: 12px 0; display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .switcher > div { display: flex; flex-wrap: wrap; gap: 2px; }
  .switcher button { padding: 8px 12px; font-size: 14px; border: none; background: none; color: var(--muted); }
  .switcher button[aria-pressed=true], .switcher button:hover { background: #e4f0e7; color: var(--green); }
  .switcher button[aria-pressed=true] { font-weight: 680; }
  @media (max-width: 760px) {
    .sources { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 8rem), 1fr)); gap: 4px;
      padding: 5px; background: #edf2ee; border-radius: 9px; border: 0; }
    .sources button { padding: 10px 3px; border: 0; border-radius: 6px; font-size: 14px; }
    .sources button[aria-pressed=true] { color: white; background: var(--green); }
    .switcher button { padding: 8px; }
    .title span { padding: 0; border: 0; }
    .selection label { width: 100%; }
    select { width: 100%; }
  }
</style>
