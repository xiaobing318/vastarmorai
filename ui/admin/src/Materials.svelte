<script lang="ts">
  import { onMount } from 'svelte';
  import { type api, type Localize } from './api';
  import { bytes, editionHint, label, libraryError, linkedIncomplete, linkedSummary, root, taskStatus, timestamp,
    type Edition, type Filters, type Library, type Overview, type ReviewDecision, type Task } from './materials';
  import MaterialSchedule from './MaterialSchedule.svelte';
  import MaterialBrowser from './MaterialBrowser.svelte';
  import MaterialHistory from './MaterialHistory.svelte';
  import MaterialVersions from './MaterialVersions.svelte';
  import MaterialDownload from './MaterialDownload.svelte';
  import MaterialCoverage from './MaterialCoverage.svelte';
  import MaterialReviews from './MaterialReviews.svelte';
  import MaterialKnowledge from './MaterialKnowledge.svelte';
  import OfficialPreviews from './OfficialPreviews.svelte';

  let { t, request, onreload }: {
    t: Localize; request: typeof api; onreload: () => Promise<unknown>;
  } = $props();
  let status = $state.raw<Overview | {available: false} | null>(null);
  const data = $derived(status?.available ? status : null);
  let polling = false, attempt = 0;
  let readError = $state<unknown>(null), commandError = $state<unknown>(null);
  let submitting = $state(false), completed = $state(false);
  let view = $state<'browse' | 'coverage' | 'reviews' | 'versions' | 'history' | 'knowledge'>('browse');
  let filters = $state<Filters>({ section: '', status: '', q: '', source: '' });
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

  async function poll() {
    const id = ++attempt;
    polling = true;
    try {
      const { signal } = controller;
      let result = await request<typeof status>(root + '/status', 'GET', undefined, signal);
      if (id !== attempt || signal.aborted) return;
      let versions = library;
      if (result?.available && versions?.revision !== result.revision) {
        versions = await request<Library>(root + '/versions', 'GET', undefined, signal);
        if (id !== attempt || signal.aborted) return;
        if (versions.revision !== result.revision) {
          // Publication may have committed between the two reads. Never combine different snapshots.
          result = await request<typeof status>(root + '/status', 'GET', undefined, signal);
          if (id !== attempt || signal.aborted) return;
          if (result?.available && versions.revision !== result.revision) return;
        }
      }
      if (result?.available && result.running && !submitted) {
        outcome = undefined;
        reportError = null;
      }
      const finished = result?.available && submitted && result.taskId !== submitted;
      if (finished) {
        // A different task can start between two polls. Show only the exact submitted report.
        try {
          const task = await request<Task>(root + '/report?id=' + encodeURIComponent(submitted), 'GET', undefined, signal);
          if (id !== attempt || signal.aborted) return;
          if (task.id === submitted && task.status !== 'running') {
            outcome = task;
            submitted = '';
          }
        } catch (e) {
          if (id !== attempt || signal.aborted) return;
          reportError = e;
          submitted = '';
        }
      }
      if (result?.available && !result.running && (data?.running || finished && !submitted)) {
        completed = true;
        revision++;
      }
      if (!result?.available || versions?.revision !== library?.revision) dialog?.close();
      library = result?.available ? versions : undefined;
      status = result;
      readError = null;
    } catch (e) {
      if (id === attempt && !controller.signal.aborted) readError = e;
    } finally {
      if (id === attempt) polling = false;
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
    attempt++;
    completed = false;
    reportError = null;
    outcome = undefined;
    historyId = '';
    commandError = null;
    requestedRevision = '';
    try {
      if (action === 'understand') {
        // This queues idle work on the active library, without a synchronous task report.
        const revision = data.revision;
        const result = await request<{ accepted: boolean }>(root + '/understand', 'POST', { revision }, controller.signal);
        if (!controller.signal.aborted) {
          if (result.accepted) requestedRevision = revision;
          await poll();
        }
        return;
      }
      const body = action === 'rollback' && target ? {
        version: target.from.version, targetVersion: target.to.version, revision: target.snapshot.revision,
      } : review ?? {};
      const result = await request<{ taskId: string }>(root + '/' + action, 'POST', body, controller.signal);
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
  function showHistory(id = '') {
    historyId = id;
    view = 'history';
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
    <div>
      <h1>{t('资料库', 'Materials')}</h1>
      <p>{t('检查差异只生成报告。立即更新会发布核验通过的官网资料。', 'Check for changes to preview differences. Update now publishes verified content from the official site.')}</p>
    </div>
    {#if data}
      <div class="actions">
        <button disabled={busy} onclick={() => run('check')}>{label('check', t)}</button>
        <button class="supplement" disabled={busy} onclick={() => run('supplement')}>{label('supplement', t)}</button>
        <button class="primary" disabled={busy} onclick={() => run('update')}>{t('立即更新', 'Update now')}</button>
      </div>
    {/if}
  </header>
  {#if readError}
    <div class="feedback error" role="alert">
      {libraryError(readError, t)} <button class="text-action" onclick={() => poll()}>{t('重试', 'Retry')}</button>
    </div>
  {/if}
  {#if commandError}
    <p class="feedback error" role="alert">
      {libraryError(commandError, t)}
    </p>
  {/if}
  {#if status}
    <section class="panel" aria-label={t('资料概览', 'Overview')}>
      {#if data && library && active && latest}
        <dl class="overview">
          <div class="edition">
            <dt>{t('当前服务版本', 'Active version')}</dt>
            <dd>{@render edition(active, library)}</dd>
          </div>
          <div class="edition">
            <dt>{t('最新创建版本', 'Newest version')}</dt>
            <dd>{@render edition(latest, library)}</dd>
          </div>
          <div>
            <dt>{t('可引用资料', 'Citable documents')}</dt>
            <dd class="citable">{data.citableCount ?? '—'} <small>/ {active.documentCount}</small>
              <small>{t('正文已核验 ', 'Verified ')}{active.verifiedCount}</small>
            </dd>
          </div>
          <div>
            <dt>{t('原件容量', 'Stored originals')}</dt>
            <dd>{bytes(active.assetBytes)} <small>{active.assetCount}{t(' 份', ' files')}</small></dd>
          </div>

        </dl>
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
        {#if data.publicPreview}
          {@const review = data.publicPreview}
          <details class="public-preview">
            <summary>
              <strong>{t('问答公开预览', 'Public previews in chat')}</strong>
              {#if readError || review.unavailable}
                <span>{t('审核状态暂不可用', 'Review status unavailable')}</span>
              {:else}
                <span>{t('处理中', 'Processing')} <b>{review.pending}</b></span>
                <span>{t('允许展示', 'Allowed')} <b>{review.allowed}</b></span>
                <span>{t('暂缓展示', 'Deferred')} <b>{review.retry}</b></span>
                <span>{t('禁止展示', 'Blocked')} <b>{review.denied}</b></span>
              {/if}
              <span class="policy">{t('展示规则', 'How previews work')} <i class="chevron"></i></span>
            </summary>
            {#if review.unavailable && !readError}
              <p class="quiet">{t('请检查视觉模型和本机审核记录。若旧版记录缺少撤销范围，系统会暂停画面展示。请保留现有记录，核对与资料库匹配的完整备份。',
                'Check the vision model and local review records. Previews pause if the scope of a past withdrawal cannot be verified. Keep the current records and verify a complete backup matching this library.')}</p>
            {/if}
            <p class="quiet">{t('统计范围包括官网和录入资料中的图片和页面。模型在空闲时检查完整画面和高清细节。只有全部通过且相关事实仍可引用时，用户才能在回答中查看画面。',
              'Counts cover images and pages from the official site and imported materials. While idle, the model checks each full image or page and its fine details. A preview needs all checks to pass and its evidence to remain citable.')}</p>
            <p class="quiet">{t('判断不明确或处理出错时，后台会暂缓展示并有限次重试。禁止展示的画面不会公开。已核准的文字仍可用于回答。',
              'Uncertain results and processing errors defer the preview. The service retries a limited number of times. Blocked images and pages stay hidden. Approved text can still be used in answers.')}</p>
            <p class="quiet">{t('如发现敏感画面，可在下方停用官网原件预览，或在“录入资料”中撤下对应资料。要撤销官网事实的核准，请在“待审核”中选择“已确认”。重新打开会话时会再次核验，已发到浏览器的画面无法收回。',
              'For sensitive images, disable previews of the official file below or withdraw the item in Imported materials. To revoke an official fact, select Approved under Review. Reopening a chat checks access again. Images already sent to a browser cannot be recalled.')}</p>
            {#key library.revision}
              <OfficialPreviews {t} {request} revision={library.revision} onrefresh={poll} />
            {/key}
          </details>
        {/if}
      {:else}
        <p class="unavailable quiet">{t('内置资料库暂不可用。请检查资料服务是否启动并使用内置资料库。',
          'The built-in library is unavailable. Check that a running Materials service uses this library.')}</p>
      {/if}
      <MaterialSchedule {t} {request} overview={data} {busy} onreload={settingsChanged} />
    </section>
  {:else if !readError}
    <p class="center-state" role="status">{t('正在载入…', 'Loading…')}</p>
  {/if}

  {#if data && library}
    {#if data.localChanges?.length}
      <details class="feedback warning">
        <summary>{t('检测到本地资料差异，请核对迁移记录。', 'Local changes detected. Check the migration report.')} · {data.localChanges.length}</summary>
        <ul>{#each data.localChanges as path}<li>{path}</li>{/each}</ul>
      </details>
    {/if}
    {#if data.running}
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
    {:else if data.error || completed || reportError}
      {@const warning = !!data.error || !!reportError || !!outcome && (outcome.status !== 'success' ||
        outcome.report?.complete === false || linkedIncomplete(outcome.report?.external))}
      <div class="feedback actions" class:warning class:success={!warning} role="status">
        {#if reportError}
          {libraryError(reportError, t)}
        {:else if outcome}
          {label(outcome.kind, t)} · {taskStatus(outcome, t)}
          {#if outcome.report?.complete === false && outcome.kind !== 'supplement'} · {t('主站未完成', 'Website incomplete')}{/if}
          {#if outcome.report?.external} · {linkedSummary(outcome.report.external, t)}{/if}
          {#if outcome.report?.versionName} · {outcome.report.versionName}{/if}
          {#if outcome.report?.error} · {outcome.report.error}{/if}
        {:else}
          {data.error || t('任务结束，报告已保存。', 'Task finished. Report saved.')}
        {/if}
        <button class="text-action" onclick={() => showHistory(outcome?.id)}>{t('查看更新历史', 'View history')}</button>
      </div>
    {/if}
    {#if data.coverage || data.reviewCounts || data.external}
      <div class="evidence">
        <button onclick={() => view = 'reviews'}>{t('待审核', 'Pending review')} <b>{data.reviewCounts?.pending ?? '—'}</b></button>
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
        <span class="quiet">{t('此版本仅用于浏览，问答仍使用当前服务版本。', 'Browsing this edition leaves live answers on the active version.')}</span>
      {/if}
    </div>
    {#if !selected && (view === 'browse' || view === 'versions')}
      <p class="feedback warning" role="alert">{t('所选资料版本已轮换，请重新选择。', 'The selected version has expired. Choose another version.')}</p>
    {/if}
    <div class="switcher">
      <div role="group" aria-label={t('资料库视图', 'Library view')}>
        <button aria-pressed={view === 'browse'} onclick={() => view = 'browse'}>{t('资料浏览', 'Browse')}</button>
        <button aria-pressed={view === 'coverage'} onclick={() => view = 'coverage'}>{t('覆盖情况', 'Coverage')}</button>
        <button aria-pressed={view === 'reviews'} onclick={() => view = 'reviews'}>{t('待审核', 'Review')}</button>
        <button aria-pressed={view === 'history'} onclick={() => showHistory()}>{t('更新记录', 'History')}</button>
        <button aria-pressed={view === 'versions'} onclick={() => view = 'versions'}>{t('资料版本', 'Versions')}</button>
        <button aria-pressed={view === 'knowledge'} onclick={() => view = 'knowledge'}>{t('录入资料', 'Imported materials')}</button>
      </div>
      {#if view === 'browse' || view === 'versions'}
        <MaterialDownload {t} {request} revision={library.revision} edition={selected} {latest} disabled={busy} />
      {/if}
    </div>
    {#if view === 'knowledge'}
      <MaterialKnowledge {t} {request} revision={library.revision} {active} {busy} overview={data} onrefresh={poll} />
    {:else if view === 'history'}
      {#key historyId}
        <MaterialHistory {t} {request} {data} {revision} items={library.items} initial={historyId} />
      {/key}
    {:else if view === 'coverage'}
      <MaterialCoverage {t} overview={data} crawl={data.lastCoverage} discovery={data.discovery}
        pending={data.pendingReviewCount} external={data.external} />
    {:else if view === 'reviews' && active}
      {#key active.version + '/' + library.revision + '/' + revision}
        <MaterialReviews {t} {request} {active} {busy} pending={data.reviewCounts?.pending} revision={library.revision}
          onreview={decision => run('review', decision)} />
      {/key}
    {:else if view === 'versions'}
      <MaterialVersions {t} {library} {busy} activate={confirmRollback} browse={item => {
        browse(item.version);
        view = 'browse';
      }} />
    {:else if selected}
      {#key selected.version + '/' + library.revision}
        <MaterialBrowser {t} {request} data={selected} revision={library.revision} bind:filters />
      {/key}
    {/if}
  {/if}
</div>

<dialog class="account-dialog" bind:this={dialog} aria-labelledby="rollback-title">
  <h2 id="rollback-title">{t('切换服务版本', 'Switch active version')}</h2>
  {#if target}
    <p class="impact">{t('将问答资料从', 'Switch live answers from')} {@render edition(target.from, target.snapshot)}
      {t('切换至', 'to')} {@render edition(target.to, target.snapshot)}{t('。已失效的事实仍受限制。', '. Restrictions on invalidated facts remain in place.')}</p>
    <div class="actions">
      <button onclick={() => dialog?.close()}>{t('取消', 'Cancel')}</button>
      <button class="primary" disabled={busy || !data} onclick={() => { dialog?.close(); void run('rollback'); }}>
        {t('确认切换', 'Confirm switch')}
      </button>
    </div>
  {/if}
</dialog>

<style>
  .materials { --inset: clamp(16px, 2.1vw, 26px); }
  .page-heading, .switcher { flex-wrap: wrap; }
  .materials > .feedback { margin: 14px 0; }
  ul { max-height: 15rem; overflow-y: auto; padding-left: 18px; }
  .unavailable { padding: var(--inset); }
  dl { display: grid; grid-template-columns: 1.25fr 1.25fr 1fr 1fr; margin: 0; padding: var(--inset) 0; }
  dl div { padding-inline: var(--inset); }
  dl div + div { border-left: 1px solid var(--line); }
  dt, small { font-size: 13px; color: var(--muted); font-weight: 460; }
  dd { margin: 6px 0 0; font-size: clamp(18px, 2vw, 24px); font-weight: 650; font-variant-numeric: tabular-nums; }
  dd small { display: inline-block; margin-left: 4px; }
  .citable { color: var(--green); }
  .citable small + small { display: block; margin: 4px 0 0; }
  .times { display: flex; flex-wrap: wrap; gap: 8px 24px; align-items: baseline; padding: 0 var(--inset) 16px;
    font-size: 13px; color: var(--muted); font-variant-numeric: tabular-nums; }
  .times b { color: var(--ink); font-weight: 550; white-space: nowrap; }
  .backfill { display: flex; align-items: center; flex-wrap: wrap; gap: 8px 14px; padding: 0 var(--inset) 16px; font-size: 13px; }
  .backfill span { flex: 1 1 17rem; }
  .public-preview { border-top: 1px solid var(--line); padding: 0 var(--inset) 14px; }
  .public-preview summary { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 16px;
    padding-top: 14px; font-size: 14px; font-variant-numeric: tabular-nums; }
  .public-preview summary::-webkit-details-marker { display: none; }
  .public-preview span { color: var(--muted); }
  .public-preview b { color: var(--ink); }
  .public-preview .policy { color: var(--green); margin-left: auto; font-weight: 600; }
  .public-preview .chevron { margin: 0 3px 2px 5px; }
  .public-preview[open] .chevron { transform: rotate(45deg); }
  .public-preview p { margin-top: 8px; }
  .understand { padding: 7px 12px; font-size: 14px; }
  .task-id { overflow-wrap: anywhere; }
  .evidence { display: flex; flex-wrap: wrap; gap: 2px 12px; margin: 10px 0 18px; }
  .evidence button { font-size: 13px; background: none; border-color: transparent; color: var(--muted); padding: 6px; }
  .evidence b { color: var(--green); margin-left: 5px; }
  .edition dd { font-size: 16px; margin-top: 10px; overflow-wrap: anywhere; }
  .selection, .selection label { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; font-size: 14px; }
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
  @media (max-width: 1080px) {
    dl { grid-template-columns: 1fr 1fr; row-gap: 20px; }
    dl div:nth-child(3) { border: none; }
    dd:not(.citable) small { display: block; margin: 4px 0; }
    .edition dd { font-size: 15px; }
    .switcher button { padding: 8px; }
  }
  @media (max-width: 600px) {
    dl { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px 0; }
    dl .edition { grid-column: 1 / -1; border: 0; }
    .edition dd { margin-top: 3px; }
    .selection label { width: 100%; }
    select { width: 100%; }
  }
</style>
