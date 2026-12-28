<script lang="ts">
  import { showMore } from './material-pages';
  import type { api, Localize } from './api';
  import { libraryError, type Edition, type Overview } from './materials';
  import { runtimeMessage } from './material-settings';
  import { caption, collectionCounts, entryState, filterEntries, reviewable, suffix, type Entry } from './knowledge';
  import type { ReviewScope } from './material-reviews';
  import { knowledgeStatus } from './knowledge-status.svelte';
  import KnowledgeReviews from './KnowledgeReviews.svelte';
  import KnowledgeImport from './KnowledgeImport.svelte';
  import KnowledgeEntry from './KnowledgeEntry.svelte';
  import KnowledgeJobs from './KnowledgeJobs.svelte';
  import KnowledgeDelete from './KnowledgeDelete.svelte';

  let { t, request, overview, overviewError, revision, active, busy, mode = 'knowledge', importScope, onrefresh }: {
    t: Localize; request: typeof api; overview: Overview; revision: string; active?: Edition; busy: boolean;
    mode?: 'knowledge' | 'importReviews' | 'jobs'; importScope?: ReviewScope; overviewError?: unknown; onrefresh: () => Promise<void>;
  } = $props();
  const feed = knowledgeStatus(() => request, () => revision, keepChoice);
  const status = $derived(feed.status), readError = $derived(feed.error);
  let heading = $state<HTMLHeadingElement>();
  let notice = $state(''), selected = $state(''), target = $state<string>();
  let latestBatch = $state('');
  let removal = $state.raw<{ dataset: string; entry?: Entry }>();
  let choice = $state(''), search = $state(''), filter = $state(''), limit = $state(20);
  const disabled = $derived(busy || !status || status.revision !== revision || !!readError);
  const index = $derived(status?.knowledgeIndex);
  const all = $derived(status?.entries ?? []);
  const counts = $derived(collectionCounts(all));
  const collections = $derived.by(() => {
    const names = new Set(counts.keys());
    for (const batch of status?.batches ?? []) {
      if (batch.status === 'open') names.add(batch.dataset);
    }
    return [...names];
  });
  const dataset = $derived(collections.includes(choice) ? choice : collections[0] ?? '');
  const entries = $derived(filterEntries(all, dataset, search, filter));

  function choose(name: string) {
    choice = name;
    search = filter = notice = latestBatch = '';
    limit = 20;
  }

  function keepChoice() {
    if (dataset && choice !== dataset) choice = dataset;
  }

  async function reload() {
    await Promise.all([onrefresh(), feed.refresh()]);
  }

  function submitted(action: string, batchId = '') {
    latestBatch = batchId;
    notice = caption(action, t) + ' · ' + t('已提交，请在处理任务中查看进度。', 'Submitted. Follow progress in the jobs list.');
    void reload();
  }
</script>

<div class="knowledge">
  {#if readError}
    <p class="feedback error" role="alert">{libraryError(readError, t)}
      <button class="text-action" onclick={reload}>{t('重试', 'Retry')}</button>
    </p>
  {/if}
  {#if status}
    {#if mode === 'importReviews'}
      {#if notice}<p class="feedback success" role="status">{notice}</p>{/if}
      {#if active}
        <KnowledgeReviews {t} {request} {active} {revision} {disabled} initial={importScope} origin="manual"
          open={id => selected = id} onrefresh={reload} />
      {:else}
        <p class="feedback warning" role="alert">{t('版本信息不完整，请核对资料库。', 'Incomplete version information. Check the library.')}</p>
      {/if}
    {:else if mode === 'jobs'}
        <KnowledgeJobs {disabled} {t} {request} {latestBatch} {revision} jobs={status.jobs} batches={status.batches ?? []}
          onrefresh={prior => { if (prior === latestBatch) notice = ''; return reload(); }} />
    {:else}
      <div class="split">
        <section class="collections" aria-labelledby="collections-title">
          <header>
            <h2 id="collections-title" tabindex="-1" bind:this={heading}>{t('资料集', 'Collections')}</h2>
            <button class="new" data-action="create" disabled={disabled} onclick={() => target = ''}>
              <span aria-hidden="true">+</span>{t('新建资料集', 'New collection')}
            </button>
          </header>
          {#if collections.length}
            <div class="folders">
              {#each collections as name (name)}
                <button aria-pressed={dataset === name} onclick={() => choose(name)}>
                  <svg aria-hidden="true" width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7">
                    <path d="M2 7V5a2 2 0 0 1 2-2h5l3 3h8a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2Z" />
                  </svg>
                  <span>{name}</span>
                  <small>{counts.get(name) ?? 0}</small>
                </button>
              {/each}
            </div>
            <select value={dataset} aria-label={t('按资料集筛选', 'Filter by collection')} onchange={event => choose(event.currentTarget.value)}>
              {#each collections as name (name)}<option value={name}>{name} · {counts.get(name) ?? 0}</option>{/each}
            </select>
          {/if}
        </section>
        <div class="content">
          {#if notice}
            <div class="feedback success" role="status">
              {notice}
              {#if latestBatch}
                <span>{t('批次', 'Batch')} · {latestBatch}</span>
                {#if status.batches?.some(batch => batch.id === latestBatch)}
                  <button class="text-action" onclick={() => document.getElementById('batch-' + latestBatch)?.focus()}>
                    {t('定位批次', 'Locate batch')}
                  </button>
                {/if}
              {/if}
            </div>
          {/if}
          {#if dataset}
            <header>
              <h2>{dataset}</h2>
              <div class="actions">
                <button class="danger" disabled={disabled || !counts.has(dataset)} onclick={() => removal = { dataset }}>
                  {t('删除资料集', 'Delete collection')}
                </button>
                <button class="primary" disabled={disabled || !counts.has(dataset)} onclick={() => target = dataset}>
                  <span aria-hidden="true">+</span>{t('录入资料', 'Import materials')}
                </button>
              </div>
            </header>
            <div class="filters">
              <label class="field">
                <input type="search" bind:value={search} oninput={() => limit = 20}
                  aria-label={t('搜索录入资料', 'Search imports')} placeholder={t('搜索资料名称', 'Search by name')} />
              </label>
              <select bind:value={filter} aria-label={t('按状态筛选', 'Filter by status')} onchange={() => limit = 20}>
                <option value="">{t('全部状态', 'All statuses')}</option>
                <option value="unverified">{t('待补复核', 'Awaiting verification')}</option>
                <option value="unreviewed">{t('待补原文', 'Unreviewed text')}</option>
                <option value="review">{t('待审核', 'Pending review')}</option>
                {#each ['pending', 'partial', 'ready', 'skipped', 'restricted'] as state}
                  <option value={state}>{caption(state, t)}</option>
                {/each}
              </select>
            </div>
            <div class="records">
              <div class="head">
                <span>{t('资料名称', 'Name')} · {entries.length}</span>
                <span>{t('状态', 'Status')}</span>
                <span>{t('操作', 'Actions')}</span>
              </div>
              {#each entries.slice(0, limit) as entry (entry.id)}
                {@const state = entryState(entry)}
                <article>
                  <div class="filename">
                    <small aria-hidden="true">{entry.name.startsWith('https://') ? 'URL' : suffix(entry.name).slice(1).toUpperCase()}</small>
                    <span data-page-start tabindex="-1">{entry.name}</span>
                  </div>
                  <div>
                    <span class="status" class:failed={entry.restricted} class:running={state === 'ready'}>
                      <span></span>{caption(state, t)}
                    </span>
                    {#if entry.skipped?.length}
                      <small class="coverage">{t('已理解', 'Analyzed')} {entry.fragments} · {t('跳过', 'Skipped')} {entry.skipped.length}</small>
                    {/if}
                    {#if entry.unreviewedTextCount}<b>{t('待补原文', 'Unreviewed text')} {entry.unreviewedTextCount}</b>{/if}
                    {#if entry.unverifiedCount}<b>{t('待补复核，不能核准', 'Verification missing, approval unavailable')} {entry.unverifiedCount}</b>{/if}
                    {#if reviewable(entry)}<b>{t('待审核', 'Pending review')} {reviewable(entry)}</b>{/if}
                  </div>
                  <div class="actions">
                    <button class="text-action" aria-haspopup="dialog" aria-label={t('查看', 'View') + ' ' + entry.name}
                      onclick={() => selected = entry.id}>{t('查看', 'View')}</button>
                    <button class="text-action danger" disabled={disabled} aria-label={t('删除', 'Delete') + ' ' + entry.name}
                      onclick={() => removal = { dataset, entry }}>{t('删除', 'Delete')}</button>
                  </div>
                </article>
              {:else}
                <p class="empty" role="status">{counts.has(dataset) ? t('没有符合条件的录入资料。', 'No matching imports.') :
                  t('首批资料尚未发布，请查看处理任务。', 'The first import is pending. Check the jobs below.')}</p>
              {/each}
              {#if entries.length > limit}
                <button class="text-action" onclick={event => showMore(event.currentTarget, () => limit += 20)}>{t('查看更多', 'Show more')} · {limit} / {entries.length}</button>
              {/if}
            </div>
          {:else}
            <p class="empty">{t('暂无已发布的资料集。选择「新建资料集」开始录入。', 'No published collections yet. Choose New collection to start an import.')}</p>
          {/if}
          <KnowledgeJobs {disabled} {t} {request} {latestBatch} {revision} jobs={status.jobs} batches={status.batches ?? []}
            onrefresh={prior => { if (prior === latestBatch) notice = ''; return reload(); }} />
          <footer>
            <p class="quiet">
              {#if overview.hybridStatus === 'disabled'}
                {t('混合检索已关闭，可直接查询已发布资料。', 'Hybrid search is off. Direct search remains available.')}
              {:else if index && index.revision === status.revision}
                {t('文本索引', 'Text index')} {index.textDone} / {index.textTotal} ·
                {t('图像索引', 'Image index')} {index.imageDone} / {index.imageTotal}
                {#if index.reason} · {runtimeMessage(index.reason, t)}{/if}
              {:else}
                {runtimeMessage(overview.embeddingReason, t) || t('已发布内容可直接查询，向量索引就绪后可按语义检索。', 'Published material is directly searchable. Semantic search is available once indexing finishes.')}
              {/if}
            </p>
            <button class="text-action" onclick={reload}>{t('刷新', 'Refresh')}</button>
          </footer>
        </div>
      </div>
    {/if}
    {#if target !== undefined}
      <KnowledgeImport {t} {request} entries={all} revision={status.revision} {disabled} {target}
        readError={readError || overviewError} onretry={reload}
        oncancel={() => target = undefined} oncommit={(name, id) => { target = undefined; choose(name); submitted('import', id); }} />
    {/if}
    {#if selected}
      <KnowledgeEntry {t} {request} id={selected} waiting={status.jobs.some(job => job.summaryWait?.entryId === selected)} {revision} {active} {disabled}
        onclose={() => selected = ''} onsubmit={submitted} />
    {/if}
    {#if removal}
      <KnowledgeDelete {t} {request} {...removal} {revision} {disabled} onclose={deleted => {
        removal = undefined;
        if (deleted) {
          latestBatch = '';
          heading?.focus();
          notice = t('已从当前服务版本删除。', 'Deleted from the active version.');
          void reload();
        }
      }} />
    {/if}
  {:else if !readError}
    <p class="center-state" role="status">{t('正在载入…', 'Loading…')}</p>
  {/if}
</div>

<style>
  .knowledge { font-size: 14px; overflow-wrap: anywhere; container-type: inline-size; }
  .split { display: grid; grid-template-columns: clamp(230px, 24%, 290px) minmax(0, 1fr); gap: var(--inset); }
  .collections { border-right: 1px solid var(--line); padding-right: 16px; min-width: 0; }
  .collections select { display: none; }
  header, footer { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px; }
  .new { color: var(--green); background: none; border: none; padding-inline: 4px; }
  button > span[aria-hidden] { font-size: 18px; margin-right: 5px; line-height: 1; vertical-align: -1px; }
  .folders { display: grid; gap: 3px; grid-template-columns: minmax(0, 1fr); margin-top: 14px; }
  .folders button { display: flex; gap: 10px; text-align: left; padding: 12px; align-items: center; border: none;
    background: transparent; font-weight: 500; }
  .folders button[aria-pressed=true] { background: #e2f2e7; color: var(--green); font-weight: 670; }
  .folders small { margin-left: auto; font-size: 13px; font-variant-numeric: tabular-nums; }
  .folders svg { flex: none; }
  .content { display: grid; grid-template-columns: minmax(0, 1fr); gap: 16px; align-content: start; }
  .content h2 { font-size: 23px; }
  .danger { color: #ab332d; border-color: #d99692; }
  .danger:hover:not(:disabled) { background: #fff4f2; border-color: #ab332d; }
  .filters { display: flex; gap: 10px; flex-wrap: wrap; }
  .field { flex: 0 1 330px; min-width: 0; }
  .records { border: 1px solid var(--line); border-radius: 9px; margin-bottom: 8px; }
  .head, article { display: grid; align-items: center; gap: 10px;
    grid-template-columns: minmax(0, 1fr) minmax(118px, 23%) 130px; padding: 9px 16px; }
  .head { background: #edf3ef; border-radius: 9px 9px 0 0; font-weight: 600; }
  .head span:last-child { text-align: center; }
  .filename { display: flex; align-items: center; gap: 10px; }
  .filename small { flex: none; min-width: 36px; text-align: center; padding: 5px 3px; font-size: 10px; font-weight: 700;
    color: var(--green); border: 1px solid #bcd8c5; border-radius: 5px; }
  article { border-top: 1px solid var(--line); }
  article .actions { justify-content: center; gap: 0; }
  article button { padding: 7px 10px; font-size: 14px; }
  .status { white-space: normal; }
  .status.running { background: #e7f7e9; border-radius: 99px; padding: 4px 9px; }
  .coverage { display: block; color: var(--muted); margin-top: 4px; }
  b { display: block; color: #944117; font-size: 13px; }
  footer { border-top: 1px solid var(--line); padding-top: 10px; }
  footer p { flex: 1 1 12rem; }
  @container (max-width: 760px) {
    .split { grid-template-columns: minmax(0, 1fr); }
    .collections { border-right: none; padding-right: 0; }
    .collections select { display: block; width: 100%; margin-top: 8px; }
    .folders { display: none; }
  }
  @container (max-width: 550px) {
    .field, .filters select { flex: 1 1 100%; }
    .head { display: none; }
    article { grid-template-columns: minmax(0, 1fr) auto; padding-inline: 10px; }
    article:first-of-type { border-top: none; }
    .filename { grid-column: 1 / -1; }
  }
</style>
