<script lang="ts">
  import { onMount } from 'svelte';
  import { knowledgeRoot as root, type api, type Localize } from './api';
  import { libraryError, type Edition, type Overview } from './materials';
  import { caption, jobControls, type KnowledgeStatus, type Job } from './knowledge';
  import KnowledgeImport from './KnowledgeImport.svelte';
  import KnowledgeEntry from './KnowledgeEntry.svelte';

  let { t, request, overview, revision, active, busy, onrefresh }: {
    t: Localize; request: typeof api; overview: Overview; revision: string; active?: Edition; busy: boolean;
    onrefresh: () => Promise<void>;
  } = $props();
  const controller = new AbortController(), { signal } = controller;
  let status = $state.raw<KnowledgeStatus>();
  let readError = $state<unknown>(null), writeError = $state<unknown>(null);
  let notice = $state(''), updating = $state(''), selected = $state('');
  let dataset = $state(''), search = $state(''), pendingOnly = $state(false), limit = $state(20);
  let cancellation = $state.raw<Job>(), confirm: HTMLDialogElement;
  let sequence = 0, polling = false;
  const stale = $derived(!status || status.revision !== revision || !!readError);
  const index = $derived(status?.knowledgeIndex);
  const all = $derived(status?.entries ?? []);
  const collections = $derived([...new Set(all.map(entry => entry.dataset))]);
  const needle = $derived(search.trim().toLowerCase());
  const entries = $derived(all.filter(entry => (!dataset || entry.dataset === dataset)
    && (!pendingOnly || entry.pending > 0) && [entry.dataset, entry.name].some(value => value.toLowerCase().includes(needle))));
  const jobs = $derived(status?.jobs ?? []);
  const open = $derived(jobs.filter(job => jobControls(job.status).length));
  const finished = $derived(jobs.filter(job => !jobControls(job.status).length));

  async function refresh() {
    const nonce = ++sequence;
    polling = true;
    try {
      const next = await request<KnowledgeStatus>(root + '/status', 'GET', undefined, signal);
      if (!signal.aborted && nonce === sequence) {
        status = next;
        readError = null;
        if (cancellation && !next.jobs.some(job => job.id === cancellation?.id && jobControls(job.status).includes('cancel'))) {
          confirm.close();
        }
      }
    } catch (e) {
      if (!signal.aborted && nonce === sequence) readError = e;
    } finally {
      if (nonce === sequence) polling = false;
    }
  }

  $effect(() => {
    void revision;
    void refresh();
  });
  onMount(() => {
    function poll() {
      if (!document.hidden && !polling && !updating) void refresh();
    }
    const timer = window.setInterval(poll, 5000);
    document.addEventListener('visibilitychange', poll);
    return () => {
      controller.abort();
      document.removeEventListener('visibilitychange', poll);
      window.clearInterval(timer);
    };
  });

  function submitted(action: string) {
    notice = caption(action, t) + ' · ' + t('已提交，请在处理任务中查看进度。', 'Submitted. Follow progress in the jobs list.');
    writeError = null;
    void onrefresh();
    void refresh();
  }

  async function control(id: string, action: string) {
    if (updating) return;
    if (action === 'cancel') confirm.close();
    updating = id;
    writeError = null;
    notice = '';
    try {
      await request(root + '/control', 'POST', { id, action }, signal);
    } catch (e) {
      if (!signal.aborted) writeError = e;
    } finally {
      if (!signal.aborted) await refresh();
      updating = '';
    }
  }
</script>

{#snippet row(job: Job)}
  <article>
    <div>
      <strong>{job.dataset}</strong> · {caption(job.action, t)}
      <div class="progress">
        <span class="status" class:running={job.status === 'running' || job.status === 'completed'}
          class:failed={job.status === 'failed'}><span></span>{caption(job.status, t)}</span>
        {#if job.total}
          <progress max={job.total} value={job.done} aria-label={job.dataset + ' · ' + caption(job.action, t)}></progress>
          {job.done} / {job.total}
        {/if}
      </div>
      {#if job.message}<p class="quiet">{job.message}</p>{/if}
    </div>
    <div class="actions">
      {#each jobControls(job.status) as action}
        <button disabled={!!updating} onclick={() => {
          if (action === 'cancel') {
            cancellation = job;
            confirm.showModal();
          } else void control(job.id, action);
        }}>{caption(action, t)}</button>
      {/each}
    </div>
  </article>
{/snippet}

<div class="knowledge">
  {#if readError}
    <p class="feedback error" role="alert">{libraryError(readError, t)}
      <button class="text-action" onclick={refresh}>{t('重试', 'Retry')}</button>
    </p>
  {/if}
  {#if writeError}
    <p class="feedback error" role="alert">{libraryError(writeError, t)}</p>
  {/if}
  {#if status}
    <KnowledgeImport {t} {request} entries={all} revision={status.revision} disabled={busy || stale}
      oncommit={name => { submitted('import'); dataset = name; search = ''; pendingOnly = false; limit = 20; }} />
    {#if notice}<p class="feedback success" role="status">{notice}</p>{/if}
    <section class="panel" aria-labelledby="job-title">
      <header class="panel-title">
        <div>
          <h2 id="job-title">{t('处理任务', 'Processing jobs')} · {open.length}</h2>
          <p class="quiet">
            {#if overview.hybridStatus === 'disabled'}
              {t('混合检索已关闭，可直接查询已发布资料。', 'Hybrid search is off. Direct search remains available.')}
            {:else if index && index.revision === status.revision}
              {t('文本索引', 'Text index')} {index.textDone} / {index.textTotal} ·
              {t('图像索引', 'Image index')} {index.imageDone} / {index.imageTotal}
              {#if index.reason} · {index.reason}{/if}
            {:else}
              {overview.embeddingReason || t('已发布内容可直接查询，向量索引就绪后可按语义检索。', 'Published material is directly searchable. Semantic search is available once indexing finishes.')}
            {/if}
          </p>
        </div>
        <button onclick={refresh} disabled={!!updating}>{t('刷新', 'Refresh')}</button>
      </header>
      {#each open as job (job.id)}{@render row(job)}{/each}
      {#if finished.length}
        <details>
          <summary>{t('已结束的任务', 'Finished jobs')} · {finished.length}</summary>
          {#each finished as job (job.id)}{@render row(job)}{/each}
        </details>
      {/if}
    </section>
    <section class="panel" aria-labelledby="entries-title">
      <header class="panel-title">
        <h2 id="entries-title">{t('后台录入资料', 'Imported materials')} · {entries.length}</h2>
        <div class="filters">
          <select bind:value={dataset} aria-label={t('按资料集筛选', 'Filter by collection')} onchange={() => limit = 20}>
            <option value="">{t('全部资料集', 'All collections')}</option>
            {#each collections as name}<option value={name}>{name}</option>{/each}
            {#if dataset && !collections.includes(dataset)}<option value={dataset}>{dataset}</option>{/if}
          </select>
          <label class="field">
            <input type="search" bind:value={search} oninput={() => limit = 20}
              aria-label={t('搜索录入资料', 'Search imports')} placeholder={t('搜索文件名或资料集', 'Search by name or collection')} />
          </label>
          <label><input type="checkbox" bind:checked={pendingOnly} onchange={() => limit = 20} />
            {t('仅待审核', 'Pending review only')}</label>
        </div>
      </header>
      {#each entries.slice(0, limit) as entry (entry.id)}
        <article>
          <div>
            <button class="instance-toggle" aria-haspopup="dialog" onclick={() => selected = entry.id}>
              <span class="chevron"></span>{entry.name}
            </button>
            <p class="quiet">{entry.dataset} · {entry.fragments} {t('个片段', 'segments')}</p>
          </div>
          <div class="actions">
            {#if entry.pending}<b>{t('待审核', 'Pending review')} {entry.pending}</b>{/if}
            <span class="status" class:failed={entry.restricted} class:running={!entry.restricted && entry.state === 'ready'}>
              <span></span>
              {entry.restricted ? t('已受限', 'Restricted') : caption(entry.state || (entry.model ? 'ready' : 'pending'), t)}
            </span>
          </div>
        </article>
      {:else}
        <p class="empty" role="status">{t('当前没有符合条件的录入资料。', 'No matching imports.')}</p>
      {/each}
      {#if entries.length > limit}
        <button class="text-action" onclick={() => limit += 20}>{t('查看更多', 'Show more')} · {limit} / {entries.length}</button>
      {/if}
    </section>
    <p class="quiet">{t('备份与回退会同时涉及官网和录入资料。离线副本无法接收导出后的更正或撤销。', 'Backups and rollbacks cover both official and imported material. Offline copies cannot receive later corrections or withdrawals.')}</p>
  {:else if !readError}
    <p class="center-state" role="status">{t('正在载入…', 'Loading…')}</p>
  {/if}
  {#if selected}
    <KnowledgeEntry {t} {request} id={selected} {revision} {active} disabled={busy || stale}
      onclose={() => selected = ''} onsubmit={submitted} />
  {/if}
</div>

<dialog class="account-dialog" bind:this={confirm} aria-labelledby="cancel-job" onclose={() => cancellation = undefined}>
  <h2 id="cancel-job">{t('取消任务', 'Cancel job')}</h2>
  {#if cancellation}
    <p class="impact">{cancellation.dataset} · {caption(cancellation.action, t)}</p>
    <p class="quiet">{t('任务尚未发布的处理进度将被丢弃。', 'Unpublished work for this job will be discarded.')}</p>
    <div class="actions">
      <button onclick={() => confirm.close()}>{t('保留任务', 'Keep job')}</button>
      <button class="primary" disabled={!!updating} onclick={() => cancellation && control(cancellation.id, 'cancel')}>
        {t('确认取消', 'Confirm cancellation')}
      </button>
    </div>
  {/if}
</dialog>

<style>
  .knowledge { display: grid; grid-template-columns: minmax(0, 1fr); gap: 14px; font-size: 14px; }
  .knowledge, dialog { overflow-wrap: anywhere; }
  .feedback { margin: 0; }
  article, header { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
  article, summary { padding: 12px var(--inset); }
  article + article, details, details article { border-top: 1px solid var(--line); }
  article > div, header > div, label { min-width: 0; }
  .filters, .progress { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .progress { margin: 6px 0; font-variant-numeric: tabular-nums; }
  select, button { max-width: 100%; }
  input, progress { accent-color: var(--green); }
  progress { max-width: 100%; }
  .instance-toggle, summary { color: var(--green); }
  b { color: #944117; }
  .text-action { margin: 8px var(--inset); }
  @media (max-width: 600px) {
    .field, .filters, select { width: 100%; }
  }
</style>
