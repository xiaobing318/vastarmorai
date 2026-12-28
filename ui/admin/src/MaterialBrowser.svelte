<script lang="ts">
  import { ApiError, type api, type Localize } from './api';
  import { bytes, label, libraryError, readMaterial, root, sections, timestamp, type MaterialDetail, type MaterialList,
    type MaterialRow, type Edition, type Filters } from './materials';
  import MaterialDownload from './MaterialDownload.svelte';
  import MaterialUnderstanding from './MaterialUnderstanding.svelte';
  import MaterialProcessing from './MaterialProcessing.svelte';
  import { locationLabel, caption, gapAction, gapReason, gapCount, rangeLabel, type EntryDetail } from './knowledge';

  let { t, request, data, revision, origin = 'official', filters = $bindable(), query = $bindable() }: {
    t: Localize; request: typeof api; data: Edition; revision: string; origin?: 'official' | 'manual'; filters: Filters;
    query: Pick<Filters, 'q' | 'source'>;
  } = $props();
  const statuses = ['citable', 'restricted', 'body_verified', 'changed_unverified', 'metadata_unchanged',
    'metadata_only', 'partial', 'unavailable', 'conflict'];
  const importStatuses = ['citable', 'unverified', 'restricted'];
  function citationLabel(status: string) {
    if (status === 'restricted') return caption(status, t);
    return status === 'citable' ? label(status, t) : t('暂不可引用', 'Not yet citable');
  }
  let page = $state(1);
  let list = $state.raw<MaterialList | null>(null), listError = $state<unknown>(null);
  let selected = $state(''), dialog = $state<HTMLDialogElement>();
  let detail = $state.raw<MaterialDetail | null>(null), detailError = $state<unknown>(null);
  let composing = $state(false);
  let metadataOpen = $state(false), retry = $state(0);
  const version = $derived(String(data.version));
  const pages = $derived(list ? Math.ceil(list.total / list.pageSize) : 0);

  // The status poll replaces the overview object. Reload only on a material change.
  $effect(() => {
    void retry;
    const controller = new AbortController(), { signal } = controller;
    const params = new URLSearchParams({ version, revision, ...filters, origin, page: String(page), pageSize: '20' });
    listError = null;
    list = null;
    readMaterial<MaterialList>(request, root + '/documents?' + params, signal)
      .then(result => {
        if (signal.aborted) return;
        if (result.page > 1 && !result.items.length) page = 1;
        else list = result;
      })
      .catch(e => { if (!signal.aborted) listError = e; });
    return () => controller.abort();
  });

  $effect(() => {
    if (!selected) return;
    void retry;
    const controller = new AbortController(), { signal } = controller;
    detail = null;
    detailError = null;
    metadataOpen = false;
    const params = new URLSearchParams({ version, revision, path: selected });
    readMaterial<MaterialDetail>(request, root + '/document?' + params, signal)
      .then(result => {
        if (signal.aborted) return;
        if (result.path !== selected) throw new ApiError(409, 'materials_entry_mismatch', '');
        detail = result;
      })
      .catch(e => { if (!signal.aborted) detailError = e; });
    return () => controller.abort();
  });

  function filter(changes: Partial<Filters> = {}) {
    page = 1;
    filters = { ...filters, q: query.q.trim(), source: query.source.trim(), ...changes };
  }
  function open(path: string) {
    selected = path;
    dialog?.showModal();
    if (dialog) dialog.scrollTop = 0;
  }
</script>

{#snippet verification(item: MaterialRow)}
  {#if item.section === 'Knowledge'}
    <span class="status" class:failed={item.restricted} class:running={item.citable && !item.restricted}>
      <span></span>{citationLabel(item.restricted ? 'restricted' : item.citable ? 'citable' : 'unverified')}
    </span>
  {:else}
    <span class="status" class:failed={item.restricted || !!item.warning}
      class:running={!item.restricted && !item.warning && item.citable === true}>
      <span></span>{label(item.sourceStatus, t)}
    </span>
    {#if item.conflict}<small class="problem">{t('来源冲突', 'Source conflict')}</small>{/if}
    {#if item.partial}<small class="problem">{label('partial', t)}</small>{/if}
    {#if item.metadataOnly}<small>{label('metadata_only', t)}</small>
    {:else if item.restricted || item.citable === false}<small class="problem">{label('restricted', t)}</small>
    {:else if item.citable}<small class="eligible">{label('citable', t)}</small>{/if}
  {/if}
  {#if item.warning}<small>{item.warning}</small>{/if}
{/snippet}

<section class="panel catalog" aria-label={t('资料浏览', 'Browse materials')}>
  <form class="panel-title" role="search" onsubmit={(event) => { event.preventDefault(); if (!composing) filter(); }}>
    <select aria-label={t('资料分类', 'Category')} value={filters.section}
      disabled={origin === 'manual'} onchange={event => filter({section: event.currentTarget.value})}>
      {#if origin === 'manual'}
        <option value="Knowledge">{label('Knowledge', t)} · {data.sections.Knowledge ?? 0}</option>
      {:else}
        <option value="">{t('全部分类', 'All categories')} · {data.documentCount - (data.sections.Knowledge ?? 0)}</option>
        {#each sections.filter(key => key !== 'Knowledge') as category}
          <option value={category}>{label(category, t)} · {data.sections[category] ?? 0}</option>
        {/each}
      {/if}
    </select>
    <select aria-label={origin === 'manual' ? t('引用状态', 'Citation status') : t('核验与引用状态', 'Verification and citation')} value={filters.status}
      onchange={event => filter({status: event.currentTarget.value})}>
      <option value="">{t('全部状态', 'All statuses')}</option>
      {#each origin === 'manual' ? importStatuses : statuses as status}
        <option value={status}>{origin === 'manual' ? citationLabel(status) : label(status, t)}</option>
      {/each}
    </select>
    <div class="field">
      <input type="search" maxlength="512"
        oncompositionstart={() => composing = true} oncompositionend={() => composing = false} bind:value={query.q} aria-label={t('搜索资料', 'Search materials')}
        placeholder={origin === 'manual' ? t('搜索文件名或正文', 'Search filenames or text') : t('搜索标题或正文', 'Search titles or text')}
        oninput={event => { if (!composing && !event.currentTarget.value) filter({q: ''}); }} />
    </div>
    <div class="field">
      <input type="search" maxlength="512"
        oncompositionstart={() => composing = true} oncompositionend={() => composing = false} bind:value={query.source}
        aria-label={origin === 'manual' ? t('筛选资料集', 'Filter by collection') : t('筛选来源', 'Filter by source')}
        placeholder={origin === 'manual' ? t('资料集名称', 'Collection name') : t('来源网址', 'Source URL')}
        oninput={event => { if (!composing && !event.currentTarget.value) filter({source: ''}); }} />
    </div>
    <button>{t('搜索', 'Search')}</button>
  </form>
  {#if listError}
    <p class="feedback error" role="alert">
      {libraryError(listError, t)} <button class="text-action" onclick={() => retry++}>{t('重试', 'Retry')}</button>
    </p>
  {:else if !list}
    <p class="center-state" role="status">{t('正在载入…', 'Loading…')}</p>
  {:else if !list.items.length}
    <p class="empty" role="status">{t('没有符合条件的资料。', 'No matching documents.')}</p>
  {:else}
    <table class:imports={origin === 'manual'}>
      <thead><tr>
        <th>{t('资料标题与来源', 'Title and source')}</th>
        {#if origin === 'manual'}
          <th>{t('处理状态', 'Analysis')}</th>
          <th>{t('引用状态', 'Citation status')}</th>
        {:else}
          <th>{t('分类', 'Category')}</th>
          <th>{t('核验状态', 'Verification')}</th>
          <th>{t('核验日期', 'Verified on')}</th>
        {/if}
      </tr></thead>
      <tbody>
        {#each list.items as row (row.path)}
          <tr>
            <th scope="row">
              <button class="instance-toggle" aria-haspopup="dialog" onclick={() => open(row.path)}>
                <span class="chevron"></span>{row.title}
              </button>
              {#if origin === 'manual'}
                {#if row.dataset}<small class="url">{row.dataset}</small>{/if}
              {:else if row.sourceUrl}
                <small class="url" title={row.sourceUrl}>{row.sourceUrl}</small>
              {/if}
            </th>
            <td>{origin === 'manual' ? caption(row.analysisState ?? '—', t) : label(row.section, t)}</td>
            <td>{@render verification(row)}</td>
            {#if origin !== 'manual'}<td>{timestamp(row.verifiedAt)}</td>{/if}
          </tr>
        {/each}
      </tbody>
    </table>
    <footer>
      <span class="quiet">{list.total} {t('条资料', list.total === 1 ? 'document' : 'documents')}</span>
      <div class="actions compact">
        <button disabled={page === 1} onclick={() => page--}>{t('上一页', 'Previous')}</button>
        <span aria-live="polite">{page} / {pages}</span>
        <button disabled={page >= pages} onclick={() => page++}>{t('下一页', 'Next')}</button>
      </div>
    </footer>
  {/if}
</section>

<dialog class="account-dialog" aria-labelledby="material-title" bind:this={dialog} onclose={() => {
  selected = '';
  detail = null;
  detailError = null;
}}>
  <header>
    <h2 id="material-title">{detail?.title || t('资料详情', 'Document')}</h2>
    <button onclick={() => dialog?.close()}>{t('关闭', 'Close')}</button>
  </header>
  {#if detailError}
    <p class="feedback error" role="alert">{libraryError(detailError, t)}</p>
  {:else if detail}
    {@const manual = detail.section === 'Knowledge' ? detail.source.knowledge as EntryDetail : undefined}
    <article>
      <div class="actions">
        {label(detail.section, t)} · {@render verification(detail)}
        {#if manual}
          {caption(manual.state ?? '—', t)}
        {:else}
          {t('核验日期', 'Verified on')} {timestamp(detail.verifiedAt)}
        {/if}
      </div>
      {#if manual}
        <p class="quiet">{t('资料集', 'Collection')} · {manual.dataset}</p>
        {#if manual.fragments}
          <MaterialProcessing {t} item={manual} />
          {#if gapCount(manual.fragments)}
            <details>
              <summary>{t('待补原文', 'Unreviewed text')}</summary>
              <p>{gapReason(t)}</p>
              <p>{gapAction('manual', t)}</p>
              {#each manual.fragments as part, i}
                {#each part.unreviewedText ?? [] as [start, end]}
                  <p>{i + 1} · {locationLabel(part, t)} · {rangeLabel(start, end, t)}</p>
                {/each}
              {/each}
            </details>
          {/if}
        {/if}
        {#if manual.overview}
          <h3>{t('全文理解', 'Document analysis')}</h3>
          <pre>{manual.overview}</pre>
        {/if}
      {:else}
        <p class="quiet">{t('官方来源', 'Source')} <span class="source">{detail.sourceUrl}</span></p>
        <p class="quiet">
          {t('原始网页', 'Source HTML')} ·
          {detail.htmlArchive === 'stored' ? t('已存档', 'Archived')
            : detail.htmlArchive === 'digest' ? t('仅保存摘要', 'Digest only') : t('无存档', 'Not archived')}
          {#if detail.identityReview} · {t('资料身份待核验', 'Identity pending verification')}{/if}
        </p>
      {/if}
      {#if detail.metadataOnly}
        <p class="feedback warning">{t('此条仅含元数据，不能据此推断视频内容。', 'This entry only contains metadata. It cannot support claims about video content.')}</p>
      {:else if manual && !detail.restricted && !detail.citable}
        <p class="quiet">{t('此版本没有可用于问答的核准内容，原件可供核对。', 'This version has no approved evidence for answers. You can still inspect the original.')}</p>
      {:else if detail.restricted || detail.citable === false}
        <p class="feedback warning">{t('此资料已限制检索。以下存档仅供核对。', 'This item is restricted. Its archive is shown for review only.')} {detail.restriction}</p>
      {/if}
      <details>
        <summary>{manual ? t('原件与配图', 'Original and images') : t('官网原件与附件', 'Official originals and attachments')} · {detail.assets.length}</summary>
        {#each detail.assets as asset, i (i + asset.sha256)}
          <div class="asset">
            <div>
              <div class="source">{manual ? (i ? manual.relatedDigests?.[i - 1]?.name : manual.name) : asset.url}</div>
              <small>{asset.mime} · {bytes(asset.size)}</small>
              <small class="mono">SHA-256 {asset.sha256}</small>
            </div>
            <MaterialDownload {t} {request} {revision} edition={data} sha256={asset.sha256} />
          </div>
        {:else}
          <p class="quiet">{t('暂无归档原件。', 'No originals stored.')}</p>
        {/each}
      </details>
      {#if detail.section !== 'Knowledge' && !detail.metadataOnly}
        <MaterialUnderstanding {t} {request} {detail} {revision} edition={data} />
      {/if}
      <details bind:open={metadataOpen}>
        <summary>{t('来源与核验记录', 'Provenance and verification')}</summary>
        {#if metadataOpen}
          <pre>{JSON.stringify({ identity: detail.identity, path: detail.path, metadata: detail.metadata, source: detail.source }, null, 2)}</pre>
        {/if}
      </details>
      <h3>{t('资料正文', 'Full text')}</h3>
      <pre>{detail.body || t('暂无正文。', 'No body available.')}</pre>
    </article>
  {:else}
    <p class="center-state" role="status">{t('正在载入…', 'Loading…')}</p>
  {/if}
</dialog>

<style>
  form { display: grid; grid-template-columns: auto auto minmax(0, 1fr) minmax(0, 1fr) auto; align-items: stretch; gap: 10px; font-size: 14px; }
  .field { min-width: 0; }
  .field input { height: 100%; }
  .catalog { overflow: hidden; }
  table { table-layout: fixed; }
  th:first-child { padding-left: var(--inset); width: 49%; }
  th:nth-child(2) { width: 15%; }
  th:last-child { width: 16%; }
  .imports th:is(:nth-child(2), :last-child) { width: 25%; }
  .imports td:last-child { white-space: normal; }
  td:last-child { font-variant-numeric: tabular-nums; white-space: nowrap; }
  th, td { padding: 12px; overflow-wrap: anywhere; }
  tbody tr:hover { background: #f7faf7; }
  .instance-toggle { color: var(--green); }
  small { display: block; color: var(--muted); margin-top: 3px; }
  .problem { color: #944117; }
  .eligible { color: var(--green); }
  .url { text-overflow: ellipsis; overflow: hidden; white-space: nowrap; font-weight: 450; margin-left: 18px; }
  footer, header, .asset { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
  footer { flex-wrap: wrap; font-size: 14px; padding: 16px var(--inset); border-top: 1px solid var(--line); }
  dialog { width: min(880px, calc(100% - 24px)); max-height: 88vh; padding: 0; overflow-wrap: anywhere; }
  header, article { padding: 18px var(--inset); }
  header { position: sticky; top: 0; background: #fff; border-bottom: 1px solid var(--line); z-index: 1; }
  header button { flex: none; font-size: 14px; }
  article { font-size: 14px; line-height: 1.7; }
  .source { color: var(--green); user-select: all; }
  details, h3 { margin-top: 15px; }
  details { border-top: 1px solid var(--line); padding-top: 12px; }
  summary { color: var(--green); font-weight: 620; }
  pre { margin: 12px 0 0; font: inherit; white-space: pre-wrap; }
  details pre { max-height: 35vh; overflow-y: auto; }
  .asset { margin-top: 10px; background: #f7faf7; padding: 12px; border-radius: 6px; }
  @media (max-width: 1060px) {
    form { grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) auto; }
    form button { grid-column: 3; grid-row: 1 / 3; }
    thead { position: absolute; width: 1px; height: 1px; clip-path: inset(100%); }
    tbody tr { display: flex; align-items: baseline; flex-wrap: wrap; gap: 6px 16px; padding: 16px; }
    tbody tr + tr { border-top: 1px solid var(--line); }
    tbody tr :is(th:first-child, td) { border: 0; padding: 0; font-size: 13px; color: var(--muted); }
    tbody tr th:first-child { width: 100%; }
    .asset { align-items: start; flex-direction: column; }
  }
  @media (max-width: 560px) {
    form { grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); }
    form button { grid-column: 1 / -1; grid-row: auto; }
  }
  @media (max-width: 480px) {
    form { grid-template-columns: minmax(0, 1fr); }
  }
</style>
