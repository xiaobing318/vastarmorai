<script lang="ts">
  import { type api, type Localize } from './api';
  import { bytes, label, libraryError, root, sections, timestamp, type MaterialDetail, type MaterialList,
    type MaterialRow, type Edition } from './materials';
  import MaterialDownload from './MaterialDownload.svelte';

  let { t, request, data, revision }: {
    t: Localize; request: typeof api; data: Edition; revision: string;
  } = $props();
  let section = $state(''), search = $state(''), query = $state(''), page = $state(1);
  let list = $state.raw<MaterialList | null>(null), listError = $state<unknown>(null);
  let selected = $state(''), dialog = $state<HTMLDialogElement>();
  let detail = $state.raw<MaterialDetail | null>(null), detailError = $state<unknown>(null);
  let metadataOpen = $state(false), retry = $state(0);
  const version = $derived(String(data.version));
  const pages = $derived(list ? Math.ceil(list.total / list.pageSize) : 0);

  // The status poll replaces the overview object. Reload only on a material change.
  $effect(() => {
    void retry;
    const controller = new AbortController(), { signal } = controller;
    const params = new URLSearchParams({ version, revision, section, q: query, page: String(page), pageSize: '20' });
    listError = null;
    list = null;
    request<MaterialList>(root + '/documents?' + params, 'GET', undefined, signal)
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
    request<MaterialDetail>(root + '/document?' + params, 'GET', undefined, signal)
      .then(result => { if (!signal.aborted) detail = result; })
      .catch(e => { if (!signal.aborted) detailError = e; });
    return () => controller.abort();
  });

  function filter() {
    page = 1;
    query = search.trim();
  }
  function open(path: string) {
    selected = path;
    dialog?.showModal();
    if (dialog) dialog.scrollTop = 0;
  }
</script>

{#snippet verification(item: MaterialRow)}
  <span class="status" class:failed={item.restricted || !!item.warning}
    class:running={!item.restricted && !item.warning && item.sourceStatus === 'body_verified'}>
    <span></span>{label(item.restricted ? 'restricted' : item.sourceStatus, t)}
  </span>
  {#if item.warning}<small>{item.warning}</small>{/if}
{/snippet}

<section class="panel catalog" aria-label={t('资料浏览', 'Browse materials')}>
  <form class="panel-title" role="search" onsubmit={(event) => { event.preventDefault(); filter(); }}>
    <select aria-label={t('资料分类', 'Category')} value={section} onchange={event => {
      section = event.currentTarget.value;
      filter();
    }}>
      <option value="">{t('全部分类', 'All categories')} · {data.documentCount}</option>
      {#each sections as category}
        <option value={category}>{label(category, t)} · {data.sections[category] ?? 0}</option>
      {/each}
    </select>
    <div class="field">
      <input type="search" maxlength="512" bind:value={search} aria-label={t('搜索资料', 'Search materials')}
        placeholder={t('搜索标题或正文', 'Search titles or text')}
        oninput={event => { if (!event.currentTarget.value) { page = 1; query = ''; } }} />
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
    <table>
      <thead><tr>
        <th>{t('资料标题', 'Title')}</th>
        <th>{t('分类', 'Category')}</th>
        <th>{t('核验状态', 'Verification')}</th>
        <th>{t('核验日期', 'Verified on')}</th>
      </tr></thead>
      <tbody>
        {#each list.items as row (row.path)}
          <tr>
            <th scope="row">
              <button class="instance-toggle" aria-haspopup="dialog" onclick={() => open(row.path)}>
                <span class="chevron"></span>{row.title}
              </button>
            </th>
            <td>{label(row.section, t)}</td>
            <td>{@render verification(row)}</td>
            <td>{timestamp(row.verifiedAt)}</td>
          </tr>
        {/each}
      </tbody>
    </table>
    <footer>
      <span class="quiet">{list.total} {t('条资料', 'documents')}</span>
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
    <article>
      <div class="actions">
        {label(detail.section, t)} · {@render verification(detail)}
        {t('核验日期', 'Verified on')} {timestamp(detail.verifiedAt)}
      </div>
      <p class="quiet">{t('官方来源', 'Source')} <span class="source">{detail.sourceUrl}</span></p>
      <p class="quiet">
        {t('原始网页', 'Source HTML')} ·
        {detail.htmlArchive === 'stored' ? t('已存档', 'Archived')
          : detail.htmlArchive === 'digest' ? t('仅保存摘要', 'Digest only') : t('无存档', 'Not archived')}
        {#if detail.identityReview} · {t('资料身份待核验', 'Identity pending verification')}{/if}
      </p>
      {#if detail.restricted}
        <p class="feedback warning">{t('此资料已限制检索。以下存档仅供核对。', 'This item is restricted. Its archive is shown for review only.')} {detail.restriction}</p>
      {/if}
      <details>
        <summary>{t('图片和参数附件', 'Images and spreadsheets')} · {detail.assets.length}</summary>
        {#each detail.assets as asset, i (i + asset.sha256)}
          <div class="asset">
            <div>
              <div class="source">{asset.url}</div>
              <small>{asset.mime} · {bytes(asset.size)}</small>
              <small class="mono">SHA-256 {asset.sha256}</small>
            </div>
            <MaterialDownload {t} {request} {revision} edition={data} sha256={asset.sha256} />
          </div>
        {:else}
          <p class="quiet">{t('暂无归档原件。', 'No originals stored.')}</p>
        {/each}
      </details>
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
  form { display: grid; grid-template-columns: auto minmax(0, 1fr) auto; align-items: stretch; gap: 10px; font-size: 14px; }
  .field { min-width: 0; }
  .field input { height: 100%; }
  .catalog { overflow: hidden; }
  table { table-layout: fixed; }
  th:first-child { padding-left: var(--inset); width: 49%; }
  th:nth-child(2) { width: 15%; }
  th:last-child { width: 16%; }
  td:last-child { font-variant-numeric: tabular-nums; white-space: nowrap; }
  th, td { padding: 12px; overflow-wrap: anywhere; }
  tbody tr:hover { background: #f7faf7; }
  .instance-toggle { color: var(--green); }
  small { display: block; color: var(--muted); margin-top: 3px; }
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
  @media (max-width: 960px) {
    form { grid-template-columns: minmax(0, 1fr) auto; }
    select { grid-column: 1 / -1; }
    thead { position: absolute; width: 1px; height: 1px; clip-path: inset(100%); }
    tbody tr { display: flex; align-items: baseline; flex-wrap: wrap; gap: 6px 16px; padding: 16px; }
    tbody tr + tr { border-top: 1px solid var(--line); }
    tbody tr :is(th:first-child, td) { border: 0; padding: 0; font-size: 13px; color: var(--muted); }
    tbody tr th:first-child { width: 100%; }
    .asset { align-items: start; flex-direction: column; }
  }
</style>
