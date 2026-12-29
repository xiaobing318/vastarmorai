<script lang="ts">
  import { onMount, tick, untrack } from 'svelte';
  import { ApiError, type api, type Localize } from './api';
  import type { TextSource } from './knowledge';
  import { libraryError, readMaterial, root, type Edition } from './materials';
  import type { ReviewScope } from './material-reviews';
  import { validCounts, reviewPageSize, sheetCounts, type Receipt, type ReviewChunk, type Sheet, type SheetFilter, type Sheets } from './review-sheets';
  import ReviewSheet from './ReviewSheet.svelte';
  import ReviewSubmission from './ReviewSubmission.svelte';

  let { t, request, origin, active, revision, disabled, initial, open, history, onrefresh }: {
    t: Localize; request: typeof api; origin: TextSource; active: Edition; revision: string; disabled: boolean;
    initial?: ReviewScope; open?: (id: string) => void; history?: () => void; onrefresh: () => Promise<void>;
  } = $props();
  let scope = $derived<SheetFilter>(initial ?? 'pending');
  let page = $state(1), retry = $state(0), failure = $state<unknown>();
  let list = $state.raw<Sheets>(), selected = $state.raw<Sheet>();
  let editor = $state.raw<ReturnType<typeof ReviewSheet>>();
  let operation = $state(''), chunks = $state.raw<ReviewChunk[]>(), completed = $state.raw<Receipt>();
  let title = $state<HTMLHeadingElement>(), changed = $state(false), away = $state(false);
  const sessionKey = $derived('vastarmorai.admin.review.' + origin);
  const pages = $derived(Math.ceil((list?.total ?? 0) / reviewPageSize));
  const stale = $derived(!!chunks && (chunks[0].version !== active.version || chunks[0].revision !== revision));

  // A receipt can be checked after navigation without retaining the decisions or guidance.
  function remember(id: string) {
    operation = id;
    try {
      if (id) sessionStorage.setItem(sessionKey, id);
      else sessionStorage.removeItem(sessionKey);
    } catch { /* The live receipt remains available when browser storage is disabled. */ }
  }

  onMount(() => {
    try {
      const id = sessionStorage.getItem(sessionKey);
      if (id && /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/.test(id)) operation = id;
    } catch { /* Browser storage is optional. */ }
  });

  $effect(() => {
    if (away) return;
    void retry;
    if (untrack(() => selected)) {
      selected = undefined;
      changed = true;
      title?.focus();
    }
    const controller = new AbortController(), {signal} = controller;
    const version = active.version;
    const query = new URLSearchParams({ origin, version: String(version), revision, state: scope,
      page: String(page), pageSize: String(reviewPageSize) });
    list = undefined;
    failure = undefined;
    readMaterial<Sheets>(request, root + '/review-sheets?' + query, signal)
      .then(reply => {
        if (signal.aborted) return;
        if (reply.version !== version || reply.revision !== revision || !Number.isSafeInteger(reply.epoch)
          || !validCounts(reply.totals)
          || new Set(reply.items.map(sheet => sheet.sheetId)).size !== reply.items.length
          || reply.items.some(sheet => !sheet.sheetId || sheet.origin !== origin || !validCounts(sheet.counts))) throw new ApiError(409, 'stale_revision', '');
        if (page > 1 && !reply.items.length) page = 1;
        else list = reply;
      })
      .catch(error => { if (!signal.aborted) failure = error; });
    return () => controller.abort();
  });

  function submit(parts: ReviewChunk[]) {
    if (operation || disabled || !selected || selected.sheetId !== parts[0].sheetId ||
        parts[0].version !== active.version || parts[0].revision !== revision) return;
    // Keep the closed editor in memory only until the first chunk is accepted.
    completed = undefined;
    chunks = parts;
    remember(parts[0].operationId);
    void tick().then(() => title?.focus());
  }

  function correct(chunk: ReviewChunk) {
    remember('');
    chunks = undefined;
    if (selected) editor?.correct(chunk);
  }

  async function refresh() {
    await onrefresh();
    retry++;
  }

  function finish(result?: Receipt) {
    remember('');
    selected = undefined;
    chunks = undefined;
    completed = result;
    void refresh();
  }
</script>

<svelte:window onpagehide={() => {
  away = true;
  selected = chunks = list = completed = undefined;
}} onpageshow={() => away = false} />

<section class="sheets" class:panel={origin === 'official'}>
  <header>
    <div>
      <h2 bind:this={title} tabindex="-1">{origin === 'manual'
        ? t('录入资料审核', 'Review imported materials') : t('官网资料审核', 'Review website materials')}</h2>
      <p class="quiet">{origin === 'manual'
        ? t('按录入条目核对原件，一次提交同一条目的多项决定。', 'Review one imported item and submit its decisions together.')
        : t('按来源文档核对原件，一次提交同一文档的多项决定。', 'Review one source document and submit its decisions together.')}</p>
    </div>
    <div class="actions">
      {#if history}<button class="history" disabled={!!operation} onclick={history}>{t('审核历史与撤销', 'History and revocation')}</button>{/if}
      <button disabled={!list && !failure} onclick={refresh}>{t('刷新', 'Refresh')}</button>
    </div>
  </header>
  {#if operation && !away}
    <ReviewSubmission {t} {request} id={operation} {chunks} {stale} {disabled}
      oninvalid={correct} onstaged={() => selected = undefined} onfinish={finish} />
  {:else if changed}
    <p class="feedback warning" role="alert">{t('资料版本已变化，旧选择已清空。请重新核对。', 'The library changed. Previous selections were cleared. Review again.')}</p>
  {:else if completed}
    <p class="feedback success" role="status">{t('审核已完成', 'Review complete')}
      {#if completed.accepted != null} · {t('接受', 'Accepted')} {completed.accepted}{/if}
      {#if completed.original != null} · {t('采用原资料', 'Original')} {completed.original}{/if}
      {#if completed.guided != null} · {t('指引重理解', 'Guided reanalysis')} {completed.guided}{/if}
      {#if completed.message} · {completed.message}{/if}
      <small>{t('操作编号', 'Operation ID')} · {completed.operationId}</small>
    </p>
  {/if}
  <div class="filters">
    <label>{t('资料范围', 'Documents')}
      <select disabled={!!operation} bind:value={scope} onchange={() => page = 1}>
        <option value="pending">{t('需处理（待决定或证据冲突）', 'Needs attention (decision or conflict)')}</option>
        <option value="conflict">{t('含证据冲突', 'With conflicts')}</option>
        <option value="deferred">{t('已搁置', 'Deferred')}</option>
        <option value="restricted">{t('含受限事实', 'With restricted facts')}</option>
        <option value="all">{t('全部资料', 'All documents')}</option>
      </select>
    </label>
    {#if list}
      <span role="status">{t('资料数', 'Documents')} · {list.total}</span>
      <span>{t('全部事实', 'All facts')} · {sheetCounts({counts: list.totals}, t)}</span>
    {/if}
  </div>
  {#if failure}
    <p class="feedback error" role="alert">{libraryError(failure, t)}</p>
  {:else if list}
    {#each list.items as sheet (sheet.sheetId)}
      <article>
        <div>
          <h3><bdi>{sheet.title}</bdi></h3>
          {#if sheet.path}<p class="quiet"><bdi>{sheet.path}</bdi></p>{/if}
          <p>{sheetCounts(sheet, t)}
            {#if sheet.conflict} · {t('存在冲突，只读', 'Conflict, read only')}
            {:else if sheet.restricted} · {t('资料受限，只读', 'Restricted, read only')}{/if}
          </p>
        </div>
        <div class="actions">
          {#if sheet.entryId && open}
            <button class="text-action" aria-haspopup="dialog" disabled={!!operation}
              onclick={() => open?.(sheet.entryId!)}>{t('原件与维护', 'Original and maintenance')}</button>
          {/if}
          <button class="inspect" aria-haspopup="dialog" disabled={!!operation} onclick={() => { changed = false; selected = sheet; }}>
            {sheet.conflict || sheet.restricted ? t('查看资料', 'View document') : t('审核资料', 'Review document')}
          </button>
        </div>
      </article>
    {:else}
      <p class="empty" role="status">{t('没有符合条件的资料。', 'No matching documents.')}
        {#if scope === 'pending'}
          <button class="text-action" onclick={() => scope = 'all'}>{t('查看全部资料', 'View all documents')}</button>
        {/if}
      </p>
    {/each}
    {#if pages > 1}
      <div class="actions">
        <button disabled={page === 1} onclick={() => { page--; title?.focus(); }}>{t('上一页', 'Previous')}</button>
        <span aria-live="polite">{page} / {pages}</span>
        <button disabled={page >= pages} onclick={() => { page++; title?.focus(); }}>{t('下一页', 'Next')}</button>
      </div>
    {/if}
  {:else}
    <p class="center-state" role="status">{t('正在载入…', 'Loading…')}</p>
  {/if}
</section>

{#if selected && list}
  <ReviewSheet bind:this={editor} {t} {request} {active} {revision} sheet={selected} epoch={list.epoch} {scope} {disabled}
    onclose={reload => { selected = undefined; if (reload) void refresh(); }} onsubmit={submit} />
{/if}

<style>
  .sheets { font-size: 14px; overflow-wrap: anywhere; font-variant-numeric: tabular-nums; }
  .panel { padding: var(--inset); }
  header, article, .filters { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }
  article { border-top: 1px solid var(--line); padding-block: 16px; }
  header > div:first-child, article > div:first-child { flex: 1 1 18rem; min-width: 0; }
  p { margin-top: 5px; }
  small { display: block; }
  .filters { margin-block: 18px; color: var(--muted); }
  label, select { max-width: 100%; }
  .feedback { margin-block: 12px; }
  h3 { margin: 0; font-size: 16px; }
</style>
