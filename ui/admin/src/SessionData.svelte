<script lang="ts">
  import { onMount, tick } from 'svelte';
  import { ApiError, readableError, type Language, type Localize } from './api';
  import { archiveTime, type ArchivedMessage, type ArchiveView, type SessionRow, type SessionList, type SessionTreePage, type SessionRequest } from './session-data';
  import type { TreeNode } from './session-tree';
  import { watchArchive, archiveChanged } from './session-archive-reader';
  import { watchLiveList, watchLiveDetail, type LiveRow } from './session-live';
  import SessionTranscript from './SessionTranscript.svelte';
  import SessionTitle from './SessionTitle.svelte';
  import './session-data.css';

  let { t, language, request }: {
    t: Localize; language: Language;
    request: SessionRequest;
  } = $props();

  let list = $state<SessionList | null>(null);
  let cursors = $state<(string | null)[]>([null]);
  let pageIndex = $state(0);
  let selected = $state<string[]>([]);
  let row = $state<SessionRow | null>(null);
  let detail = $state.raw<SessionTreePage | null>(null);
  let seed = $state.raw<ArchiveView | null>(null);
  let treeComplete = $state(false);
  let liveRows = $state.raw<LiveRow[]>([]);
  let liveNodes = $state.raw<TreeNode[]>([]);
  let removedLiveIds = $state.raw<ReadonlySet<string>>(new Set());
  let liveBodies = $state.raw<ReadonlyMap<string, ArchivedMessage>>(new Map());
  let liveCurrent = $state<string | null>(null);
  let selection: string | null = null;
  let connectionGap = $state(false);
  let syncState = $state<SessionTreePage['syncState']>();
  let archive: ReturnType<typeof watchArchive> | undefined;
  let live: ReturnType<typeof watchLiveDetail> | undefined;
  let catalog: ReturnType<typeof watchLiveList> | undefined;
  let pending = $state(false);
  let problem = $state<unknown>(null);
  let removing = $state(false);
  let targets = $state<string[]>([]);
  let dialog = $state<HTMLDialogElement>();
  let heading = $state<HTMLHeadingElement>();
  let listScroll = 0;
  let generation = 0;
  const stale = $derived(problem instanceof ApiError && problem.status === 409);
  const unsupported = $derived(problem instanceof ApiError && problem.code === 'archive_format_unsupported');
  const rows = $derived.by((): SessionRow[] => {
    const archived = list?.sessions ?? [];
    if (pageIndex !== 0 || !liveRows.length) return archived;
    const ids = new Set(archived.map(item => item.id));
    const recent = liveRows.filter(item => !ids.has(item.id)).map(item => ({
      id: item.id, title: item.title, updatedAt: item.updatedAt, models: [],
    }));
    return [...recent, ...archived];
  });
  const allSelected = $derived(rows.length > 0 && rows.every(item => selected.includes(item.id)));
  const activeIds = $derived(new Set(liveRows.filter(item => item.active).map(item => item.id)));
  function title(name: string | undefined) {
    return name?.trim() ? name : t('无标题会话', 'Untitled session');
  }
  function previewTitle(item: SessionRow) {
    if (item.titleTruncated) return item.title + '…';
    if (item.titleMayBeTruncated && !item.title.trim()) return '…';
    return title(item.title);
  }
  async function readFullTitle(id: string) {
    const draft = liveRows.find(item => item.id === id);
    if (draft && !list?.sessions.some(item => item.id === id)) return title(draft.title);
    const result = await request<{ title: string }>('/sessions/' + encodeURIComponent(id) + '/title');
    return title(result.title);
  }
  function explain(error: unknown) {
    if (error instanceof ApiError) {
      if (error.code === 'archive_format_unsupported') return t('此版本需要全新的会话归档库。请使用新的状态目录启动服务。', 'This version requires a new session archive. Start the service with a new state directory.');
      if (error.status === 409) return t('会话记录已更新，请重新载入。', 'The archive has changed. Reload to see the current records.');
      if (error.status === 404) return t('这段会话已被删除。', 'This session was deleted.');
      if (error.status === 503) return t('会话数据库暂时不可用，请稍后重试。', 'The session database is unavailable. Try again later.');
    }
    return readableError(error, t);
  }
  async function loadList(index = 0, cursor: string | null = null, revision?: number, background = false) {
    const token = ++generation;
    if (!background) pending = true;
    problem = null;
    try {
      const query = new URLSearchParams();
      if (cursor) query.set('cursor', cursor);
      if (revision !== undefined) query.set('revision', String(revision));
      const path = '/sessions' + (query.size ? '?' + query : '');
      const result = await request<SessionList>(path);
      if (generation !== token) return;
      cursors = [...cursors.slice(0, index), cursor];
      pageIndex = index;
      list = result;
      selected = background ? selected.filter(id => rows.some(item => item.id === id)) : [];
    } catch (e) {
      if (generation !== token) return;
      if (cursor && archiveChanged(e)) await loadList(0, null, undefined, true);
      else problem = e;
    } finally {
      if (generation === token) pending = false;
    }
  }
  function startCatalog() {
    catalog?.stop();
    catalog = watchLiveList(request, items => {
      const remaining = new Map(items.map(item => [item.id, item.active]));
      const completed = liveRows.some(item => !remaining.has(item.id) || item.active && !remaining.get(item.id));
      liveRows = items;
      connectionGap = false;
      if (completed && !row && pageIndex === 0 && !pending) void loadList(0, null, undefined, true);
    }, () => { connectionGap = true; });
  }
  function stopDetail() {
    live?.stop();
    archive?.stop();
    live = undefined;
    archive = undefined;
    liveNodes = [];
    removedLiveIds = new Set();
    liveBodies = new Map();
    liveCurrent = null;
    seed = null;
    detail = null;
    selection = null;
    connectionGap = false;
    treeComplete = false;
  }
  function selectLive(id: string | null) {
    if (selection !== id) archive?.cancelRecovery();
    selection = id;
    live?.select(id);
  }
  function visibleLive(ids: string[]) { live?.visible(ids); }
  function sawArchived(message: ArchivedMessage) { live?.archived(message); }
  function detailError(error: unknown) {
    if (archiveChanged(error)) void archive?.recover();
    if (archiveChanged(error) || error instanceof ApiError && error.status === 404) archive?.refresh();
  }
  async function open(item: SessionRow) {
    generation++;
    catalog?.stop();
    stopDetail();
    listScroll = window.scrollY;
    row = item;
    problem = null;
    pending = true;
    archive = watchArchive(request, item.id, {
      selected: () => selection,
      view(tree, batch, complete) {
        detail = tree;
        if (batch && (!selection || batch.selectedId === selection)) seed = batch;
        treeComplete = complete;
        pending = false;
        problem = null;
        syncState = tree.syncState;
      },
      seed(view) { seed = view; },
      status(state) { syncState = state.syncState; problem = null; },
      error(error) {
        pending = false;
        if (archiveChanged(error)) return;
        if (error instanceof ApiError && ([401, 403].includes(error.status) ||
            ['session_not_found', 'archive_format_unsupported'].includes(error.code))) {
          stopDetail();
        }
        problem = error;
      },
    });
    live = watchLiveDetail(request, item.id, {
      structure(nodes, current, removed) { liveNodes = nodes; liveCurrent = current; removedLiveIds = removed; },
      bodies(records) { liveBodies = records; },
      connection(gap) { connectionGap = gap; },
      error(error) {
        connectionGap = true;
        if (error instanceof ApiError && [401, 403, 404, 410].includes(error.status)) archive?.refresh();
      },
      committed() { archive?.refresh(); },
    });
    await tick();
    heading?.focus();
  }
  async function back() {
    const id = row?.id;
    generation++;
    stopDetail();
    row = null;
    pending = false;
    problem = null;
    startCatalog();
    await tick();
    document.getElementById('session-view-' + id)?.focus({ preventScroll: true });
    window.scrollTo(0, listScroll);
  }
  function toggle(id: string) {
    selected = selected.includes(id) ? selected.filter((item) => item !== id) : [...selected, id];
  }
  async function checkDownload(path: string) {
    const token = generation;
    try {
      await request(path, 'HEAD');
      if (generation !== token) return false;
      return true;
    } catch {
      if (generation === token && detail) archive?.refresh();
      return false;
    }
  }
  async function confirmDelete(ids: string[]) {
    if (!ids.length || removing) return;
    targets = [...ids];
    deleteError = null;
    await tick();
    dialog?.showModal();
  }
  let deleteError = $state<unknown>(null);
  async function remove() {
    if (removing || !dialog?.open || !targets.length) return;
    removing = true;
    deleteError = null;
    try {
      await request('/sessions/delete', 'POST', {ids: [...targets]});
      dialog?.close();
      stopDetail();
      row = null;
      detail = null;
      list = null;
      selected = [];
      startCatalog();
      await loadList();
      await tick();
      heading?.focus();
    } catch (e) {
      deleteError = e;
    } finally {
      removing = false;
    }
  }
  onMount(() => {
    void loadList();
    startCatalog();
    return () => { generation++; catalog?.stop(); live?.stop(); archive?.stop(); };
  });
</script>

{#if row}
  <header class="session-detail-actions">
    <h1 class="session-sr" bind:this={heading} tabindex="-1">{t('会话阅读', 'Session reader')}</h1>
    <button class="text-action" onclick={back}>← {t('返回会话台账', 'Back to sessions')}</button>
    <button class="session-danger" disabled={removing} onclick={() => confirmDelete([row!.id])}>{t('删除会话', 'Delete session')}</button>
  </header>
  {#if problem}
    <div role="alert" class="feedback warning">{explain(problem)}</div>
  {/if}
  {#if detail}
    <section class="session-workspace" aria-label={t('会话消息', 'Session messages')}>
      {#if connectionGap}
        <p class="feedback warning" role="status">{t('实时更新暂时中断，已保留收到的内容，正在等待同步。', 'Live updates paused. The last received text is shown while synchronization resumes.')}</p>
      {:else if syncState === 'pending'}
        <p class="session-pending" role="status">{t('正在同步归档。', 'Archive synchronization in progress.')}</p>
      {/if}
      {#if detail.coverage === 'available-records'}
        <p class="feedback warning" role="status">{t('已归档浏览器仍可读取的记录。之前未同步的内容可能缺失。', 'The archive includes records the browser could still read. Earlier unsynced content may be missing.')}</p>
      {/if}
      {#key row.id}
        <SessionTranscript {detail} {seed} {treeComplete} {liveNodes} {liveBodies} {liveCurrent} {removedLiveIds}
          onSelection={selectLive} onVisible={visibleLive} onArchived={sawArchived}
          {request} {language} {t} {checkDownload} onError={detailError} />
      {/key}
    </section>
  {/if}
  {#if pending}<p class="session-loading" role="status">{t('正在载入分支图…', 'Loading conversation tree…')}</p>{/if}
{:else}
  <header class="page-heading session-heading">
    <h1 bind:this={heading} tabindex="-1">{t('会话数据', 'Session Data')}</h1>
    <div class="actions">
      {#if selected.length}
        <button class="session-danger" disabled={pending || stale || removing} onclick={() => confirmDelete(selected)}>{t('删除所选（' + selected.length + '）', 'Delete selected (' + selected.length + ')')}</button>
      {/if}
      <button disabled={pending} onclick={() => loadList()}>{t('刷新', 'Refresh')}</button>
    </div>
  </header>
  {#if problem}
    <div role="alert" class="feedback warning">{explain(problem)}
      {#if !unsupported}<button onclick={() => loadList()}>{t('重新载入', 'Reload')}</button>{/if}
    </div>
  {/if}
  {#if connectionGap && !problem}
    <p class="session-pending" role="status">{t('正在重新连接实时会话。', 'Reconnecting to live sessions.')}</p>
  {/if}
  {#if list || rows.length}
    <section class="session-ledger panel" aria-label={t('会话台账', 'Session ledger')} aria-busy={pending}>
      {#if list?.pendingCount}
        <p class="session-pending" role="status">{t('等待完成首次归档的会话', 'Sessions awaiting their first complete archive')} · {list.pendingCount}</p>
      {/if}
      <div class="table-scroll">
        <table>
          <colgroup>
            <col class="session-col-select" /><col class="session-col-title" />
            <col class="session-col-time" /><col class="session-col-questions" />
            <col /><col class="session-col-action" />
          </colgroup>
          <thead><tr>
            <th scope="col" class="session-select"><input type="checkbox" aria-label={t('选择本页全部会话', 'Select all sessions on this page')}
              checked={allSelected} indeterminate={selected.length > 0 && !allSelected} disabled={pending || !rows.length}
              onchange={() => selected = allSelected ? [] : rows.map((item) => item.id)} /></th>
            <th scope="col">{t('会话标题', 'Session title')}</th>
            <th scope="col">{t('最近活动', 'Last activity')}</th>
            <th scope="col">{t('用户提问数', 'Questions')}</th>
            <th scope="col">{t('模型', 'Models')}</th>
            <th scope="col"><span class="session-sr">{t('操作', 'Actions')}</span></th>
          </tr></thead>
          <tbody>
            {#each rows as item (item.id)}
              {@const preview = previewTitle(item)}
              <tr class:chosen={selected.includes(item.id)}>
                <td class="session-select"><input type="checkbox" checked={selected.includes(item.id)} disabled={pending}
                  aria-label={t('选择 ', 'Select ') + preview} onchange={() => toggle(item.id)} /></td>
                <th scope="row"><SessionTitle row={item} {preview} {readFullTitle} {t} />
                  {#if activeIds.has(item.id)}<small class="configuration-note">{t('生成中', 'Generating')}</small>
                  {:else if item.syncState === 'pending'}<small class="configuration-note">{t('正在同步', 'Syncing')}</small>{/if}
                </th>
                <td data-label={t('最近活动', 'Last activity')}>{archiveTime(item.updatedAt, language)}</td>
                <td data-label={t('用户提问数', 'Questions')}>{item.questionCount ?? '—'}</td>
                <td data-label={t('模型', 'Models')}>{item.models.join(', ') || '—'}</td>
                <td class="session-row-action"><button class="text-action" id={'session-view-' + item.id} disabled={pending}
                  onclick={() => open(item)}>{t('查看会话', 'View session')} <span aria-hidden="true" class="chevron"></span></button></td>
              </tr>
            {:else}
              <tr><td class="empty" colspan="6">{t('尚无已归档的会话。', 'No archived sessions yet.')}</td></tr>
            {/each}
          </tbody>
        </table>
      </div>
      <nav class="session-pager" aria-label={t('会话分页', 'Session pages')}>
        <span>{t('第 ' + (pageIndex + 1) + ' 页', 'Page ' + (pageIndex + 1))}</span>
        <button disabled={pending || pageIndex === 0 || stale} onclick={() => loadList(pageIndex - 1, cursors[pageIndex - 1], list!.revision)}>{t('上一页', 'Previous')}</button>
        <button disabled={pending || !list?.nextCursor || stale} onclick={() => loadList(pageIndex + 1, list!.nextCursor, list!.revision)}>{t('下一页', 'Next')}</button>
      </nav>
    </section>
  {/if}
  {#if pending}<p class="session-loading" role="status">{t('正在载入会话…', 'Loading sessions…')}</p>{/if}
{/if}

<dialog class="account-dialog session-delete" bind:this={dialog} aria-labelledby="session-delete-title"
  oncancel={(event) => { if (removing) event.preventDefault(); }}>
  <h2 id="session-delete-title">{t('删除 ' + targets.length + ' 个会话？', 'Delete ' + targets.length + (targets.length === 1 ? ' session?' : ' sessions?'))}</h2>
  <p>{t('将删除后台的会话记录和附件。浏览器保留本地副本，用户再次在原会话提问时会重新归档。', 'This removes the archived conversations and their attachments. Browser copies remain. A new question in the original conversation archives it again.')}</p>
  {#if deleteError}<div class="feedback error" role="alert">{explain(deleteError)}</div>{/if}
  <div class="actions"><button disabled={removing} onclick={() => dialog?.close()}>{t('取消', 'Cancel')}</button>
    <button class="session-danger-fill" disabled={removing} onclick={remove}>{t('删除', 'Delete')}</button></div>
</dialog>

