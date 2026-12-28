<script lang="ts">
  import { onMount } from 'svelte';
  import { knowledgeRoot as root, type api, type Localize } from './api';
  import { readMaterial, libraryError } from './materials';
  import { batchCounts, batchOutcome, caption, type Batch, type BatchPage } from './knowledge';

  let { t, request, batch, action, disabled, current, onclose, onconfirm }: {
    t: Localize; request: typeof api; batch: Batch; action?: 'cancel' | 'keep'; current?: Batch; disabled: boolean;
    onclose: () => void; onconfirm: () => void;
  } = $props();
  let dialog: HTMLDialogElement;
  let detail = $state.raw<BatchPage & { queriedAt: Date }>();
  let page = $state(1), pages = $state(0), retry = $state(0);
  let error = $state<unknown>(null);
  const stale = $derived(current?.revision !== batch.revision);
  const issue = $derived({
    items: t('部分资料存在冲突，整批撤销已暂停。', 'Conflicts paused the entire undo.'),
    rollback: t('资料库已回退，无法按原版本撤销。', 'The active version was rolled back. The original undo no longer applies.'),
    publish: t('补偿版本暂时无法发布，请核对服务后再重试。', 'The compensating version could not be published. Check the service before retrying.'),
    integrity: t('批次记录不完整，请检查本机记录与备份。', 'Batch records are incomplete. Check the local records and backup.'),
  });
  const reasons = $derived({
    missing: t('已缺失', 'Missing'), changed: t('已被修改', 'Modified'), restricted: t('已受限', 'Restricted'),
  });
  onMount(() => dialog.showModal());

  $effect(() => {
    void retry;
    if (stale) return;
    const controller = new AbortController(), { signal } = controller;
    const queriedAt = new Date();
    const query = new URLSearchParams({ batchId: batch.id, revision: batch.revision, page: String(page), pageSize: '20' });
    detail = undefined;
    error = null;
    readMaterial<BatchPage>(request, root + '/batch?' + query, signal)
      .then(result => {
        if (signal.aborted) return;
        if (result.batch.id !== batch.id || result.batch.revision !== batch.revision || result.page !== page)
          throw Error('Unexpected batch details');
        pages = Math.ceil(result.total / result.pageSize);
        detail = { ...result, queriedAt };
      })
      .catch(e => { if (!signal.aborted) error = e; });
    return () => controller.abort();
  });

  function finish(confirmed: boolean) {
    if (!dialog?.open || (confirmed && (!action || disabled || stale || !detail))) return;
    // A queued close event could clear a later batch selection.
    dialog.close();
    if (confirmed) onconfirm();
    else onclose();
  }
</script>

<dialog class="account-dialog" aria-labelledby="batch-title" bind:this={dialog}
  oncancel={event => { event.preventDefault(); finish(false); }}>
  <h2 id="batch-title">{action === 'keep' ? t('保留当前结果', 'Keep current results') :
    action === 'cancel' ? t('整批撤销', 'Undo batch') : t('批次明细', 'Batch details')}</h2>
  <p>{batch.dataset} · {batch.id}</p>
  {#if stale}
    <p class="feedback warning" role="alert">{t('批次状态已变化，请返回核对。', 'Batch status changed. Check again.')}</p>
  {:else if error}
    <p class="feedback error" role="alert">{libraryError(error, t)}
      <button class="text-action" onclick={() => retry++}>{t('重试', 'Retry')}</button>
    </p>
  {:else if detail}
    <p class="quiet">
      {t('本页查询时间（本机）', 'Page queried at (local time)')}
      <time datetime={detail.queriedAt.toISOString()}>{detail.queriedAt.toLocaleString()}</time>
      <button class="text-action" onclick={() => retry++}>{t('刷新本页', 'Refresh this page')}</button>
    </p>
    <p>{t('新增', 'Added')} {detail.added} · {t('替换', 'Replaced')} {detail.replaced} ·
      {t('累计已发布', 'Published to date')} {detail.published} ·
      {t('批次已结', 'Batch items settled')} {detail.batch.done} / {detail.batch.total} ·
      {t('冲突', 'Conflicts')} {detail.conflicts}</p>
    <p>{batchCounts(detail.batch, t)}</p>
    <p class="quiet">{t('已结包含跳过和保留原资料的条目。仅发布原件也计入累计已发布。受理撤销时固定进度。',
      'Settled items include skips and retained originals. Publication counts include originals awaiting analysis. Progress freezes when undo is accepted.')}</p>
    {#if detail.issue}<p class="feedback warning" role="alert">{issue[detail.issue]}</p>{/if}
    <ul>
      {#each detail.items as item (item.id)}
        <li>
          <span>{caption(item.change, t)} · {item.name || item.id}
            <small>{item.published ? t('已发布', 'Published') : t('未发布', 'Unpublished')}</small>
            <span>{batchOutcome(item.outcome, t)}</span>
          </span>
          {#if item.reason}<strong>{reasons[item.reason]}</strong>{/if}
        </li>
      {/each}
    </ul>
    {#if action}
      <p class="quiet">{action === 'keep'
        ? t('结束批次并保留当前结果，此后将无法整批撤销。', 'Close the batch and keep current results. This batch can no longer be undone.')
        : t('停止本批全部任务，移除新增资料并恢复被替换的资料。范围包括其他页和查询后发布的本批资料。', 'Stop all jobs in this batch, remove additions and restore replacements across all pages, including items published after this query.')}</p>
    {/if}
  {:else}
    <p role="status">{t('正在核对批次…', 'Checking batch…')}</p>
  {/if}
  {#if !stale && pages > 1}
    <div class="actions">
      <button disabled={page === 1} onclick={() => page--}>{t('上一页', 'Previous')}</button>
      <span aria-live="polite">{page} / {pages}</span>
      <button disabled={page >= pages} onclick={() => page++}>{t('下一页', 'Next')}</button>
    </div>
  {/if}
  <div class="actions">
    <button onclick={() => finish(false)}>{t('返回', 'Back')}</button>
    {#if action}
      <button class="primary" disabled={disabled || !detail || stale} onclick={() => finish(true)}>
        {action === 'keep' ? t('确认保留', 'Confirm keep') : t('确认撤销', 'Confirm undo')}
      </button>
    {/if}
  </div>
</dialog>

<style>
  dialog.account-dialog { width: min(620px, calc(100% - 32px)); padding: var(--inset); overflow-wrap: anywhere; }
  p { margin-top: 10px; }
  ul { list-style: none; padding: 0; max-height: 38vh; overflow: auto; }
  li { padding-block: 7px; border-block-start: 1px solid var(--line); display: flex; justify-content: space-between; gap: 12px; }
  small { display: block; color: var(--muted); }
  strong { flex: none; color: #944117; }
</style>
