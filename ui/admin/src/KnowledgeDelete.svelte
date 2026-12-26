<script lang="ts">
  import { onMount, untrack } from 'svelte';
  import { knowledgeRoot as root, type api, type Localize } from './api';
  import { readMaterial, writeMaterial, libraryError } from './materials';
  import type { Entry } from './knowledge';

  let { t, request, dataset, entry, revision, disabled, onclose }: {
    t: Localize; request: typeof api; dataset: string; entry?: Entry; revision: string; disabled: boolean;
    onclose: (deleted: boolean) => void;
  } = $props();
  let dialog: HTMLDialogElement;
  const controller = new AbortController(), { signal } = controller;
  const target = untrack(() => entry ? { scope: 'entry', dataset, id: entry.id, revision } :
    { scope: 'dataset', dataset, revision });
  const stale = $derived(target.revision !== revision);
  let count = $state(0), deleting = $state(false), error = $state<unknown>(null);

  onMount(() => {
    dialog.showModal();
    readMaterial<{ count: number }>(request, root + '/delete-preview', signal, target)
      .then(result => { if (!signal.aborted) count = result.count; })
      .catch(e => { if (!signal.aborted) error = e; });
    return () => controller.abort();
  });

  function finish(deleted: boolean) {
    // Retire the pinned target now. A queued close event could dismiss a later confirmation.
    dialog.close();
    onclose(deleted);
  }

  async function remove() {
    if (disabled || stale || deleting || !count || error) return;
    deleting = true;
    try {
      await writeMaterial(request, root + '/delete', target, signal);
      if (!signal.aborted) finish(true);
    } catch (e) {
      if (!signal.aborted) error = e;
    } finally {
      deleting = false;
    }
  }
</script>

<dialog class="account-dialog" aria-labelledby="delete-title" bind:this={dialog}
    oncancel={event => { event.preventDefault(); if (!deleting) finish(false); }}>
  <h2 id="delete-title">{entry ? t('删除资料', 'Delete material') : t('删除资料集', 'Delete collection')}</h2>
  <p class="impact">{dataset}{#if entry} · {entry.name}{/if}</p>
  {#if error || stale}
    <p class="feedback error" role="alert">{error ? libraryError(error, t) :
      t('资料版本已变化，请返回重新核对。', 'The library changed. Check the selection again.')}</p>
  {:else if count}
    <p>{t('将从当前服务版本删除', 'Items to delete from the active version')} <strong>{count}</strong> {t('份资料。', '')}</p>
    <p class="quiet">{t('仍保留这些资料的历史版本可以切回恢复。旧版可能随保留上限轮换。需要同时限制历史版本时，请改用撤下。', 'You can restore these items by switching to a retained version that contains them. Old versions may expire. Use Withdraw to restrict access across versions.')}</p>
  {:else}
    <p role="status">{t('正在核对删除范围…', 'Checking the deletion scope…')}</p>
  {/if}
  <div class="actions">
    <button disabled={deleting} onclick={() => finish(false)}>{t('取消', 'Cancel')}</button>
    <button class="danger" disabled={disabled || stale || !!error || !count || deleting} onclick={remove}>
      {deleting ? t('正在删除…', 'Deleting…') : t('确认删除', 'Confirm deletion')}
    </button>
  </div>
</dialog>

<style>
  dialog { overflow-wrap: anywhere; }
  p { margin-top: 12px; }
  button.danger { color: white; background: #ac3430; border-color: #ac3430; }
  button.danger:hover:not(:disabled) { background: #902824; }
</style>
