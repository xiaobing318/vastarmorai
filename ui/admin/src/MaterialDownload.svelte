<script lang="ts">
  import { onDestroy } from 'svelte';
  import { ApiError, type api, type Localize } from './api';
  import { libraryError, type Edition } from './materials';
  import { download, exportName, pickDatabase, saveMode } from './material-download';

  let { t, request, revision, edition, latest, sha256, disabled = false }: {
    t: Localize; request: typeof api; revision: string; edition?: Edition;
    latest?: Edition; sha256?: string; disabled?: boolean;
  } = $props();
  let transfer = $state.raw<AbortController>();
  let pending = $state<'selected' | 'all' | null>(null), error = $state<unknown>(null);
  let saved = $state(''), preparing = $state('');
  onDestroy(() => transfer?.abort());

  async function start(all: boolean) {
    const item = all ? latest : edition;
    if (!item || disabled || transfer) return;
    const selection = { revision, version: all ? undefined : item.version, sha256 };
    const name = sha256 ? '' : exportName(item, all);
    const controller = new AbortController();
    transfer = controller;
    pending = all ? 'all' : 'selected';
    error = null;
    saved = preparing = '';
    try {
      const file = name ? await pickDatabase(name) : undefined;
      controller.signal.throwIfAborted();
      preparing = name;
      await download(request, controller.signal, selection, file);
      if (file) saved = file.handle.name;
    } catch (e) {
      if (!controller.signal.aborted && !(e instanceof DOMException && e.name === 'AbortError')) {
        error = e;
      }
    } finally {
      preparing = '';
      pending = null;
      transfer = undefined;
    }
  }
</script>

<svelte:window onpagehide={() => transfer?.abort()} />

{#snippet action(all: boolean, title: string)}
  {@const working = pending === (all ? 'all' : 'selected')}
  <button class="text-action" disabled={disabled || !!pending || !(all ? latest : edition)}
    aria-busy={working} onclick={() => start(all)}>
    <svg width="16" height="16" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6"
      stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M10 2v11m-4-4 4 4 4-4M3 13v4h14v-4" />
    </svg>
    {working ? t('正在准备…', 'Preparing…') : title}
  </button>
{/snippet}

<div class="download">
  <div class="actions">
    {#if sha256}
      {@render action(false, t('下载原件', 'Download original'))}
    {:else}
      {@render action(false, t('导出所选版本', 'Export selected version'))}
      {@render action(true, t('导出完整资料库', 'Export full library'))}
    {/if}
    {#if preparing || (sha256 && pending)}
      <button class="text-action" onclick={() => transfer?.abort()}>{t('取消', 'Cancel')}</button>
    {/if}
  </div>
  {#if !sha256 && saveMode() === 'browser'}
    <p class="quiet">{t('此浏览器使用默认下载目录。如需指定位置，请开启下载前询问保存位置，或使用桌面后台。',
      'Your browser uses its default download location. To choose a folder, enable “Ask where to save” or use the desktop app.')}</p>
  {/if}
  {#if preparing}
    <p class="quiet" role="status">{preparing}</p>
  {:else if saved}
    <p class="quiet" role="status">{t('已保存 ', 'Saved ')}{saved}</p>
  {/if}
  {#if error}
    <p class="feedback error" role="alert">
      {#if error instanceof ApiError && error.code === 'materials_unsafe_file'}
        {t('请选择空的 .sqlite3 文件，避开运行数据库文件名和迁移备份名。', 'Choose an empty .sqlite3 file outside the names reserved for live databases and migration backups.')}
      {:else if error instanceof ApiError && error.code === 'materials_file_changed'}
        {t('目标文件已变化，已停止保存。请另选文件。', 'The target file changed. Saving stopped. Choose another file.')}
      {:else if error instanceof ApiError}
        {libraryError(error, t)}
      {:else}
        {t('保存未完成，请检查网络、目录权限和剩余空间。', 'Save failed. Check the connection, folder permissions, and free space.')}
      {/if}
    </p>
  {/if}
</div>

<style>
  .download { max-width: 100%; overflow-wrap: anywhere; }
  button { display: inline-flex; align-items: center; gap: 6px; padding: 6px 10px; font-size: 13px; max-width: 100%; }
  .quiet, .feedback { max-width: 26rem; font-size: 13px; }
</style>
