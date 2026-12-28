<script lang="ts">
  import { showMore } from './material-pages';
  import { onDestroy, tick } from 'svelte';
  import { type api, type Localize } from './api';
  import { readMaterial, writeMaterial, libraryError, root } from './materials';

  type Original = { key: string; owner: string; name: string; location: string; blocked: boolean };
  let { t, request, revision, onrefresh, disabled }: {
    t: Localize; request: typeof api; revision: string; onrefresh: () => Promise<void>; disabled: boolean;
  } = $props();
  const path = root + '/official-previews';
  let dialog: HTMLDialogElement, controller: AbortController | undefined;
  let openedAt = $state('');
  let items = $state.raw<Original[]>(), target = $state.raw<Original>();
  let failure = $state<unknown>(null), saving = $state(false), saved = $state(false);
  let search = $state(''), limit = $state(20);
  const matches = $derived(items?.filter(item => [item.owner, item.name, item.location]
    .some(text => text.toLowerCase().includes(search.trim().toLowerCase()))) ?? []);

  onDestroy(() => controller?.abort());
  $effect(() => {
    if (openedAt && openedAt !== revision && !saving) dialog?.close();
  });

  async function load() {
    controller?.abort();
    controller = new AbortController();
    const { signal } = controller;
    failure = null;
    items = undefined;
    try {
      const result = await readMaterial<{ items: Original[] }>(request, path + '?' + new URLSearchParams({ revision }), signal);
      if (!signal.aborted) items = result.items;
    } catch (error) {
      if (!signal.aborted) failure = error;
    }
  }

  function open() {
    openedAt = revision;
    search = '';
    limit = 20;
    saved = false;
    target = undefined;
    dialog.showModal();
    void load();
  }

  async function disable() {
    if (!target || target.blocked || disabled || saving || openedAt !== revision || !controller) return;
    const { signal } = controller;
    saving = true;
    try {
      await writeMaterial(request, path, { revision, key: target.key }, signal);
      // A successful opt-out advances the safety epoch and invalidates every list key.
      await onrefresh();
      await tick();
      if (!signal.aborted) {
        openedAt = revision;
        saved = true;
        void load();
      }
    } catch (error) {
      if (!signal.aborted) {
        items = undefined;
        failure = error;
        void onrefresh();
      }
    } finally {
      target = undefined;
      saving = false;
    }
  }
</script>

{#snippet identity(item: Original)}
  <div class="identity">
    <bdi data-page-start tabindex="-1">{item.name}</bdi>
    <div class="quiet">{t('所属官网资料', 'Official document')} · <bdi>{item.owner}</bdi></div>
    <div class="quiet">{t('画面示例', 'Example location')} · <bdi>{item.location}</bdi></div>
  </div>
{/snippet}

<button class="manage" {disabled} onclick={open}>{t('管理官网原件预览', 'Manage official file previews')}</button>
<dialog class="account-dialog official-previews" bind:this={dialog} aria-labelledby="official-previews-title"
  oncancel={event => { if (saving) event.preventDefault(); }}
  onclose={event => { if (!event.currentTarget.open) controller?.abort(); }}>
  <h2 id="official-previews-title">{target ? t('停用此原件的所有预览？', 'Disable every preview of this file?')
    : t('官网原件预览', 'Official file previews')}</h2>
  {#if target}
    {@render identity(target)}
    <p class="quiet">{t('停用后，同一原件的所有页面、压缩包内全部成员和其他名称下的相同文件都将停止展示，历史会话也无法重新加载。此操作不可撤销，已发到浏览器的画面无法收回。',
      'This blocks every page, all archive members and identical copies under other names. Previous chats cannot reload these previews. You cannot undo this action or recall images already sent to browsers.')}</p>
    <div class="actions">
      <button disabled={saving} onclick={() => target = undefined}>{t('取消', 'Cancel')}</button>
      <button class="block" disabled={saving || disabled} onclick={disable}>{t('确认停用', 'Confirm disable')}</button>
    </div>
  {:else}
    <p class="quiet">{t('仅列出当前服务版本的官网原件，每件显示一个画面示例。未手动停用的画面仍须通过自动审核。停用预览不撤销文字事实。',
      'Each official file in the active version has one example location. Previews still require automated checks. Blocking previews does not revoke text evidence.')}</p>
    {#if saved}<p class="feedback success" role="status">{t('已停用此原件的预览。', 'Previews disabled for this file.')}</p>{/if}
    {#if failure}
      <p class="feedback error" role="alert">{libraryError(failure, t)}
        <button class="text-action" onclick={load}>{t('重新载入', 'Reload')}</button>
      </p>
    {:else if items}
      <input type="search" aria-label={t('筛选官网原件', 'Filter official files')} bind:value={search}
        placeholder={t('按文件名、所属资料或画面位置筛选', 'Filter by file, document or location')} oninput={() => limit = 20} />
      <div class="files">
        {#each matches.slice(0, limit) as item (item.key)}
          <div class="file">
            {@render identity(item)}
            {#if item.blocked}
              <span class="quiet">{t('已手动停用', 'Manually blocked')}</span>
            {:else}
              <button class="block" {disabled} onclick={() => { saved = false; target = item; }}>{t('停用预览', 'Disable previews')}</button>
            {/if}
          </div>
        {:else}
          <p class="quiet">{t('未找到符合条件的原件。', 'No matching files.')}</p>
        {/each}
        {#if matches.length > limit}
          <button class="text-action" onclick={event => showMore(event.currentTarget, () => limit += 20)}>{t('显示更多', 'Show more')}</button>
        {/if}
      </div>
    {:else}
      <p class="quiet" role="status">{t('正在载入…', 'Loading…')}</p>
    {/if}
    <div class="actions"><button onclick={() => dialog.close()}>{t('关闭', 'Close')}</button></div>
  {/if}
</dialog>

<style>
  .manage, input { margin-top: 12px; }
  .official-previews { width: min(660px, calc(100% - 32px)); padding: var(--inset); }
  .files { max-height: 46vh; overflow-y: auto; }
  .file { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; border-bottom: 1px solid var(--line); }
  .identity { flex: 1 1 16rem; overflow-wrap: anywhere; padding-block: 12px; }
  p, .file { margin-top: 8px; }
  .file button, .file span { margin-block: 8px; }
  .block { color: #8a2c24; }
  input { width: 100%; }
</style>
