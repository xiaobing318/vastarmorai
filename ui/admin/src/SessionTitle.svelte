<script lang="ts">
  import { tick } from 'svelte';
  import { ApiError, readableError, type Localize } from './api';
  import type { SessionRow } from './session-data';

  let { row, preview, readFullTitle, t = (_zh, en) => en }: {
    row: SessionRow; preview: string; readFullTitle: (id: string) => Promise<string>; t?: Localize;
  } = $props();
  let viewport: HTMLButtonElement;
  let text: HTMLSpanElement;
  let hoverPointer = $state<number | null>(null);
  let fullTitle = $state<string | null>(null);
  const pendingTitles = new WeakMap<SessionRow, Promise<string>>();
  let dialog = $state<HTMLDialogElement>();
  let dialogRecord = $state.raw<SessionRow | null>(null);
  let dialogTitle = $state<string | null>(null);
  let dialogError = $state<unknown>(null);
  let dialogRead = 0;

  function loadTitle(record: SessionRow) {
    const pending = pendingTitles.get(record);
    if (pending) return pending;
    const request = readFullTitle(record.id).finally(() => {
      if (pendingTitles.get(record) === request) pendingTitles.delete(record);
    });
    pendingTitles.set(record, request);
    return request;
  }

  function enter(event: PointerEvent) {
    if (event.pointerType === 'mouse' || (event.pointerType === 'pen' && !event.buttons)) {
      hoverPointer = event.pointerId;
    }
  }

  function leave(event: PointerEvent) {
    if (hoverPointer === event.pointerId) hoverPointer = null;
  }

  // Refreshes replace row objects. A new revision can change just the part beyond the preview.
  function sameTitle(record: SessionRow) {
    return row.id === record.id && row.revision === record.revision && row.title === record.title
      && row.titleTruncated === record.titleTruncated && row.titleMayBeTruncated === record.titleMayBeTruncated;
  }

  async function showTitle() {
    const record = row;
    const token = ++dialogRead;
    const hoveredTitle = dialogRecord ? null : fullTitle;
    dialogTitle = hoveredTitle;
    dialogError = null;
    dialogRecord = record;
    await tick();
    if (!dialog?.isConnected || token !== dialogRead) return;
    if (!dialog.open) dialog.showModal();
    if (hoveredTitle !== null) return;
    try {
      const title = await loadTitle(record);
      if (dialog?.open && token === dialogRead && sameTitle(record)) dialogTitle = title;
    } catch (error) {
      if (dialog?.open && token === dialogRead && sameTitle(record)) dialogError = error;
    }
  }

  function closed() {
    dialogRead++;
    if (dialogRecord) pendingTitles.delete(dialogRecord);
    dialogRecord = null;
    dialogTitle = null;
    dialogError = null;
    viewport?.focus({ preventScroll: true });
  }

  $effect(() => {
    if (dialogRecord && !sameTitle(dialogRecord)) void showTitle();
  });

  $effect(() => {
    if (hoverPointer === null || !preview) return;
    const record = row;
    const clip = viewport;
    const label = text;
    const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
    let timer: number | undefined;
    let animation: Animation | undefined;
    let distance = 0;
    let keepEnd = false;
    let active = 0;
    const observer = new ResizeObserver(() => updateScroll());

    function stop() {
      active++;
      window.clearTimeout(timer);
      observer.disconnect();
      animation?.cancel();
      animation = undefined;
      distance = 0;
      keepEnd = false;
      label.classList.remove('measure-title');
      fullTitle = null;
    }

    function updateScroll(replacingPreview = false) {
      // CSSOM width strings round very wide titles. Keep the layout geometry in local CSS pixels.
      const overflow = label.currentCSSZoom
        ? (label.getBoundingClientRect().width - clip.getBoundingClientRect().width) / label.currentCSSZoom
        : label.offsetWidth - clip.offsetWidth;
      const next = Math.max(0, overflow);
      const progress = animation?.effect?.getComputedTiming().progress ?? 0;
      // Keep the last glyph visible after a resize. New text continues from the old offset.
      keepEnd = !replacingPreview && (keepEnd || progress === 1);
      if (next === distance) return;
      const offset = keepEnd ? next : progress * distance;
      animation?.cancel();
      animation = undefined;
      distance = next;
      if (!distance) return;
      animation = label.animate(
        [{ transform: 'translateX(0)' }, { transform: `translateX(${-distance}px)` }],
        { duration: distance * 1000 / 50, easing: 'linear', fill: 'forwards' }
      );
      animation.currentTime = Math.min(offset, distance) * 1000 / 50;
    }

    async function start(current: number) {
      label.classList.add('measure-title');
      updateScroll();
      // Text can change size even when the viewport stays at its 24rem cap.
      observer.observe(clip);
      observer.observe(label);
      if (record.titleMayBeTruncated) {
        try {
          const title = await loadTitle(record);
          if (active !== current) return;
          fullTitle = title;
          await tick();
          if (active === current) updateScroll(true);
        } catch {
          // The preview remains readable. A later hover can retry.
        }
      }
    }

    function schedule() {
      stop();
      if (reducedMotion.matches) return;
      const current = active;
      timer = window.setTimeout(() => void start(current), 300);
    }

    reducedMotion.addEventListener('change', schedule);
    schedule();
    return () => {
      reducedMotion.removeEventListener('change', schedule);
      stop();
    };
  });
</script>

<button type="button" class="session-title-button session-title-viewport" bind:this={viewport}
  aria-haspopup="dialog" aria-label={t('查看完整标题', 'View full title') + ' · ' + preview}
  onpointerenter={enter} onpointerleave={leave} onpointercancel={leave} onclick={showTitle}>
  <span class="session-title-text" bind:this={text}>{fullTitle ?? preview}</span>
</button>

{#if dialogRecord}
  <dialog class="account-dialog session-full-title" bind:this={dialog}
    aria-label={t('完整会话标题', 'Full session title')} onclose={closed}>
    <h2>{t('完整会话标题', 'Full session title')}</h2>
    {#if dialogTitle !== null}
      <p class="session-full-title-value">{dialogTitle}</p>
    {:else if dialogError}
      <div role="alert" class="feedback warning">
        {#if dialogError instanceof ApiError && dialogError.code === 'archive_format_unsupported'}
          {t('此版本需要使用全新的会话状态目录。', 'Use a new state directory for this archive version.')}
        {:else if dialogError instanceof ApiError && dialogError.status === 404}
          {t('这段会话已被删除。', 'This session was deleted.')}
        {:else}
          {readableError(dialogError, t)}
          <button type="button" onclick={showTitle}>{t('重试', 'Retry')}</button>
        {/if}
      </div>
    {:else}
      <p role="status">{t('正在读取完整标题…', 'Loading full title…')}</p>
    {/if}
    <div class="actions"><button type="button" onclick={() => dialog?.close()}>{t('关闭', 'Close')}</button></div>
  </dialog>
{/if}

<style>
  .session-title-button {
    padding: 0;
    border: 0;
    border-radius: 2px;
    color: inherit;
    background: transparent;
    font: inherit;
    text-align: start;
  }
  .session-title-button:hover:not(:disabled) { background: transparent; color: var(--green); }
  .session-full-title { font-weight: normal; text-align: start; }
  .session-full-title-value {
    max-height: 58vh;
    overflow: auto;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
  }
</style>
