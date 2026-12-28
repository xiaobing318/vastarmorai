<script lang="ts">
  import { onMount } from 'svelte';
  import { ApiError, type api, type Localize } from './api';
  import { libraryError, readMaterial, root, unknownWrite, writeMaterial } from './materials';
  import { validReceipt, validStage, type Receipt, type ReviewChunk } from './review-sheets';

  let { t, request, id, chunks, disabled, stale, oninvalid, onstaged, onfinish }: {
    t: Localize; request: typeof api; id: string; chunks?: ReviewChunk[]; disabled: boolean; stale: boolean;
    oninvalid: (chunk: ReviewChunk) => void; onstaged: () => void;
    onfinish: (receipt?: Receipt) => void;
  } = $props();
  const path = root + '/review-sheets';
  const operation = $derived(path + '/operations/' + encodeURIComponent(id));
  const controller = new AbortController(), {signal} = controller;
  let receipt = $state.raw<Receipt>(), failure = $state<unknown>(), busy = $state(false);
  let progress = $state(0), conflict = $state(false), digest = '';
  const staged = $derived(receipt?.state === 'staging' || receipt?.state === 'staged');
  const running = $derived(receipt?.state === 'queued' || receipt?.state === 'processing');
  const failed = $derived(receipt?.state === 'failed');
  const missing = $derived(failure instanceof ApiError && failure.status === 404 && !receipt);
  const blocked = $derived(stale || disabled || conflict);

  function store(reply: Receipt) {
    if (!validReceipt(id, reply, chunks)) throw new ApiError(0, 'materials_write_unknown', '');
    const closed = reply.state === 'aborted' || reply.state === 'expired';
    if (failed && (reply.sheetId !== receipt?.sheetId || (!closed && reply.state !== 'failed'))) {
      throw new ApiError(0, 'materials_write_unknown', '');
    }
    if (chunks && !progress) onstaged();
    if (chunks && (reply.state === 'staged' || reply.state === 'staging')) {
      if (reply.seq! < progress - 1 || reply.seq! > progress || (digest && reply.digest !== digest)) {
        throw new ApiError(0, 'materials_write_unknown', '');
      }
      progress = reply.seq! + 1;
      digest = reply.digest ?? '';
    }
    if (failed && closed) return onfinish();
    receipt = reply;
    if (reply.state === 'done') onfinish(reply);
  }

  async function lookup() {
    try {
      const reply = await readMaterial<Receipt>(request, operation, signal);
      if (!signal.aborted) store(reply);
    } catch (error) {
      if (!signal.aborted) {
        // A failed operation still blocks migration until its owner acknowledges it.
        if (!failed) receipt = undefined;
        failure = error;
      }
    }
  }

  async function run(action: 'send' | 'check' | 'abort') {
    if (busy || signal.aborted || (action === 'abort' && !staged && !failed)) return;
    busy = true;
    failure = undefined;
    try {
      if (action === 'check') return await lookup();
      if (action === 'abort') {
        const reply = await writeMaterial<Receipt>(request, operation + '/abort', {}, signal);
        if (!signal.aborted) store(reply);
        return;
      }
      if (!chunks || blocked || (receipt && !staged)) return await lookup();
      for (let i = progress; i < chunks.length; i++) {
        if (blocked) throw new ApiError(409, 'stale_revision', '');
        const chunk = chunks[i];
        const reply = await writeMaterial<Receipt>(request, path + '/stage', chunk, signal);
        signal.throwIfAborted();
        if (!validStage(chunk, reply)) throw new ApiError(0, 'materials_write_unknown', '');
        if (!i) onstaged();
        progress = i + 1;
        digest = reply.digest ?? '';
      }
      if (blocked || !digest) throw new ApiError(409, 'stale_revision', '');
      const reply = await writeMaterial<Receipt>(request, path + '/commit', { operationId: id, digest }, signal);
      if (!signal.aborted) store(reply);
    } catch (error) {
      if (signal.aborted) return;
      if (action === 'send' && chunks && !progress && error instanceof ApiError && error.status === 400) {
        oninvalid(chunks[0]);
        return;
      }
      failure = error;
      if (error instanceof ApiError && error.status === 409 && error.code !== 'materials_busy') conflict = true;
      // A response can be lost after any chunk or after commit. Resolve the exact id before offering a retry.
      await lookup();
      if (receipt && !failed && (unknownWrite(error) || running)) failure = undefined;
    } finally {
      busy = false;
    }
  }

  onMount(() => {
    void run(chunks ? 'send' : 'check');
    return () => controller.abort();
  });

  $effect(() => {
    if (!running || busy || failure) return;
    const timer = setTimeout(() => void run('check'), 2500);
    return () => clearTimeout(timer);
  });
</script>

<section class="submission" aria-label={t('审核回执', 'Review receipt')}>
  <p class="quiet">{t('操作编号', 'Operation ID')} · {id}</p>
  {#if busy && chunks && progress < chunks.length}
    <p role="status">{t('正在暂存', 'Staging')} {progress} / {chunks.length}</p>
  {:else if staged}
    <p role="status">{t('内容已暂存，尚未提交。', 'Decisions are staged and awaiting submission.')}
      {#if !chunks}
        {t('本页没有保留审核内容。请放弃暂存后重新核对。', 'Review content was cleared when you left. Discard the staged decisions to review again.')}
      {/if}
    </p>
  {:else if running}
    <p role="status">{receipt?.state === 'queued' ? t('已提交，正在排队。', 'Submitted and queued.') :
      t('正在处理，请勿重复提交。', 'Processing. Please do not submit again.')}</p>
  {:else if receipt}
    <p role="status">{receipt.state === 'expired' ? t('暂存已过期，请重新核对。', 'The draft expired. Review again.') :
      receipt.state === 'aborted' ? t('已放弃暂存。', 'Staged decisions discarded.') :
      t('处理失败，请核对原件和当前版本。', 'Processing failed. Check the original and current version.')} {receipt.message ?? ''}</p>
  {:else if busy}
    <p role="status">{t('正在核对回执…', 'Checking receipt…')}</p>
  {/if}
  {#if staged && (conflict || stale)}
    <p class="feedback warning" role="alert">{t('资料或审核权限已变化，请放弃暂存并重新核对。', 'The document or permissions changed. Discard the draft and review again.')}</p>
  {:else if failure}
    <p class="feedback error" role="alert">{missing
      ? t('未查到回执或无权查看。请核对资料状态，再决定是否重新审核。', 'Receipt unavailable or access denied. Check the document before reviewing again.')
      : libraryError(failure, t)}</p>
  {/if}
  <div class="actions">
    {#if staged}
      {#if chunks && !blocked}
        <button class="primary" disabled={busy} onclick={() => run('send')}>{t('继续提交', 'Resume submission')}</button>
      {/if}
      <button disabled={busy} onclick={() => run('abort')}>{t('放弃暂存', 'Discard staged decisions')}</button>
    {/if}
    {#if failed}
      <button class="primary" disabled={busy} onclick={() => run('abort')}>
        {t('确认失败并结束', 'Acknowledge failure and close')}
      </button>
    {/if}
    {#if running || staged || failed || !receipt}
      <button disabled={busy} onclick={() => run('check')}>{t('查询回执', 'Check receipt')}</button>
    {/if}
    {#if missing || receipt?.state === 'aborted' || receipt?.state === 'expired'}
      <button disabled={busy} onclick={() => onfinish()}>{t('返回资料列表', 'Back to documents')}</button>
    {/if}
  </div>
</section>

<style>
  section { padding: 14px; margin-block: 14px; background: var(--wash); border-radius: 8px; }
  p, .actions { margin-top: 8px; }
  .quiet { font-size: 13px; margin-top: 0; }
</style>
