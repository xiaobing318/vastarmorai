<script lang="ts">
  import { onMount } from 'svelte';
  import { knowledgeRoot, type api, type Localize } from './api';
  import { locationLabel, type ImportWait, type OfficialWait } from './knowledge';
  import { readMaterial, writeMaterial, unknownWrite, libraryError, root, type Edition, type MaterialDetail } from './materials';
  import { download } from './material-download';
  import MaterialDownload from './MaterialDownload.svelte';

  let { t, request, target, stale, disabled, onclose }: {
    t: Localize; request: typeof api; stale: boolean; disabled: boolean;
    target: ({ wait: ImportWait; jobId: string } | { wait: OfficialWait; edition: Edition }) & { revision: string };
    onclose: (submitted: boolean) => void;
  } = $props();

  let dialog: HTMLDialogElement;
  interface Attachment { position: number; attachment: string }
  let original = $state.raw<MaterialDetail>();
  let images = $state.raw<Attachment[]>(), imageError = $state<unknown>();
  let transfer = $state.raw<AbortController>();
  let failure = $state<unknown>(), busy = $state(false);
  const wait = $derived(target.wait);
  const skipped = $derived('skipped' in wait && wait.skipped);
  const web = $derived('jobId' in target && (target.wait.web ?? /^https:\/\/|\.html?$/i.test(target.wait.name)));
  const blocked = $derived(disabled || stale || busy || unknownWrite(failure) || ('edition' in target && !original));
  const controller = new AbortController(), { signal } = controller;

  $effect(() => {
    if (stale) transfer?.abort();
  });

  async function listImages() {
    if (!('jobId' in target) || !web || stale) return;
    imageError = undefined;
    const body = { id: target.jobId, waitId: target.wait.id, revision: target.revision };
    try {
      const result = await readMaterial<{ items: Attachment[] }>(request, knowledgeRoot + '/waiting-attachments', signal, body);
      if (result.items.some(item => !Number.isSafeInteger(item.position) || item.position < 1 ||
          !/^[0-9a-f]{32}$/.test(item.attachment))) throw Error('Invalid attachment');
      if (!signal.aborted) images = result.items;
    } catch (e) {
      if (!signal.aborted) imageError = e;
    }
  }

  onMount(() => {
    dialog.showModal();
    if (web) void listImages();
    if ('edition' in target) {
      const { edition, revision, wait: { path } } = target;
      const query = new URLSearchParams({ version: String(edition.version), revision, path });
      readMaterial<MaterialDetail>(request, root + '/document?' + query, signal)
        .then(result => {
          if (result.path !== path) throw Error('Wrong original');
          if (!signal.aborted) original = result;
        })
        .catch(error => { if (!signal.aborted) failure = error; });
    }
    return () => controller.abort();
  });

  function finish(submitted: boolean) {
    dialog.close();
    onclose(submitted);
  }

  async function act(retry: boolean, attachment?: string) {
    if (blocked) return;
    failure = undefined;
    busy = true;
    const binding = { revision: target.revision, waitId: wait.id };
    try {
      if ('jobId' in target) {
        const body = { ...binding, id: target.jobId };
        if (!retry) {
          transfer = new AbortController();
          return await download(request, AbortSignal.any([signal, transfer.signal]), { ...body, attachment });
        }
        await writeMaterial(request, knowledgeRoot + '/control', { ...body, action: 'retry' }, signal);
      } else {
        await writeMaterial(request, knowledgeRoot + '/official-retry', { ...binding, path: target.wait.path }, signal);
      }
      if (!signal.aborted) finish(true);
    } catch (error) {
      if (!signal.aborted && !transfer?.signal.aborted) failure = error;
    } finally {
      transfer = undefined;
      busy = false;
    }
  }
</script>

<dialog class="account-dialog analysis-check" aria-labelledby="check-title" bind:this={dialog}
  oncancel={event => { event.preventDefault(); if (!busy) finish(false); }}>
  <h2 id="check-title">{t('核查原件', 'Review original')}</h2>
  <p><strong>{wait.name}</strong> · {locationLabel(wait, t)}</p>
  <p class="quiet">{skipped
    ? t('已跳过。模型判定整份资料无有效信息，未生成理解副本。', 'Skipped. The model found no information to analyze and generated no analysis.')
    : wait.reason === 'isolated'
    ? t('待理解。隔离后无可用摘要，请核查原件。', 'Pending analysis. No usable summary remains after filtering. Review the original.')
    : t('待理解。未获得有效摘要，自动重试已结束。', 'Pending analysis. No usable summary was returned. Automatic retries have stopped.')}
    {t('已尝试', 'Attempts')} {wait.attempts}</p>
  {#if stale}
    <p class="feedback warning" role="alert">{t('资料或任务已变化，请返回重新核查。', 'The material or job has changed. Go back and check again.')}</p>
  {:else}
    {#if 'jobId' in target}
      <p class="quiet">SHA-256 · {target.wait.digest}</p>
      <button class="text-action" disabled={blocked} onclick={() => act(false)}>{t('下载待核原件', 'Download original for review')}</button>
      {#if web}
        {#if imageError}
          <p class="feedback error" role="alert">{libraryError(imageError, t)}
            <button class="text-action" disabled={blocked} onclick={listImages}>{t('重新读取插图', 'Reload images')}</button>
          </p>
        {:else if !images}
          <p role="status">{t('正在读取网页插图…', 'Loading web images…')}</p>
        {:else if images.length}
          <div class="actions">
            {#each images as image}
              <button class="text-action" disabled={blocked} onclick={() => act(false, image.attachment)}>
                {t('下载网页插图', 'Download web image')} {image.position}
              </button>
            {/each}
          </div>
        {/if}
      {/if}
    {:else if original}
      <p class="quiet">{original.path}</p>
      {#if original.body}<pre>{original.body}</pre>{/if}
      {#each original.assets as asset}
        <p class="quiet">{asset.url}</p>
        <MaterialDownload {t} {request} revision={target.revision} edition={target.edition} sha256={asset.sha256} disabled={busy} />
      {/each}
    {:else if !failure}
      <p role="status">{t('正在读取原件…', 'Loading original…')}</p>
    {/if}
    <p>{t('仅重新处理这一份资料。仍缺少有效摘要时，最多再自动重试两次。',
      'Only this material will be processed again, with up to two automatic retries if a usable summary is still missing.')}</p>
    {#if failure}<p class="feedback error" role="alert">{libraryError(failure, t)}</p>{/if}
  {/if}
  <div class="actions">
    <button disabled={busy} onclick={() => finish(false)}>{t('返回', 'Back')}</button>
    <button class="primary" disabled={blocked} onclick={() => act(true)}>
      {skipped ? t('确认重新理解', 'Confirm reanalysis') : t('确认重试', 'Confirm retry')}
    </button>
  </div>
</dialog>

<style>
  dialog.analysis-check { width: min(640px, calc(100% - 28px)); padding: var(--inset); overflow-wrap: anywhere; }
  p { margin-top: 10px; }
  pre { white-space: pre-wrap; max-height: 22vh; overflow: auto; }
</style>
