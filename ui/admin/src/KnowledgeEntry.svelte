<script lang="ts">
  import { onMount } from 'svelte';
  import { adminApiPrefix, knowledgeRoot as root, type api, type Localize } from './api';
  import { caption, type EntryDetail } from './knowledge';
  import { libraryError, type Edition } from './materials';
  import MaterialDownload from './MaterialDownload.svelte';

  type Decision = { action: 'reprocess' | 'withdraw' | 'approve' | 'reject' | 'revoke';
    fragment?: number; fact?: number; text?: string };

  let { t, request, id, revision, active, disabled, onclose, onsubmit }: {
    t: Localize; request: typeof api; id: string; revision: string; active?: Edition; disabled: boolean;
    onclose: () => void; onsubmit: (action: string) => void;
  } = $props();
  let dialog: HTMLDialogElement, confirm: HTMLDialogElement;
  const controller = new AbortController(), { signal } = controller;
  let read = $state.raw<{ revision: string; entry: EntryDetail }>();
  let error = $state<unknown>(null), writeError = $state<unknown>(null);
  let submitting = $state(false), decision = $state.raw<Decision>();
  let index = $state(0), missing = $state(false);
  const item = $derived(read?.entry);
  const original = $derived(adminApiPrefix + root + '/original?' + new URLSearchParams({ id, revision }));
  const stale = $derived(read && read.revision !== revision);
  const controlsDisabled = $derived(disabled || submitting || stale || item?.restricted || !!item?.restriction);

  async function load() {
    read = undefined;
    error = null;
    missing = false;
    try {
      const result = await request<{ revision: string; entry: EntryDetail }>(root + '/entry?' + new URLSearchParams({ id }),
        'GET', undefined, signal);
      if (!signal.aborted) {
        read = result;
        index = Math.max(0, result.entry.fragments.findIndex(part => part.pending?.length));
      }
    } catch (e) {
      if (!signal.aborted) error = e;
    }
  }

  onMount(() => {
    dialog.showModal();
    void load();
    return () => controller.abort();
  });

  function ask(next: Decision) {
    if (controlsDisabled) return;
    decision = next;
    writeError = null;
    confirm.showModal();
  }

  async function send() {
    if (!decision || !item || controlsDisabled) return;
    submitting = true;
    writeError = null;
    const { action, fragment, fact } = decision;
    try {
      await request(root + '/action', 'POST', { id, revision, action, fragment, fact }, signal);
      if (!signal.aborted) {
        confirm.close();
        dialog.close();
        onsubmit(action);
      }
    } catch (e) {
      if (!signal.aborted) writeError = e;
    } finally {
      submitting = false;
    }
  }
</script>

<dialog class="account-dialog pair" aria-labelledby="pair-title" bind:this={dialog} {onclose}>
  <header>
    <h2 id="pair-title">{item?.name ?? t('资料详情', 'Document')}</h2>
    <button onclick={() => dialog.close()}>{t('关闭', 'Close')}</button>
  </header>
  <article>
    {#if error || stale}
      <p class="feedback warning" role="alert">
        {error ? libraryError(error, t) : t('资料版本已变化，请重新载入后核对。', 'The library changed. Reload before reviewing.')}
        <button class="text-action" onclick={load}>{t('重新载入', 'Reload')}</button>
      </p>
    {:else if item}
      {@const fragment = item.fragments[index]}
      <div class="quiet">{t('后台录入', 'Imported')} · {item.dataset} · {t('版本', 'Version')} {item.version}</div>
      {#if item.restriction || item.restricted}
        <p class="feedback warning" role="status">{t('已受限，存档仅供核对。', 'Restricted. This archive is for review only.')} {item.restriction}</p>
      {/if}
      <div class="actions">
        {#if item.digest && active?.version === item.version}
          <MaterialDownload {t} {request} {revision} edition={active} sha256={item.digest} />
        {/if}
        <button disabled={controlsDisabled} onclick={() => ask({ action: 'reprocess' })}>{caption('reprocess', t)}</button>
        <button disabled={controlsDisabled} onclick={() => ask({ action: 'withdraw' })}>{caption('withdraw', t)}</button>
      </div>
      <details>
        <summary>{t('原件与处理信息', 'Original and processing details')}</summary>
        <p class="mono">SHA-256 {item.digest}</p>
        <p>{t('模型', 'Model')} · {item.model ? 'SmartXH · ' + item.model.slice(0, 8) : t('尚未处理', 'Not processed')}</p>
        {#each item.relatedDigests ?? [] as related}
          <p>{related.name} · <span class="mono">{related.digest}</span></p>
          {#if related.digest && active?.version === item.version}
            <MaterialDownload {t} {request} {revision} edition={active} sha256={related.digest} />
          {/if}
        {/each}
      </details>
      {#if item.overview}
        <h3>{t('全文理解', 'Document analysis')}</h3>
        <p class="transcript">{item.overview}</p>
      {/if}
      {#if fragment}
        <label class="field">{t('核对片段', 'Review segment')} · {index + 1} / {item.fragments.length}
          <select bind:value={index}>
            {#each item.fragments as part, i}
              <option value={i}>
                {i + 1} · {part.location}
                {#if part.pending?.length} · {t('待审核', 'Pending')} {part.pending.length}{/if}
              </option>
            {/each}
          </select>
        </label>
        {#key index}
          <div class="compare">
            <section>
              <h3>{t('原本', 'Original')}</h3>
              {#if /\.(png|jpe?g)$/i.test(item.name) && !missing}
                <img src={original + '&inline=1'} alt={t('原图预览', 'Original image preview')}
                  onerror={() => missing = true} />
              {/if}
              {#if fragment.text}<p class="transcript">{fragment.text}</p>{/if}
              {#if fragment.visual && (!/\.(png|jpe?g)$/i.test(item.name) || missing)}
                <p class="quiet">{t('此片段含图像，请下载原件按片段位置核对。', 'This segment contains an image. Download the original to review it at this location.')}</p>
              {/if}
              {#if fragment.records?.length}
                <details>
                  <summary>{t('原始记录', 'Source records')} · {fragment.records.length}</summary>
                  <pre>{JSON.stringify(fragment.records, null, 2)}</pre>
                </details>
              {/if}
            </section>
            <section>
              <h3>{t('理解副本', 'Analysis')}</h3>
              <p class="transcript">{fragment.summary || t('尚无模型说明。', 'No model analysis yet.')}</p>
              {#if fragment.uncertain}
                <p class="feedback warning">{t('待核实', 'Uncertain')} · {fragment.uncertain}</p>
              {/if}
              <p class="quiet">{t('模型说明用于检索。只有已核实的事实和记录可用于回答。', 'Analysis helps retrieval. Answers use verified facts and records only.')}</p>
              {#if fragment.facts?.length}
                <details open>
                  <summary>{t('可回答事实', 'Verified facts')} · {fragment.facts.length}</summary>
                  <ul>{#each fragment.facts as fact}<li>{fact}</li>{/each}</ul>
                </details>
              {/if}
            </section>
          </div>
          {#if fragment.pending?.length}
            <h3>{t('待审核', 'Pending review')} · {fragment.pending.length}</h3>
            {#each fragment.pending as text, i}
              <div class="decision">
                <span>{text}</span>
                <div class="actions compact">
                  <button disabled={controlsDisabled} onclick={() => ask({action: 'reject', fragment: index, fact: i, text})}>{caption('reject', t)}</button>
                  <button disabled={controlsDisabled} onclick={() => ask({action: 'approve', fragment: index, fact: i, text})}>{caption('approve', t)}</button>
                </div>
              </div>
            {/each}
          {/if}
          {#if fragment.approved?.length}
            <h3>{t('人工核准', 'Manually approved')}</h3>
            {#each fragment.approved as text, i}
              <div class="decision">
                <span>{text}</span>
                <button disabled={controlsDisabled} onclick={() => ask({action: 'revoke', fragment: index, fact: i, text})}>{caption('revoke', t)}</button>
              </div>
            {/each}
          {/if}
          {#if fragment.rejected?.length || fragment.revoked?.length}
            <details>
              <summary>{t('已拒绝或撤销', 'Rejected or revoked')}</summary>
              <ul>{#each [...(fragment.rejected ?? []), ...(fragment.revoked ?? [])] as fact}<li>{fact}</li>{/each}</ul>
            </details>
          {/if}
        {/key}
      {:else}
        <p class="quiet">{t('没有可供核对的片段。', 'No segments available for review.')}</p>
      {/if}
    {:else}
      <p class="center-state" role="status">{t('正在载入…', 'Loading…')}</p>
    {/if}
  </article>
</dialog>

<dialog class="account-dialog" aria-labelledby="decision-title" bind:this={confirm}
  oncancel={event => { if (submitting) event.preventDefault(); }}>
  {#if decision}
    <h2 id="decision-title">{caption(decision.action, t)}</h2>
    <p class="impact">{item?.name}{#if decision.text} · {decision.text}{/if}</p>
    <p class="quiet">
      {#if stale}
        {t('资料版本已变化，请返回重新核对。', 'The library changed. Go back and review again.')}
      {:else if decision.action === 'withdraw'}
        {t('撤下后，当前和保留版本都将停止引用该资料及其关联结论。', 'Withdrawal restricts this material and dependent claims in the active and retained versions.')}
      {:else if decision.action === 'reprocess'}
        {t('后台会使用当前模型重新分析原件。', 'The current model will analyze this original again.')}
      {:else if decision.action === 'approve'}
        {t('请核对原件、型号、单位及适用条件。核准后，该事实可用于公开问答。', 'Check the source, model, unit and scope. Approval allows this fact in public answers.')}
      {:else}
        {t('该事实将不能用于回答。', 'This fact will be excluded from answers.')}
      {/if}
    </p>
    {#if writeError}<p class="feedback error" role="alert">{libraryError(writeError, t)}</p>{/if}
    <div class="actions">
      <button disabled={submitting} onclick={() => confirm.close()}>{t('取消', 'Cancel')}</button>
      <button class="primary" disabled={controlsDisabled} onclick={send}>{caption(decision.action, t)}</button>
    </div>
  {/if}
</dialog>

<style>
  dialog { overflow-wrap: anywhere; }
  .pair { width: min(960px, calc(100% - 24px)); max-height: 89vh; padding: 0; }
  header, .decision { display: flex; gap: 12px; align-items: center; justify-content: space-between; }
  header, article { padding: 18px var(--inset); }
  header { position: sticky; top: 0; z-index: 1; background: white; border-bottom: 1px solid var(--line); }
  header button { flex: none; }
  article { font-size: 14px; line-height: 1.65; }
  details, h3, label, .compare, .account-dialog > .quiet { margin-top: 14px; }
  summary { color: var(--green); }
  .mono { font-size: 13px; }
  .compare { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); border: 1px solid var(--line); border-radius: 8px; }
  section { padding: 14px; max-height: 48vh; overflow: auto; }
  section h3 { margin: 0 0 7px; }
  section + section { background: #f7faf7; }
  .transcript, pre { white-space: pre-wrap; }
  img { width: 100%; height: auto; max-height: 40vh; object-fit: contain; }
  .decision { margin-top: 12px; padding-top: 12px; border-top: 1px solid var(--line); flex-wrap: wrap; }
  .decision .actions { margin: 0; }
  ul { margin: 8px 0; padding-left: 20px; }
  @media (max-width: 680px) {
    .compare { grid-template-columns: minmax(0, 1fr); }
  }
</style>
