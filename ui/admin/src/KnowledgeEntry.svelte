<script lang="ts">
  import { onMount } from 'svelte';
  import { ApiError, adminApiPrefix, knowledgeRoot as root, type api, type Localize } from './api';
  import { approvalLabel, unverifiedCount, caption, deferredReason, proofLabel, proofState, type Proof, skipNote, skippedLocations, type EntryDetail } from './knowledge';
  import { readMaterial, writeMaterial, unknownWrite, libraryError, type Edition } from './materials';
  import MaterialProcessing from './MaterialProcessing.svelte';
  import MaterialEvidence from './MaterialEvidence.svelte';
  import MaterialDownload from './MaterialDownload.svelte';

  type Decision = { action: 'reprocess' | 'withdraw' | 'approve' | 'reject' | 'revoke';
    fragment?: number; fact?: number; text?: string; kind?: Proof['kind']; locator?: string };

  let { t, request, id, revision, active, disabled, waiting, onclose, onsubmit }: {
    t: Localize; request: typeof api; id: string; revision: string; active?: Edition; disabled: boolean; waiting: boolean;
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
  const controlsDisabled = $derived(disabled || submitting || stale || unknownWrite(writeError) || item?.restricted || !!item?.restriction);

  const heldApproval = $derived(decision?.action === 'approve' && decision.fragment !== undefined &&
    !!item?.fragments[decision.fragment]?.frameSafety);

  function reviewLabel(action: Decision['action'], held: boolean) {
    if (action !== 'approve') return caption(action, t);
    return held ? t('记录核准', 'Record approval') : t('确认并发布', 'Approve and publish');
  }

  async function load() {
    read = undefined;
    writeError = error = null;
    missing = false;
    try {
      const result = await readMaterial<{ revision: string; entry: EntryDetail }>(request, root + '/entry?' + new URLSearchParams({ id }), signal);
      if (!signal.aborted) {
        if (result.entry?.id !== id) throw new ApiError(409, 'materials_entry_mismatch', '');
        read = result;
        const parts = result.entry.fragments;
        const first = parts.findIndex(part => part.proofs?.some(proof => proofState(proof) === 'pending') ?? part.pending?.length);
        index = first >= 0 ? first : Math.max(0, parts.findIndex(part => part.unreviewedText?.length || unverifiedCount(part)));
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
    if (controlsDisabled || (next.action === 'reprocess' && waiting)) return;
    decision = next;
    writeError = null;
    confirm.showModal();
  }

  async function send() {
    if (!decision || !item || controlsDisabled || (decision.action === 'reprocess' && waiting)) return;
    submitting = true;
    writeError = null;
    const { action, fragment, fact, kind } = decision;
    try {
      await writeMaterial(request, root + '/action', { id, revision, action, fragment, fact, kind }, signal);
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
    {#if error || stale || unknownWrite(writeError)}
      <p class="feedback warning" role="alert">
        {error || writeError ? libraryError(error || writeError, t) : t('资料版本已变化，请重新载入后核对。', 'The library changed. Reload before reviewing.')}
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
        <button disabled={controlsDisabled || waiting} onclick={() => ask({ action: 'reprocess' })}>{caption('reprocess', t)}</button>
        <button disabled={controlsDisabled} onclick={() => ask({ action: 'withdraw' })}>{caption('withdraw', t)}</button>
      </div>
      {#if waiting}
        <p class="feedback warning">{t('处理任务中有待理解的新件。请在该任务中核查原件并选择重试。', 'An import is waiting for analysis. Review the exact original and retry it in Processing jobs.')}</p>
      {:else if item.summaryDisposition === 'waiting'}
        <p class="feedback warning">{t('待人工核查。此前未获得有效摘要，核查原件后可选择「重新理解」。',
          'Manual review needed. No usable summary was returned. Review the original before choosing Reanalyze.')}</p>
      {:else if item.summaryDisposition === 'retained'}
        <p class="feedback warning">{t('已保留原结果。上次重新理解未发现有效信息，核查原件后可再次选择「重新理解」。',
          'Previous analysis kept. The last attempt found no information. Review the original before choosing Reanalyze again.')}</p>
      {/if}
      {#if !fragment && (item.state === 'skipped' || item.state === 'pending')}
        <p class="feedback warning">{item.state === 'skipped'
          ? t('已跳过。模型判定各位置均无有效信息，仅保留原件。可核查后重新理解。', 'Skipped. The model found no information in any segment. Only the original remains. Review it before reanalyzing.')
          : t('待理解。仅保留原件，尚无可用于问答的理解副本。', 'Pending analysis. Only the original is stored. No analysis is available for answers.')}</p>
      {/if}
      {#if item.skipped?.length}
        <details>
          <summary>{t('已理解', 'Analyzed')} {item.fragments.length} · {t('未完成或跳过位置', 'Incomplete or skipped locations')} {item.skipped.length}</summary>
          <p class="quiet">{t('这些位置没有有效说明，不参与问答。', 'These locations have no usable analysis and are excluded from answers.')}</p>
          <ul>
            {#each skippedLocations(item) as part}
              <li>{part.location} · {skipNote(part, t)}</li>
            {/each}
          </ul>
        </details>
      {/if}
      <details>
        <summary>{t('原件与处理信息', 'Original and processing details')}</summary>
        <p class="mono">SHA-256 {item.digest}</p>
        <p class="mono">{t('模型指纹', 'Model fingerprint')} · {item.model || t('无记录', 'Not recorded')}</p>
        {#if item.executionProcessor}<p class="mono">{t('执行指纹', 'Execution fingerprint')} · {item.executionProcessor}</p>{/if}
        {#if item.processor}<p class="mono">{t('处理指纹', 'Processor fingerprint')} · {item.processor}</p>{/if}
        {#each item.relatedDigests ?? [] as related}
          <p>{related.name} · <span class="mono">{related.digest}</span></p>
          {#if related.digest && active?.version === item.version}
            <MaterialDownload {t} {request} {revision} edition={active} sha256={related.digest} />
          {/if}
        {/each}
      </details>
      <MaterialProcessing {t} {item} />
      {#if item.overview && (item.fragments.length > 1 || item.overview !== fragment?.summary)}
        <h3>{t('全文理解', 'Document analysis')}</h3>
        <p class="transcript">{item.overview}</p>
      {/if}
      {#if fragment}
        <label class="field">{t('核对片段', 'Review segment')} · {index + 1} / {item.fragments.length}
          <select bind:value={index}>
            {#each item.fragments as part, i}
              <option value={i}>
                {i + 1} · {part.location}
                {#if part.unreviewedText?.length} · {t('待补原文', 'Unreviewed text')} {part.unreviewedText.length}{/if}
                {#if unverifiedCount(part)} · {t('待补复核', 'Awaiting verification')} {unverifiedCount(part)}{/if}
                {#if part.frameSafety} · {t('暂停公开', 'Not public')}{/if}
                {#if part.proofs}
                  · {t('待审核', 'Pending')} {part.proofs.filter(proof => proofState(proof) === 'pending').length}
                {:else if part.approved?.length} · {t('已核准', 'Approved')} {part.approved.length}{/if}
                {#if !part.proofs && part.pending?.length} · {t('待审核', 'Pending')} {part.pending.length}{/if}
              </option>
            {/each}
          </select>
        </label>
        {#key index}
          {@const excerpts = fragment.facts?.filter(fact => !fragment.approved?.includes(fact))}
          {#if fragment.frameSafety}
            <p class="feedback warning frame-hold" role="status">
              {fragment.frameSafety === 'blocked'
                ? t('此位置或同一画面内的其他内容未通过安全审核。', 'This segment or another part of the same frame failed safety review.')
                : t('此位置或同一画面内的其他内容尚未确认安全。', 'Safety is unconfirmed for this segment or another part of the same frame.')}
              {t('仅记录人工核准，当前仍不公开。', 'Manual approval records the decision only. This segment remains unavailable for public answers.')}
            </p>
          {/if}
          <div class="compare">
            <section>
              <h3>{t('原本', 'Original')} · {fragment.location}</h3>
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
              {#if !fragment.frameSafety}
                <p class="quiet">{t('原文、原生记录和模型说明仅供核对。问答只引用审核通过且符合公开条件的证据。', 'Use source text, native records and analysis for review. Answers cite only approved evidence cleared for public use.')}</p>
              {/if}
              {#if !fragment.proofs && excerpts?.length}
                <details open>
                  <summary>{t('原文摘录', 'Source passages')} · {excerpts.length}</summary>
                  <ul>{#each excerpts as fact}<li class="transcript">{fact}</li>{/each}</ul>
                </details>
              {/if}
            </section>
          </div>
          <MaterialEvidence {t} part={fragment} disabled={!!controlsDisabled} held={!!fragment.frameSafety}
            onreview={(action, proof, text) => ask({ action, fragment: index, kind: proof.kind, fact: proof.index, text,
              locator: fragment.location + ' · ' + proofLabel(proof, t) })} />
          {#if !fragment.proofs && fragment.pending?.length}
            <h3>{t('待审核', 'Pending review')} · {fragment.pending.length}</h3>
            {#each fragment.pending as text, i}
              {@const reason = deferredReason(fragment, text)}
              <div class="decision">
                <div class="claim">
                  <p class="transcript">{text}</p>
                  {#if reason}<p class="feedback warning">{t('暂缓核准', 'Approval deferred')} · {reason}</p>{/if}
                </div>
                <div class="actions compact">
                  <button disabled={controlsDisabled} onclick={() => ask({action: 'reject', fragment: index, fact: i, text})}>{caption('reject', t)}</button>
                  <button disabled={controlsDisabled} onclick={() => ask({action: 'approve', fragment: index, fact: i, text})}>{reviewLabel('approve', !!fragment.frameSafety)}</button>
                </div>
              </div>
            {/each}
          {/if}
          {#if !fragment.proofs && fragment.approved?.length}
            <h3>{t('已核准事实', 'Approved facts')} · {fragment.approved.length}</h3>
            {#each fragment.approved as text, i}
              <div class="decision">
                <div class="claim">
                  <strong>{approvalLabel(fragment.automatic?.includes(text) ?? false, t)}</strong>
                  <p class="transcript">{text}</p>
                </div>
                <button disabled={controlsDisabled} onclick={() => ask({action: 'revoke', fragment: index, fact: i, text})}>{caption('revoke', t)}</button>
              </div>
            {/each}
          {/if}
          {#if !fragment.proofs && (fragment.rejected?.length || fragment.revoked?.length)}
            <details>
              <summary>{t('已拒绝或撤销', 'Rejected or revoked')}</summary>
              <ul>{#each [...(fragment.rejected ?? []), ...(fragment.revoked ?? [])] as fact}<li>{fact}</li>{/each}</ul>
            </details>
          {/if}
        {/key}
      {:else if item.state !== 'pending' && item.state !== 'skipped'}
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
    <h2 id="decision-title">{reviewLabel(decision.action, heldApproval)}</h2>
    <p class="impact">{item?.name}{#if decision.locator} · {decision.locator}{/if}{#if decision.text} · {decision.text}{/if}</p>
    <p class="quiet">
      {#if stale}
        {t('资料版本已变化，请返回重新核对。', 'The library changed. Go back and review again.')}
      {:else if decision.action === 'withdraw'}
        {t('撤下后，当前和保留版本都将停止引用该资料及其关联结论。用户将无法重新加载预览，已发到浏览器的画面无法收回。',
          'Withdrawal restricts this material and dependent claims in the active and retained versions. Users cannot reload its previews. Images already sent to a browser cannot be recalled.')}
      {:else if decision.action === 'reprocess'}
        {t('后台会使用当前模型重新分析原件。', 'The current model will analyze this original again.')}
      {:else if heldApproval}
        {t('仅记录人工核准，当前仍不公开。核准不能解除此位置或同一画面的安全限制。',
          'This records manual approval only. The fact remains unavailable for public answers. Approval cannot lift a safety restriction on this segment or frame.')}
      {:else if decision.action === 'approve'}
        {t('请核对原件、型号、单位及适用条件。核准的事实还须符合公开条件，才能用于问答。',
          'Check the source, model, unit and scope. Approved facts must also pass the checks for public use.')}
      {:else}
        {t('该事实将不能用于回答。', 'This fact will be excluded from answers.')}
      {/if}
    </p>
    {#if writeError}<p class="feedback error" role="alert">{libraryError(writeError, t)}</p>{/if}
    <div class="actions">
      <button disabled={submitting} onclick={() => confirm.close()}>{t('取消', 'Cancel')}</button>
      <button class="primary" disabled={controlsDisabled || (decision.action === 'reprocess' && waiting)} onclick={send}>{reviewLabel(decision.action, heldApproval)}</button>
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
  .claim { flex: 1 1 18rem; min-width: 0; }
  .claim strong { color: var(--green); font-size: 13px; }
  .claim .feedback { margin-top: 6px; }
  .decision .actions { margin: 0; }
  ul { margin: 8px 0; padding-left: 20px; }
  @media (max-width: 680px) {
    .compare { grid-template-columns: minmax(0, 1fr); }
  }
</style>
