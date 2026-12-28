<script lang="ts">
  import { showMore } from './material-pages';
  import { untrack } from 'svelte';
  import type { Localize } from './api';
  import { approvalLabel, caption, confirmationReason, gapAction, gapReason, rangeLabel, textGaps, unverifiedCount, proofLabel, proofResult, reviewRows,
    unverifiedRows, type Evidence, type Occurrence } from './knowledge';
  import { displayEffort, stageLabel } from './material-settings';
  import { label, stages } from './materials';

  let { t, part, disabled = false, held = false, onreview, sourceRecord }: {
    t: Localize; part: Evidence; disabled?: boolean; held?: boolean;
    sourceRecord?: number;
    onreview?: (action: 'approve' | 'reject' | 'revoke', ref: Occurrence, text: string) => void;
  } = $props();
  const levels = [...stages, 'confirm'] as const;
  const rows = $derived(reviewRows(part));
  const gaps = $derived(textGaps(part));
  const incomplete = $derived(unverifiedCount(part, rows.length));
  const unverified = $derived(incomplete ? unverifiedRows(part) : []);
  const unsent = $derived(sourceRecord === undefined ? unverified :
    unverified.filter(({ref}) => ref.kind === 'record' && ref.index === sourceRecord));
  const missing = $derived(sourceRecord === undefined ? incomplete : unsent.length);
  let unsentLimit = $state(20);
  const states = ['pending', 'approved', 'rejected'] as const;
  let filter = $state(untrack(() => rows.some(row => row.state === 'pending') ? 'pending' : ''));
  let limit = $state(20);
  const visible = $derived(sourceRecord !== undefined
    ? rows.filter(({proof}) => proof.kind === 'record' && proof.index === sourceRecord)
    : filter ? rows.filter(row => row.state === filter) : rows);
</script>

{#if part.actualByStage || part.confirmReason}
  <div class="levels">
    <strong>{t('实际推理强度', 'Reasoning effort used')}</strong>
    {#each levels as stage}
      {#if part.actualByStage?.[stage] !== undefined}
        <span>{stageLabel(stage, t)} · {displayEffort(part.actualByStage[stage], t)}</span>
      {/if}
    {/each}
    {#if part.confirmReason}<span>{confirmationReason(part.confirmReason, t)}</span>{/if}
  </div>
{/if}
{#if gaps.length}
  <section class="feedback warning uncovered" aria-label={t('待补原文', 'Unreviewed text')}>
    <strong>{t('待补原文', 'Unreviewed text')} · {gaps.length}</strong>
    <p>{gapReason(t)}</p>
    <p>{gapAction(onreview ? 'manual' : 'official', t)}</p>
    {#each gaps as gap}
      <details>
        <summary>{rangeLabel(gap.start, gap.end, t)}</summary>
        <p>{gap.text}</p>
      </details>
    {/each}
  </section>
{/if}
{#if missing}
  <p class="feedback warning" role="status">
    <strong>{t('待补复核', 'Awaiting verification')} · {missing}</strong>
    {t('缺少可定位的独立复核记录，不能核准。请核对原件，处理完成后仍有缺项时重新理解。',
      'These candidates lack a matching verification record and cannot be approved. Check the original and rerun analysis if they remain after processing.')}
  </p>
  {#if unsent.length}
    <details class="unverified">
      <summary>{t('查看待补复核的候选', 'View candidates awaiting verification')} · {unsent.length}</summary>
      {#each unsent.slice(0, unsentLimit) as row}
        <article>
          <div>
            <strong data-page-start tabindex="-1">{proofLabel(row.ref, t)}</strong>
            <p>{row.text}</p>
          </div>
          {#if onreview}
            <button {disabled} onclick={() => onreview?.('reject', row.ref, row.text)}>{caption('reject', t)}</button>
          {/if}
        </article>
      {/each}
      {#if unsent.length > unsentLimit}
        <button class="text-action" onclick={event => showMore(event.currentTarget, () => unsentLimit += 20)}>{t('查看更多', 'Show more')}</button>
      {/if}
    </details>
  {/if}
{/if}
{#if sourceRecord !== undefined && !visible.length && !missing}
  <p class="feedback warning">{t('此条原生记录没有可定位的复核结果。', 'No matching verification for this record.')}</p>
{:else if part.proofs && (sourceRecord === undefined ? rows.length : visible.length)}
  <div class="heading">
    <h3>{t('逐项复核', 'Evidence decisions')}</h3>
    {#if sourceRecord === undefined}
      <select aria-label={t('查看复核结果', 'Filter decisions')} bind:value={filter} onchange={() => limit = 20}>
        <option value="">{t('全部', 'All')} · {rows.length}</option>
        {#each states as state}
          <option value={state}>{state === 'rejected' ? t('已拒绝或撤销', 'Rejected or revoked') : label(state, t)}
            · {rows.filter(row => row.state === state).length}</option>
        {/each}
      </select>
    {/if}
  </div>
  {#if !onreview}
    <p class="quiet">{t('此处仅展示当前副本记录。请在「任务与审核」中核对使用中版本的决定。',
      'This copy shows its recorded decisions. See Tasks & review for decisions in the active edition.')}</p>
  {/if}
  {#each visible.slice(0, limit) as row (row.key)}
    {@const { proof, text, witness, state } = row}
    <article>
      <div>
        <strong data-page-start tabindex="-1">{proofLabel(proof, t)}</strong> ·
        {state === 'approved' ? approvalLabel(!proof.manual, t)
          : state === 'rejected' ? t('已拒绝或撤销', 'Rejected or revoked') : label(state, t)}
        <p>{text}</p>
        {#if row.source}
          <p class="quiet">{t('原表单元格', 'Source cell')} · {row.source.locator}</p>
        {/if}
        {#if row.source?.placeholder}
          <p class="warning">{t('原表仅有占位符，没有可核准的参数值。', 'The cell contains only a placeholder. There is no value to approve.')}</p>
        {:else if proof.kind === 'fact' && part.unconfirmedRows?.includes(proof.index)}
          <p class="warning">{t('无法确认表头或字段范围，请对照原表人工核查。', 'Unconfirmed table header or field scope. Check this row against the original table.')}</p>
        {/if}
        {#if proof.stage === 'verify'}
          <div class="quiet" class:warning={state === 'pending'}>
            {t('模型复核', 'Model review')} · {proofResult(proof, t)}
            {#if proof.effort !== undefined} · {stageLabel('verify', t)} · {displayEffort(proof.effort, t)}{/if}
          </div>
        {/if}
        {#if witness || proof.digest || proof.input}
          <details>
            <summary>{t('复核依据', 'Verification details')}</summary>
            {#if proof.evidence >= 0}
              <p>{t('独立证据', 'Independent evidence')} {proof.evidence + 1}{#if witness} · {witness}{/if}</p>
            {/if}
            {#if proof.evidenceDigest}<small>{t('独立证据摘要', 'Evidence digest')} · {proof.evidenceDigest}</small>{/if}
            {#if proof.digest}<small>{t('内容摘要', 'Content digest')} · {proof.digest}</small>{/if}
            {#if proof.input}<small>{t('输入摘要', 'Input digest')} · {proof.input}</small>{/if}
          </details>
        {/if}
      </div>
      {#if onreview}
        <div class="actions">
          {#if state === 'pending'}
            <button {disabled} onclick={() => onreview?.('reject', proof, text)}>{caption('reject', t)}</button>
            {#if !row.source?.placeholder}
              <button {disabled} onclick={() => onreview?.('approve', proof, text)}>{held
                ? t('记录核准', 'Record approval') : t('确认并发布', 'Approve and publish')}</button>
            {/if}
          {:else if state === 'approved'}
            <button {disabled} onclick={() => onreview?.('revoke', proof, text)}>{caption('revoke', t)}</button>
          {/if}
        </div>
      {/if}
    </article>
  {/each}
  {#if visible.length > limit}
    <button class="text-action" onclick={event => showMore(event.currentTarget, () => limit += 20)}>{t('查看更多', 'Show more')} · {limit} / {visible.length}</button>
  {/if}
{/if}

<style>
  .levels, .heading, article { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 14px; margin-top: 14px; }
  .levels { color: var(--muted); font-size: 13px; }
  .heading, article { justify-content: space-between; }
  article { border-top: 1px solid var(--line); padding-top: 12px; }
  article > div:first-child { flex: 1 1 18rem; min-width: 0; }
  article .actions { margin: 0; }
  select { max-width: 100%; }
  p { white-space: pre-wrap; }
  small { display: block; color: var(--muted); }
  .uncovered { display: block; overflow-wrap: anywhere; }
  .uncovered details { margin-top: 8px; }
  .warning { color: #875114; }
  summary, strong { color: var(--green); }
</style>
