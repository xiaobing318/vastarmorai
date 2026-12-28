<script lang="ts">
  import { onDestroy } from 'svelte';
  import { ApiError, knowledgeRoot as root, type api, type Localize } from './api';
  import { readMaterial, writeMaterial, unknownWrite, libraryError } from './materials';
  import { locationLabel, batchCounts, caption, decisionAccepted, jobControls, jobMessage, type Batch, type BatchDecision, type ImportWait, type Job, type StatusUpdate } from './knowledge';
  import SummaryRetry from './SummaryRetry.svelte';
  import KnowledgeBatch from './KnowledgeBatch.svelte';

  let { t, request, jobs, batches, latestBatch, revision, disabled, onrefresh }: {
    disabled: boolean; latestBatch: string; revision: string; t: Localize; request: typeof api; jobs: Job[]; batches: Batch[]; onrefresh: (prior: string) => Promise<void>;
  } = $props();
  const controller = new AbortController(), { signal } = controller;
  onDestroy(() => controller.abort());

  let dialog: HTMLDialogElement;
  let cancellation = $state.raw<Job>();
  let selected = $state.raw<{ batch: Batch; action?: 'cancel' | 'keep' }>();
  let checking = $state.raw<{ wait: ImportWait; jobId: string; revision: string }>();
  let resubmitted = $state('');
  let receipt = $state.raw<{ body: BatchDecision; replayed: boolean; checked?: Batch }>();
  let updating = $state(false), error = $state<unknown>(null);
  const active = $derived(batches.filter(batch => ['open', 'conflict', 'cancelling'].includes(batch.status)));
  const open = $derived(jobs.filter(job => jobControls(job.status).length));
  const done = $derived(jobs.filter(job => !jobControls(job.status).length));
  const closed = $derived(batches.filter(batch => ['kept', 'cancelled', 'completed'].includes(batch.status)));
  const previous = $derived(closed.filter(batch => batch.id !== latestBatch));
  const accepted = $derived(!!receipt && decisionAccepted(receipt.checked, receipt.body));
  const terminalStatus = $derived.by(() => {
    const checked = receipt?.checked;
    // Revision tokens are opaque. Only a terminal state can supersede a checked, unfinished decision.
    if (!accepted || !checked?.revision || !['cancelling', 'conflict'].includes(checked.status)) return;
    return closed.find(batch => batch.id === checked.id && batch.revision && batch.revision !== checked.revision)?.status;
  });
  const pending = $derived(open.some(job => job.id === cancellation?.id && !job.batchId));

  async function resolve(body: BatchDecision, check: boolean) {
    if (!check) {
      try {
        const result = await writeMaterial<{ batch: Batch; replayed: boolean }>(request, root + '/cancel-batch', body, signal);
        if (signal.aborted) return;
        if (decisionAccepted(result.batch, body)) {
          receipt = { body, replayed: result.replayed, checked: result.batch };
          return;
        }
      } catch (e) {
        if (signal.aborted) return;
        if (e instanceof ApiError && !unknownWrite(e)) throw e;
      }
    }
    // Never infer who submitted an action from a terminal status, or retry undo against a newer revision.
    receipt = { body, replayed: false };
    const query = new URLSearchParams({ revision, batchId: body.batchId });
    const result = await readMaterial<StatusUpdate>(request, root + '/status?' + query, signal);
    if (signal.aborted) return;
    const batch = result.batches?.find(item => item.id === body.batchId);
    receipt = { body, replayed: false, checked: batch };
  }

  async function control(body: { id: string; action: string } | BatchDecision, check = false) {
    if (updating || disabled && !check) return;
    const prior = latestBatch;
    dialog.close();
    updating = true;
    error = null;
    resubmitted = '';
    receipt = undefined;
    try {
      if ('batchId' in body) await resolve(body, check);
      else await writeMaterial(request, root + '/control', body, signal);
    } catch (e) {
      if (!signal.aborted) error = e;
    } finally {
      if (!signal.aborted) await onrefresh(prior);
      updating = false;
    }
  }
</script>

{#snippet progress(item: Job | Batch)}
  <div class="progress">
    <span class="status" class:running={['running', 'open', 'completed'].includes(item.status)}
      class:failed={['failed', 'conflict'].includes(item.status)}><span></span>{caption(item.status, t)}</span>
    {#if item.total}
      {@const label = 'action' in item ? t('任务阶段进度', 'Job stage progress') : t('批次已结', 'Batch items settled')}
      <progress max={item.total} value={item.done} aria-label={item.dataset + ' · ' + label}></progress>
      <span>{label} {item.done} / {item.total}</span>
    {/if}
  </div>
  {#if !('action' in item)}
    {@const counts = batchCounts(item, t)}
    {#if counts}<p class="quiet">{counts}</p>{/if}
  {/if}
  {#if item.message}<p class="quiet">{jobMessage(item.message, t)}</p>{/if}
{/snippet}

{#snippet row(job: Job, allow = true)}
  <article>
    <div>
      <strong>{job.dataset}</strong> · {caption(job.action, t)}
      {#if job.summaryWait}
        <p><strong>{t('待理解', 'Pending analysis')}</strong> · {job.summaryWait.name} · {locationLabel(job.summaryWait, t)}</p>
        <p class="quiet">{job.summaryWait.reason === 'isolated'
          ? t('隔离后无可用摘要，等待人工核查。', 'No usable summary remains after filtering. Manual review needed.')
          : t('未获得有效摘要，等待人工核查。', 'No usable summary. Manual review needed.')}
          {t('已尝试', 'Attempts')} {job.summaryWait.attempts}</p>
      {:else}
        {@render progress(job)}
      {/if}
    </div>
    {#if allow}
      <div class="actions">
        {#each jobControls(job.status, job.batchId) as action}
          {#if action === 'retry' && job.summaryWait}
            {@const wait = job.summaryWait}
            <button disabled={updating || disabled} onclick={() => { checking = { wait, jobId: job.id, revision }; resubmitted = ''; }}>
              {t('核查并重试', 'Review and retry')}
            </button>
          {:else}
            <button disabled={updating || disabled} onclick={() => {
              if (action === 'cancel') {
                cancellation = job;
                dialog.showModal();
              } else void control({ id: job.id, action });
            }}>{caption(action, t)}</button>
          {/if}
        {/each}
      </div>
    {/if}
  </article>
{/snippet}

<section aria-labelledby="job-title">
  <h3 id="job-title">{t('处理任务', 'Processing jobs')}</h3>
  {#if error}<p class="feedback error" role="alert">{libraryError(error, t)}</p>{/if}
  {#if resubmitted}<p class="feedback success" role="status">{t('已提交重试', 'Retry submitted')} · {resubmitted}</p>{/if}
  {#if receipt}
    {@const result = receipt}
    <div class="feedback" class:success={accepted} class:warning={!accepted} role="status">
      {result.body.batchId} · {result.body.action === 'keep' ? t('保留当前结果', 'Keep results') : t('整批撤销', 'Undo batch')} ·
      {accepted ? t('该请求已受理', 'Request accepted') : t('尚未核实该请求是否已受理', 'Could not confirm this request')}
      {#if result.replayed} · {t('重复请求，未重复执行', 'Duplicate request. No action repeated')}{/if}
      {#if terminalStatus}
        · {t('当前批次状态', 'Current batch status')} · {caption(terminalStatus, t)}
      {:else if result.checked}
        · {t('查询时状态', 'Status at check')} · {caption(result.checked.status, t)}
      {/if}
      {#if !accepted}
        <button class="text-action" disabled={updating} onclick={() => control(result.body, true)}>
          {t('查询处理结果', 'Check result')}
        </button>
      {/if}
    </div>
  {/if}
  {#each [...active, ...closed.filter(batch => batch.id === latestBatch)] as batch (batch.id)}
    <div class="batch" class:conflict={batch.status === 'conflict'} class:latest={batch.id === latestBatch}
      id={'batch-' + batch.id} tabindex="-1">
      <article>
        <div>
          <strong>{batch.dataset}</strong> · {batch.id === latestBatch ? t('本次录入', 'Your import') : t('录入批次', 'Import batch')}
          {batch.id === latestBatch ? batch.id : batch.id.slice(0, 8)}
          {@render progress(batch)}
        </div>
        <div class="actions">
          <button disabled={updating} onclick={() => selected = { batch }}>{t('批次明细', 'Batch details')}</button>
          {#if batch.status === 'conflict'}
            <button disabled={updating || disabled} onclick={() => selected = { batch, action: 'keep' }}>
              {t('保留当前结果', 'Keep current results')}
            </button>
          {/if}
          {#if batch.status === 'open' || batch.status === 'conflict'}
            <button disabled={updating || disabled} onclick={() => selected = { batch, action: 'cancel' }}>
              {batch.status === 'conflict' ? t('重试撤销', 'Retry undo') : t('整批撤销', 'Undo batch')}
            </button>
          {/if}
        </div>
      </article>
      {#each open.filter(job => job.batchId === batch.id) as job (job.id)}
        {@render row(job, batch.status === 'open')}
      {/each}
    </div>
  {/each}
  {#each open.filter(job => !job.batchId) as job (job.id)}
    {@render row(job)}
  {/each}
  {#if !active.length && !open.length}<p class="quiet">{t('暂无进行中的任务', 'No active jobs')}</p>{/if}
  {#if done.length || previous.length}
    <details>
      <summary>{t('已结束的批次与任务', 'Finished batches and jobs')}</summary>
      {#each previous as batch (batch.id)}
        <article><div><strong>{batch.dataset}</strong> · {t('录入批次', 'Import batch')} {batch.id.slice(0, 8)}
          {@render progress(batch)}</div>
          <button disabled={updating} onclick={() => selected = { batch }}>{t('批次明细', 'Batch details')}</button>
        </article>
      {/each}
      {#each done as job (job.id)}{@render row(job)}{/each}
    </details>
  {/if}
</section>

{#if checking}
  {@const target = checking}
  <SummaryRetry {t} {request} {target} {disabled}
    stale={target.revision !== revision || !jobs.some(job => job.id === target.jobId &&
      job.status === 'failed' && job.summaryWait?.id === target.wait.id &&
      (!job.batchId || active.some(batch => batch.id === job.batchId && batch.status === 'open')))}
    onclose={ok => {
      checking = undefined;
      if (ok) resubmitted = target.wait.name;
      void onrefresh(latestBatch);
    }} />
{/if}

{#if selected}
  {@const selection = selected}
  <KnowledgeBatch {t} {request} {disabled} {...selection} current={batches.find(batch => batch.id === selection.batch.id)}
    onclose={() => selected = undefined} onconfirm={() => {
      const { batch, action } = selection;
      selected = undefined;
      if (action) void control({ batchId: batch.id, revision: batch.revision, action });
    }} />
{/if}

<dialog class="account-dialog" bind:this={dialog} aria-labelledby="cancel-job" onclose={() => cancellation = undefined}>
  {#if cancellation}
    {@const job = cancellation}
    <h2 id="cancel-job">{t('取消任务', 'Cancel job')}</h2>
    <p class="impact">{job.dataset} · {caption(job.action, t)}</p>
    <p class="quiet">{t('此任务没有批次快照。取消仅丢弃未发布的处理进度。', 'This job has no batch snapshot. Only unpublished work will be discarded.')}</p>
    {#if !pending}<p class="feedback warning" role="alert">{t('任务状态已变化，请返回核对。', 'Job status changed. Check again.')}</p>{/if}
    <div class="actions">
      <button onclick={() => dialog.close()}>{t('返回', 'Back')}</button>
      <button class="primary" disabled={disabled || updating || !pending} onclick={() => control({ id: job.id, action: 'cancel' })}>
        {t('确认取消', 'Confirm cancellation')}
      </button>
    </div>
  {/if}
</dialog>

<style>
  section, dialog { overflow-wrap: anywhere; }
  .batch { background: var(--wash); padding-inline: 12px; border-radius: 8px; margin: 10px 0; }
  .batch.latest { box-shadow: inset 3px 0 var(--green); }
  .batch.conflict { background: #fff4e5; }
  article, .progress { display: flex; align-items: center; flex-wrap: wrap; gap: 10px; }
  article { padding-block: 10px; justify-content: space-between; }
  article + article { border-top: 1px solid var(--line); }
  article > div { min-width: 0; }
  .progress { font-variant-numeric: tabular-nums; margin-top: 6px; }
  progress { max-width: 100%; accent-color: var(--green); }
  summary { margin-top: 10px; color: var(--green); }
  .quiet { margin-top: 4px; }
</style>
