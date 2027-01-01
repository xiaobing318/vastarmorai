<script lang="ts">
  import type { Localize } from './api';
  import { schedulingReason, type ParallelProgress } from './materials';

  let { t, progress, title, calibration, embedding = false }: {
    t: Localize; progress: ParallelProgress; title: string; calibration?: string; embedding?: boolean;
  } = $props();
  const active = $derived(progress.parallelActive ?? progress.active);
  const selection = $derived(!embedding && (progress.candidates != null || progress.compatible != null || progress.preparedWidth != null));
  const reason = $derived(schedulingReason(progress, t, embedding));
  const reasonLabel = $derived(t('调度原因', 'Scheduling reason'));
  const reserve = $derived(schedulingReason({parallelReasonCode: 'context_exceeded'}, t));
</script>

{#if calibration || reason || active != null || progress.waiting != null || selection
  || (!embedding && (progress.width != null || progress.parallelSubmitted != null))
  || progress.parallelForeground != null || progress.parallelForegroundWaiting != null
  || progress.parallelBudget != null || progress.parallelLimit != null || progress.parallelTarget != null || progress.parallelBatch != null}
  <span class="parallel quiet" style:--digits={Math.max(2, String(progress.parallelLimit ?? 0).length) + 'ch'}>
    <span>{title}{#if calibration} <strong>{calibration}</strong>{/if}</span>
    {#if progress.parallelForeground != null}
      <span title={t('已受理并正在执行或等待本模型的请求', 'Accepted requests running on or waiting for this model')}>
        {t('前台需求', 'Foreground demand')} <strong>{progress.parallelForeground}</strong>
      </span>
    {/if}
    {#if progress.parallelForegroundWaiting != null}
      <span title={embedding
        ? t('前台需求中等待合批或发送的检索请求', 'Foreground searches waiting to be batched or sent')
        : t('前台需求中等待网关分配槽位的请求', 'Foreground requests waiting for a gateway slot assignment')}>
        {t('前台等待', 'Foreground waiting')} <strong>{progress.parallelForegroundWaiting}</strong>
      </span>
    {/if}
    {#if progress.parallelLimit != null}
      <span>{t('并发上限', 'Concurrency limit')} <strong>{progress.parallelLimit}</strong></span>
    {/if}
    {#if progress.parallelBudget != null}
      <span>{t('后台额度', 'Background limit')} <strong>{progress.parallelBudget}</strong></span>
    {/if}
    {#if progress.parallelTarget != null}
      <span>{t('当前目标', 'Current target')} <strong>{progress.parallelTarget}</strong></span>
    {/if}
    {#if selection}
      <span title={t('最近一次选批时的候选总数、可合并任务数和当时可发路数',
        'Candidates, compatible tasks and dispatch capacity when the last batch was selected')}>
        {t('候选 / 兼容 / 可发', 'Candidates / compatible / capacity')}
        <strong>{progress.candidates ?? '—'} / {progress.compatible ?? '—'} / {progress.preparedWidth ?? '—'}</strong>
      </span>
    {/if}
    {#if !embedding && progress.width != null}
      <span>{t('最近批次路数', 'Last batch width')} <strong>{progress.width}</strong></span>
    {/if}
    {#if active != null}
      <span>{t('后台在途', 'Background in flight')} <strong>{active}</strong></span>
    {/if}
    {#if !embedding && progress.parallelSubmitted != null}
      <span>{t('其中已发送', 'Submitted in flight')} <strong>{progress.parallelSubmitted}</strong></span>
    {/if}
    {#if progress.waiting != null}
      <span>{t('本批等待', 'Waiting in this batch')} <strong>{progress.waiting}</strong></span>
    {/if}
    {#if embedding && progress.parallelBatch != null}
      <span>{t('最近批次输入数', 'Last batch inputs')} <strong>{progress.parallelBatch}</strong></span>
    {/if}
    {#if reason}
      <span class="reason" data-reserve="{reasonLabel} · {reserve}"><span>{reasonLabel} · {reason}</span></span>
    {/if}
  </span>
{/if}

<style>
  .parallel {
    display: flex; flex-wrap: wrap; flex-basis: 100%; gap: 4px 18px;
    overflow-wrap: anywhere; font-variant-numeric: tabular-nums;
  }
  strong { color: var(--ink); margin-left: 6px; }
  .parallel > span:not(:first-child) strong { display: inline-block; min-inline-size: var(--digits); }
  .reason { display: grid; min-width: 0; }
  .reason > span, .reason::after { grid-area: 1 / 1; }
  .reason::after { content: attr(data-reserve); visibility: hidden; }
</style>
