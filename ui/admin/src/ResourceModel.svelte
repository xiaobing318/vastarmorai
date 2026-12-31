<script lang="ts">
  import type { Localize } from './api';
  import type { ParallelProgress } from './materials';
  import ParallelStatus from './ParallelStatus.svelte';
  import ResourceTrend from './ResourceTrend.svelte';
  import {
    currentModel, known, liveUntil, measure, percent, stale, timeOf,
    type LiveStatus, type Model, type Rate, type Reading, type Sample,
  } from './resources';

  let { t, name, status, model, samples, seconds, now, hostOld, scheduling, liveRates = [], nativeRates = [] }: {
    t: Localize; name: string; status: string; model: Model; samples: Sample[];
    seconds: number; now: number; hostOld: boolean; liveRates?: Rate[]; nativeRates?: Rate[];
    scheduling?: ParallelProgress;
  } = $props();

  const live = $derived(!hostOld && liveUntil(model, now) ? model : undefined);
  const native = $derived(!hostOld && currentModel({ at: now }, model) ? model : undefined);
  const passive = $derived(!hostOld && model.status === 'loaded' && !stale(model.slotsAt, now) ? model : undefined);
  const embedding = $derived(model.role === 'embedding');
  // A loaded encoder can still report settled inputs if live slot sampling is unavailable.
  const compact = $derived(model.status !== 'loaded' || (!embedding && (model.role !== 'main' ||
    !model.liveStatus || ['sleep', 'disabled', 'unsafe', 'unverified'].includes(model.liveStatus))));
  const ratio = $derived(percent(live?.liveUsed, model.context));
  const idle = $derived(known(model.slots) && known(live?.liveActive) ? Math.max(0, model.slots - live.liveActive) : null);
  const speed = (value: Reading) => measure(value, ' tok/s');
  let expanded = $state(false);

  function rateLabel(source: 'live' | 'native', prefill: boolean) {
    if (embedding) {
      return source === 'live' ? t('忙槽输入速率', 'Active slot input rate') : t('输入吞吐', 'Input throughput');
    }
    if (source === 'live') {
      return prefill ? t('实时预填吞吐', 'Live prefill throughput') : t('实时生成吞吐', 'Live generation throughput');
    }
    return prefill ? t('原生结算预填吞吐', 'Settled prefill throughput') : t('原生结算生成吞吐', 'Settled generation throughput');
  }

  function liveLabel(value: LiveStatus) {
    switch (value) {
      case 'waiting': return t('等待实时采样', 'Waiting for live sample');
      case 'live': return t('实时', 'Live');
      case 'partial': return t('实时读数不完整，等待可比较的槽位数据', 'Partial live reading, waiting for comparable slot data');
      case 'stale': return t('实时读数已过期', 'Live reading expired');
      case 'error': return t('实时采样失败', 'Live sampling failed');
      case 'sleep': return t('允许休眠，暂停实时采样', 'Live sampling paused because sleep is enabled');
      case 'disabled': return t('实时采样未启用', 'Live sampling disabled');
      case 'unsafe': return t('日志可能包含采样内容，暂停实时采样', 'Live sampling paused to avoid logging sample contents');
      case 'unverified': return t('实时采样条件尚未核实', 'Live sampling conditions not verified');
    }
  }
</script>

{#snippet clock(label: string, at: Reading, old: boolean)}
  {#if known(at)}
    {@const reading = label + ' ' + timeOf(at, now)}
    {@const expired = t('（过期）', ' (stale)')}
    <span class="res-stamp" class:old>
      <span class="res-reading" data-reserve={reading + expired}><span>{reading}{old ? expired : ''}</span></span>
    </span>
  {/if}
{/snippet}

{#snippet stat(label: string, value: Reading, unit = '')}
  {#if known(value)}<span>{label} <b>{measure(value, unit)}</b></span>{/if}
{/snippet}

{#snippet rates(series: Rate[], source: 'live' | 'native', current: boolean)}
  {#each embedding ? ['prompt'] : ['prompt', 'generation'] as field}
    {@const prefill = field === 'prompt'}
    {@const label = rateLabel(source, prefill)}
    <div class="res-cell" class:blue={embedding ? source === 'native' : prefill}>
      <h4>{label}</h4>
      {#if current}
        <strong>{speed(source === 'native' ? native?.promptTps : prefill ? live?.livePromptTps : live?.liveGenerationTps)}</strong>
      {/if}
      <ResourceTrend samples={series} timeline={samples}
        metric={point => prefill ? point.promptTps : point.generationTps}
        label={name + ' ' + label} format={speed} interval={5} {seconds} />
      {#if current}
        {#if source === 'native'}
          <p>{t('按累计输入量计算，约每 5 秒更新', 'Based on input totals, updated about every 5 seconds')}</p>
        {:else}
          <p>{t('实际跨度', 'Measured over')} {measure(prefill ? live?.livePromptWindowMs : live?.liveGenerationWindowMs, ' ms')}</p>
        {/if}
        {#if embedding && source === 'live'}
          <p>{t('根据槽位进度估算，短请求可能未采到', 'Estimated from slot progress. Short requests may be missed.')}</p>
        {:else}
          <p>{t('原生均值', 'Native average')} {speed(prefill ? native?.nativePromptTps : native?.nativeGenerationTps)}</p>
        {/if}
      {/if}
    </div>
  {/each}
{/snippet}

<section class="panel res-model" class:compact>
  <header class="res-row">
    <h3>{name}</h3>
    <span class="res-state" class:live={!hostOld && !stale(model.statusAt, now) && model.status === 'loaded'}>{status}</span>
    {#if !compact && known(model.slots)}
      <span>{t('实时忙槽', 'Live busy slots')} <b class="res-reading" data-reserve={measure(model.slots) + ' / ' + measure(model.slots)}>
        <span>{measure(live?.liveActive)} / {measure(model.slots)}</span>
      </b></span>
    {/if}
    {#if model.liveStatus}
      {@const observed = model.liveStatus === 'live' || model.liveStatus === 'partial'}
      <span class="res-state" class:live={!!live}>
        <span class="res-reading" data-reserve={compact ? undefined : liveLabel('partial')}>
          <span>{liveLabel(observed && !live ? 'stale' : model.liveStatus)}</span>
        </span>
      </span>
    {/if}
    <div class="res-observations">
      {#if !compact && known(model.liveIntervalMs)}
        <span>{t('实时采样周期', 'Live sampling interval')} {measure(model.liveIntervalMs, ' ms')}</span>
      {/if}
      {@render clock(t('状态', 'Status'), model.statusAt, hostOld || stale(model.statusAt, now))}
      {@render clock(t('实时观测', 'Live observation'), model.liveAt, !live)}
      {#if !embedding || model.status === 'loaded'}
        {@render clock(t('原生观测', 'Native observation'), model.at, hostOld || stale(model.at, now))}
      {/if}
    </div>
    {#if compact}
      {@render stat(t('配置总池', 'Configured pool'), model.context, ' tokens')}
      {@render stat(t('槽位', 'Slots'), model.slots)}
      {@render stat(t('原生处理中', 'Native active'), native?.active)}
      {@render stat(t('原生排队', 'Native queued'), native?.queued)}
      {@render stat(t('原生序列历史高水位', 'Native sequence high-water mark'), native?.highWater, ' tokens')}
      {@render stat(rateLabel('native', true), native?.promptTps, ' tok/s')}
      {@render stat(t('原生预填均值', 'Native prefill average'), native?.nativePromptTps, ' tok/s')}
      {#if !embedding}
        {@render stat(rateLabel('native', false), native?.generationTps, ' tok/s')}
        {@render stat(t('原生生成均值', 'Native generation average'), native?.nativeGenerationTps, ' tok/s')}
      {/if}
      {@render stat(t('被动观测的上下文占用', 'Passive context estimate'), passive?.used, ' tokens')}
      {@render clock(t('被动观测', 'Passive observation'), model.slotsAt, !passive)}
    {/if}
    {#if scheduling && !hostOld && model.status === 'loaded' && !stale(model.statusAt, now)}
      <ParallelStatus {t} progress={scheduling} {embedding} title={t('资料调度', 'Material processing')} />
    {/if}
  </header>
  {#if !compact}
    <div class="res-model-grid">
      {#if embedding}{@render rates(nativeRates, 'native', true)}{/if}
      {@render rates(liveRates, 'live', true)}
      <div class="res-cell">
        <h4>{t('活动上下文占用估算 / 配置总池', 'Estimated active context use / configured pool')}</h4>
        <strong>{measure(live?.liveUsed)} <small>/ {measure(model.context)} · {measure(ratio, '%')}</small></strong>
        <div class="res-track" class:unknown={!known(ratio)} aria-hidden="true">
          {#if known(ratio)}<span style:width={Math.min(100, ratio) + '%'}></span>{/if}
        </div>
        <p>{t('空闲槽位已报告缓存', 'Reported idle cache')} {measure(live?.idleCached, ' tokens')}</p>
        <p>{t('已报告 / 空闲槽位', 'Reporting / idle slots')} {measure(live?.idleReportedSlots)} / {measure(idle)}</p>
        <p>{t('原生序列历史高水位', 'Native sequence high-water mark')} {measure(native?.highWater, ' tokens')}</p>
        <dl class="res-queue">
          {#if embedding && !known(live?.liveActive) && known(native?.active)}
            <div><dt>{t('原生处理中', 'Native active')}</dt><dd>{measure(native.active)}</dd></div>
          {:else}
            <div><dt>{t('处理中', 'Active')}</dt><dd>{measure(live?.liveActive)}</dd></div>
          {/if}
          <div><dt>{t('原生排队', 'Native queued')}</dt><dd>{measure(native?.queued)}</dd></div>
          <div><dt>{t('槽位', 'Slots')}</dt><dd>{measure(model.slots)}</dd></div>
        </dl>
      </div>
    </div>
  {/if}
  {#if (compact && liveRates.length) || ((compact || !embedding) && nativeRates.length)}
    <details bind:open={expanded}>
      <summary>{t('查看分来源的吞吐历史', 'Show throughput history by source')}</summary>
      {#if expanded}
        {#if compact && liveRates.length}
          <div class="res-history">{@render rates(liveRates, 'live', false)}</div>
        {/if}
        {#if nativeRates.length}
          <div class="res-history">{@render rates(nativeRates, 'native', false)}</div>
        {/if}
      {/if}
    </details>
  {/if}
</section>
