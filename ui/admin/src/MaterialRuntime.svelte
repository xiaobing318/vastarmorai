<script lang="ts">
  import { embeddingDevice, runtimeMessage, stageLabel, unreleasedWarning } from './material-settings';
  import type { Localize } from './api';
  import { label, schedulingReason, type Overview } from './materials';

  let { t, overview }: { t: Localize; overview: Overview | null } = $props();
  const hybridStatus = $derived(overview?.hybridStatus);
  const indexProgress = $derived(overview?.indexProgress);
  const index = $derived(overview?.knowledgeIndex);
  const progressReason = $derived(hybridStatus !== 'ready' ? indexProgress?.reason : '');
  const vision = $derived(overview?.visionProgress);
  const model = $derived(overview?.reasoning);
  const textOnly = $derived(overview?.visionStatus === 'unavailable' && vision?.reasonCode === 'no_projection'
    && vision.purpose !== 'public_review' && vision.unreleased === 0
    && model?.ready && model.identity && model.multimodal === false);
  const visionReason = $derived(textOnly
    ? t('当前预设未配置视觉投影。', 'This preset has no visual projector.')
    : vision?.reasonCode === 'unreleased' && vision.unreleased > 0
    ? runtimeMessage(unreleasedWarning, t)
    : vision?.reason);
  const calibrationLabels = $derived({
    ready: t('已校准', 'Calibrated'), missing: t('尚未校准', 'Not calibrated'),
    invalid: t('校准结果已失效', 'Calibration invalid'), unsupported: t('不支持校准', 'Calibration unsupported'),
    testing: t('正在测试并发能力', 'Testing concurrency'), checking: t('正在检查校准结果', 'Checking calibration'),
  });
  const calibration = $derived(vision?.calibration && Object.hasOwn(calibrationLabels, vision.calibration)
    ? calibrationLabels[vision.calibration] : '');
  const parallelReason = $derived(schedulingReason(vision, t));
  const recalibrate = $derived(model?.ready === false ? '' : vision?.recalibrate?.trim());
  const hybridLabels = $derived({
    disabled: t('已关闭', 'Off'), starting: t('正在启动', 'Starting'),
    waiting: t('等待空闲', 'Waiting for idle'), paused: t('已暂停', 'Paused'),
    building: t('正在构建索引', 'Building index'),
    ready: t('已就绪', 'Ready'), unavailable: t('不可用，已切回常规检索', 'Unavailable, using standard search'),
  });
</script>

<details class="runtime panel" open>
  <summary>
    <h2>{t('运行状态', 'Processing status')}</h2>
    {#if hybridStatus}
      <span>{t('混合检索', 'Hybrid search')} <strong>{hybridLabels[hybridStatus]}</strong>
        {#if indexProgress?.total && hybridStatus !== 'disabled'}
          <span class="quiet"> · {indexProgress.done} / {indexProgress.total}</span>
        {/if}
      </span>
    {/if}
    {#if overview?.visionStatus}
      <span>
        {#if textOnly}
          <strong>{t('图片识别不可用，资料理解仅文字', 'Image recognition unavailable. Text analysis available.')}</strong>
        {:else}
          {vision?.purpose === 'public_review' || vision?.purpose === 'validity' || vision?.purpose === 'verify'
            || vision?.purpose === 'understand' || vision?.purpose === 'confirm'
            ? stageLabel(vision.purpose, t) : t('图片识别与资料理解', 'Image recognition & document analysis')}
          <strong>{overview.visionStatus === 'unavailable' ? t('不可用', 'Unavailable') : label(overview.visionStatus, t)}</strong>
        {/if}
        {#if vision?.total}<span class="quiet"> · {vision.done} / {vision.total}</span>{/if}
      </span>
    {/if}
    <i class="chevron"></i>
    {#if overview && hybridStatus && hybridStatus !== 'disabled'}
      <span class="embedding quiet">
        <span>{t('嵌入模型', 'Embedding model')} <strong>{overview.embeddingModel || '—'}</strong></span>
        <span>{t('设备', 'Device')} <strong>{embeddingDevice(overview.embeddingDevice, t)}</strong></span>
        <span>{t('向量维度', 'Dimensions')} <strong>{overview.embeddingDimensions || t('未知', 'Unknown')}</strong></span>
        {#if index && index.revision === overview.revision && index.officialImageTotal != null && index.officialImageDone != null}
          <span>{t('官网图像索引', 'Official image index')} <strong>{index.officialImageDone} / {index.officialImageTotal}</strong></span>
          {#if index.reason && index.reason !== progressReason && index.reason !== overview.embeddingReason}
            <span>{runtimeMessage(index.reason, t)}</span>
          {/if}
        {/if}
        {#if overview.embeddingReason && !progressReason?.includes(overview.embeddingReason)}
          <span>{runtimeMessage(overview.embeddingReason, t)}</span>
        {/if}
        {#if progressReason}<span>{runtimeMessage(progressReason, t)}</span>{/if}
      </span>
    {/if}
    {#if vision && (calibration || parallelReason || vision.parallelLimit != null || vision.parallelTarget != null
      || vision.active != null || vision.waiting != null)}
      <span class="parallel quiet">
        <span>{t('资料理解并发', 'Analysis concurrency')}{#if calibration} <strong>{calibration}</strong>{/if}</span>
        {#if vision.parallelLimit != null}
          <span>{t('并发上限', 'Concurrency limit')} <strong>{vision.parallelLimit}</strong></span>
        {/if}
        {#if vision.parallelTarget != null}
          <span>{t('当前目标', 'Current target')} <strong>{vision.parallelTarget}</strong></span>
        {/if}
        {#if vision.active != null}<span>{t('在途', 'In flight')} <strong>{vision.active}</strong></span>{/if}
        {#if vision.waiting != null}<span>{t('本批等待', 'Waiting in this batch')} <strong>{vision.waiting}</strong></span>{/if}
        {#if parallelReason}<span>{t('调度原因', 'Scheduling reason')} · {parallelReason}</span>{/if}
      </span>
    {/if}
    {#if visionReason && visionReason !== parallelReason && visionReason !== vision?.parallelReason?.trim()}
      <span class="quiet">{vision?.reasonCode ? visionReason : runtimeMessage(visionReason, t)}</span>
    {/if}
  </summary>
  {#if recalibrate}
    <div class="recalibrate">
      <h3>{t('重新校准资料理解并发', 'Recalibrate analysis concurrency')}</h3>
      <p class="quiet">{t('请核对模型、推理档位、设备和嵌入设置。请先按开发指南准备样本和环境变量，停服后再运行。',
        'Check the model, effort levels, hardware and embedding settings. Prepare the samples and environment variables in the developer guide, then stop the service before running it.')}</p>
      <code class="mono">{recalibrate}</code>
    </div>
  {:else if model?.ready && (vision?.calibration === 'missing' || vision?.calibration === 'invalid')}
    <p class="quiet recalibrate">{t('当前模型或运行设置与校准专项不匹配，资料理解采用单路处理。',
      'The current model or runtime settings do not match the calibration workload. Analysis uses one slot.')}</p>
  {/if}
</details>

<style>
  details { padding: 0 var(--inset); margin-top: 16px; }
  summary { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 16px; padding-block: 16px; font-size: 14px; }
  summary::-webkit-details-marker { display: none; }
  strong { margin-left: 6px; }
  .embedding, .parallel { display: flex; flex-wrap: wrap; gap: 4px 18px; flex-basis: 100%; overflow-wrap: anywhere; }
  .embedding strong, .parallel strong { color: var(--ink); }
  .recalibrate code {
    display: block; margin-top: 8px; padding: 10px 12px; border-radius: 6px; background: var(--wash);
    overflow-wrap: anywhere; white-space: pre-wrap; user-select: all; font-size: 13px;
  }
  .recalibrate { border-top: 1px solid var(--line); padding-block: 14px; }
  .chevron { margin-left: auto; }
  details[open] .chevron { transform: rotate(45deg); }
</style>
