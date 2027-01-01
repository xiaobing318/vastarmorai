<script lang="ts">
  import type { Localize } from './api';
  import type { JointProgress } from './materials';

  let { t, progress }: { t: Localize; progress: JointProgress } = $props();
  const mode = $derived({
    solo: progress.vision === 0 && progress.embedding === 0 ? t('空闲', 'Idle') : t('单模型', 'Single model'),
    shared: t('并行', 'Concurrent'),
    rotation: t('轮转', 'Alternating'),
  });
  const reason = $derived({
    resource: t('共享资源不足', 'Insufficient shared resources'),
    sampling: t('等待稳定采样', 'Waiting for stable readings'),
    revision: t('等待核实资料版本', 'Waiting for revision verification'),
    exclusive: t('当前操作需独占资源', 'Exclusive operation in progress'),
  });
</script>

{#if progress.mode === 'blocked' || progress.reason === 'unreleased'}
  <span class="joint quiet">
    <span>{t('双模型调度', 'Model scheduling')}
      <strong>{t('两个模型均暂停新发后台任务', 'New background tasks paused for both models')}</strong>
    </span>
    <span>{t('等待核实槽位释放，暂不显示获配路数。', 'Reservations are hidden until slot release is verified.')}</span>
  </span>
{:else if Object.hasOwn(mode, progress.mode)}
  <span class="joint quiet" title={t('显示两类后台任务获配的路数。实际忙槽请看实时观测。',
    'Shows background capacity reserved for each model. See live samples for busy slots.')}>
    <span>{t('双模型调度', 'Model scheduling')} <strong>{mode[progress.mode]}</strong></span>
    <span>{t('主模型后台获配', 'Reserved for analysis')} <strong>{progress.vision ?? '—'}</strong></span>
    <span>{t('嵌入模型后台获配', 'Reserved for indexing')} <strong>{progress.embedding ?? '—'}</strong></span>
    {#if progress.reason && Object.hasOwn(reason, progress.reason)}
      <span>{reason[progress.reason as keyof typeof reason]}</span>
    {/if}
  </span>
{/if}

<style>
  .joint {
    display: flex; flex-wrap: wrap; flex-basis: 100%; gap: 4px 18px; margin-block: 4px;
    overflow-wrap: anywhere; font-size: 14px; font-variant-numeric: tabular-nums;
  }
  strong { color: var(--ink); margin-left: 6px; }
</style>
