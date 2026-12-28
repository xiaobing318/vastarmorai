<script lang="ts">
  import { confirmationReason } from './knowledge';
  import type { Localize } from './api';
  import { stageKeys, stages, type Reasoning, type Stage } from './materials';
  import { displayEffort, runtimeMessage, stageHint, stageLabel, unsupportedStage, type Values } from './material-settings';

  let { t, model, draft, saved, disabled, onchoose }: {
    t: Localize; model: Reasoning | undefined; draft: Values; saved: Values;
    disabled: boolean; onchoose: (stage: Stage, level: string) => void;
  } = $props();
  const levels = $derived(model?.ready ? model.levels : []);
  function autoLabel(stage: Stage) {
    if (!levels.length) return t('自动', 'Auto');
    return stage === 'validity'
      ? t('自动 · 优先 low，否则最低档', 'Auto · low or lowest available')
      : t('自动 · 最高有效档', 'Auto · Highest supported');
  }
</script>

<div class="reasoning">
  <div class="heading">
    <h2>{t('后台推理强度', 'Background reasoning effort')}</h2>
    <span class="state" class:ready={model?.ready}>{model?.ready
      ? t('模型能力已核验', 'Model capabilities verified')
      : t('等待核验模型能力', 'Verifying model capabilities')}</span>
  </div>
  <p>{t('当前模型', 'Current model')} · <strong>{model?.model || '—'}</strong>
    {#if model?.ready} · {model.multimodal ? t('文字与图片', 'Text and images') : t('仅文字', 'Text only')}{/if}
  </p>
  {#if model?.notice}<p class="feedback warning" role="status">{runtimeMessage(model.notice, t)}</p>{/if}
  {#if !model?.ready}
    <p class="quiet" role="status">{runtimeMessage(model?.reason, t) || t('等待受管模型就绪后读取可用档位。', 'Waiting for the managed model to report its levels.')}</p>
  {:else if !levels.length}
    <p class="quiet">{t('此模型没有原生推理档位，自动模式沿用默认思考，不另设预算。',
      'This model has no native levels. Auto keeps its default reasoning behavior.')}</p>
  {/if}
  {#each stages as stage}
    {@const key = stageKeys[stage]}
    {@const effort = draft[key] ?? 'auto'}
    {@const unsupported = unsupportedStage(stage, draft, model)}
    {@const verifying = effort !== 'auto' && !model?.ready}
    {@const effective = model?.effectiveByStage?.[stage] ?? (stage === 'understand' ? model?.effective : undefined)}
    {@const reduced = !unsupported && effort !== 'auto' && levels.length > 1 && effort !== levels.at(-1)}
    <div class="controls">
      <div>
        <label for={key}>{stageLabel(stage, t)}</label>
        <p id={key + '-hint'} class="quiet">{stageHint(stage, t)}</p>
      </div>
      <div>
        <select id={key} name={key} disabled={disabled || !levels.length || !model?.identity}
          aria-describedby={key + '-hint ' + key + '-status'} value={unsupported ? '' : effort}
          onchange={event => onchoose(stage, event.currentTarget.value)}>
          {#if verifying}
            <option value="" disabled>{effort} · {t('待核验', 'Verifying')}</option>
          {:else if unsupported}
            <option value="" disabled>{t('请选择', 'Select a level')}</option>
          {/if}
          <option value="auto">{autoLabel(stage)}</option>
          {#each levels as level}<option value={level}>{level}</option>{/each}
        </select>
        <div id={key + '-status'} class="levels">
          <span>{t('保存值', 'Saved')} <b>{displayEffort(model?.savedByStage?.[stage] ?? saved[key] ?? 'auto', t)}</b></span>
          <span>{t('生效档位', 'Effective effort')} <b>{displayEffort(model?.ready ? effective : undefined, t)}</b></span>
          <span>{t('最近出站', 'Last sent')} <b>{displayEffort(model?.actualByStage?.[stage], t)}</b></span>
        </div>
      </div>
      <button type="button" disabled={disabled || effort === 'auto'} aria-label={stageLabel(stage, t) + ' · ' + t('恢复自动', 'Reset to auto')}
        onclick={() => onchoose(stage, 'auto')}>{t('恢复自动', 'Reset to auto')}</button>
      {#if unsupported && model?.ready}
        <p class="warning" role="status">
          {effort} · {t('当前模型不再支持此选择。请恢复自动或按当前模型重新选择。',
            'The selection is no longer valid. Reset to auto or select a supported level.')}
        </p>
      {:else if reduced}
        <p class="warning" role="status">{stage === 'validity'
          ? t('较低档可能漏掉细节。可疑或判空的结果会由最高有效档复查。', 'Lower effort can miss details. Uncertain or empty results are rechecked at the highest supported level.')
          : t('低于最高有效档可能影响准确性。保存后，后台会按所选档位执行此阶段。', 'A lower level may reduce accuracy. This stage will use your selection once saved.')}</p>
      {/if}
    </div>
  {/each}
  {#if model?.confirmation}
    <p class="feedback warning">{stageLabel('confirm', t)} · {displayEffort(model.confirmation.effort, t)} · {confirmationReason(model.confirmation.reason, t)}</p>
  {/if}
  <p class="quiet">{t('两种来源共用以上设置。保存后用于新资料、未完成任务与主动重新理解，保留已完成的理解副本和事实核准。切换模型后手选档位恢复自动。',
    'Both sources share these levels. New, unfinished and manually restarted work uses saved levels. Completed analyses and approvals remain in place. Changing models resets manual choices to Auto.')}</p>
</div>

<style>
  .reasoning { overflow-wrap: anywhere; }
  .heading, .levels { display: flex; align-items: center; flex-wrap: wrap; gap: 6px 14px; }
  .state, .levels { font-size: 13px; color: var(--muted); }
  .levels { margin-top: 7px; }
  b { color: var(--ink); }
  .ready { color: var(--green); }
  .controls { display: grid; align-items: start; gap: 10px 26px; padding: 18px 0; margin-top: 10px;
    grid-template-columns: minmax(0, 1.05fr) minmax(0, 1fr) auto; border-top: 1px solid var(--line); }
  .controls > div { min-width: 0; }
  label { font-size: 16px; font-weight: 650; }
  select { width: 100%; min-width: 0; }
  p { margin-top: 6px; }
  .warning { color: #835319; grid-column: 1 / -1; }
  @media (max-width: 870px) {
    .controls { grid-template-columns: minmax(0, 1fr) auto; column-gap: 10px; }
    .controls > div:first-child { grid-column: 1 / -1; }
  }
  @media (max-width: 480px) {
    .controls { grid-template-columns: minmax(0, 1fr); }
    button { justify-self: start; }
  }
</style>
