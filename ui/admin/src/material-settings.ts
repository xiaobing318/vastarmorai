import type { Localize } from './api';
import { performanceKeys, stageKeys, stages, type Reasoning, type Schedule, type Stage } from './materials';

export type SettingGroup = 'official' | 'shared';
export type Values = Schedule['settings'];

const effortKeys = Object.values(stageKeys);
const keys = {
  official: ['enabled', 'dailyAt', ...performanceKeys],
  shared: ['maxVersions', 'idleSeconds', 'hybrid', ...effortKeys, 'reasoningModel'],
} as const;

export function settingsPatch(saved: Values, draft: Values, group: SettingGroup) {
  const changed = keys[group].filter(key => saved[key] !== draft[key]);
  const patch: Partial<Values> = Object.fromEntries(changed.map(key => [key, draft[key]]));
  if (group === 'shared' && effortKeys.some(key => key in patch)) {
    patch.reasoningModel = effortKeys.some(key => (draft[key] ?? 'auto') !== 'auto') ? draft.reasoningModel : '';
  }
  return patch;
}

export function stageLabel(stage: Stage | 'confirm', t: Localize) {
  switch (stage) {
    case 'validity': return t('有效性初筛', 'Initial screening');
    case 'understand': return t('资料理解', 'Document analysis');
    case 'verify': return t('事实复核', 'Fact verification');
    case 'public_review': return t('公开预览审核', 'Public preview checks');
    case 'confirm': return t('判空复查', 'Empty result check');
  }
}

export function stageHint(stage: Stage, t: Localize) {
  switch (stage) {
    case 'validity': return t('判断是否需要进一步核查。初筛不能直接跳过或核准资料。',
      'Flags items for closer inspection. Screening alone cannot skip or approve material.');
    case 'understand': return t('阅读原件、提取内容，生成综合说明和版本差异。',
      'Reads originals, extracts content and summarizes documents and changes.');
    case 'verify': return t('独立重读原件，逐条核对候选事实。无法确认的项目交由人工审核。',
      'Independently reads the original and checks each proposed fact. Unresolved items need manual review.');
    case 'public_review': return t('检查完整画面及局部。生效档位变化时暂停旧预览，重新审核后再开放。',
      'Checks each full image and its details. Changing this effective level suspends previews until they pass review again.');
  }
}

export function displayEffort(level: string | undefined, t: Localize) {
  if (level === undefined) return '—';
  if (level === 'auto') return t('自动', 'Auto');
  return level && level !== 'webui-max' ? level : t('模型默认', 'Model default');
}

export function unsupportedStage(stage: Stage, draft: Values, model?: Reasoning) {
  const level = draft[stageKeys[stage]] ?? 'auto';
  return level !== 'auto' && (!model?.ready || !model.identity ||
    draft.reasoningModel !== model.identity || !model.levels.includes(level));
}

export function chooseEffort(draft: Values, stage: Stage, level: string, model?: Reasoning) {
  if (level !== 'auto' && (!model?.ready || !model.identity || !model.levels.includes(level))) return;
  // Never bind another model's saved choices to the new worker, even for identically named levels.
  if (level !== 'auto' && draft.reasoningModel !== model?.identity) {
    for (const key of effortKeys) if (draft[key]) draft[key] = 'auto';
    draft.reasoningModel = model?.identity;
  }
  draft[stageKeys[stage]] = level;
  if (effortKeys.every(key => (draft[key] ?? 'auto') === 'auto')) draft.reasoningModel = '';
}

export function canSubmitEfforts(patch: Partial<Values>, draft: Values, model?: Reasoning) {
  if (!effortKeys.some(key => key in patch) && !('reasoningModel' in patch)) return true;
  return !stages.some(stage => unsupportedStage(stage, draft, model)
    && (model?.ready || stageKeys[stage] in patch));
}
