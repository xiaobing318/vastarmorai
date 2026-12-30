import type { Localize } from './api';
import { performanceKeys, stageKeys, stages, type Reasoning, type Schedule, type Stage } from './materials';

export type SettingGroup = 'official' | 'shared';
export type Values = Schedule['settings'];

export const unreleasedWarning = '无法确认后台推理槽归属或释放，自动识别已暂停。请停止服务后重新启动';

// Only localize messages owned by the material workers. Preserve other diagnostics verbatim.
const runtimeMessages = new Map([
  ['等待资料服务启动', 'Waiting for the materials service to start'],
  ['等待业务空闲、索引或资料任务完成', 'Waiting for foreground requests, indexing or material processing to finish'],
  ['等待后台推理槽释放', 'Waiting for a background inference slot to be released'],
  [unreleasedWarning, 'Background slot ownership or release could not be verified. Automatic analysis is paused. Stop and restart the services to resume.'],
  ['等待恢复识别', 'Waiting to resume image recognition'],
  ['正在理解官网原文与附件', 'Analyzing official website content and attachments'],
  ['正在核查资料画面是否适合公开', 'Checking whether the image can be shown publicly'],
  ['准备核验图片', 'Preparing to verify an image'],
  ['等待下一张图片', 'Waiting for the next image'],
  ['等待驻留模型就绪', 'Waiting for the loaded model to be ready'],
  ['校验模型与视觉投影', 'Verifying the model and visual projector'],
  ['运行预设已变化，请重启模型服务', 'The active preset changed. Restart the model service.'],
  ['等待重新核验模型能力', 'Waiting to recheck model capabilities'],
  ['等待应用新的推理强度', 'Waiting to apply the new reasoning effort'],
  ['推理设置已变化，等待重新读取', 'Reasoning settings changed. Waiting to reload them.'],
  ['已切换模型，推理强度恢复自动', 'Model changed. Reasoning effort reset to Auto.'],
  ['模型已不支持原档位，失效档位恢复自动', 'The model no longer supports some levels. Affected settings reset to Auto.'],
  ['等待主模型加载', 'Waiting for the main model to load'],
  ['正在评估剩余显存', 'Checking available GPU memory'],
  ['正在校验嵌入预设和模型文件', 'Checking the embedding preset and model files'],
  ['正在加载嵌入模型', 'Loading the embedding model'],
  ['正在回收嵌入进程', 'Stopping the embedding process'],
  ['等候确认嵌入进程已停止', 'Waiting to confirm that the embedding process stopped'],
  ['嵌入服务已停止', 'Embedding service stopped'],
  ['已指定 CPU', 'CPU selected'],
  ['无法确认有足够的可用显存，改用 CPU', 'Could not verify sufficient GPU memory. Using the CPU.'],
  ['无法确认主模型已稳定加载，改用 CPU', 'Could not verify that the main model is fully loaded. Using the CPU.'],
  ['无法确认主模型启动时的隐式配置，改用 CPU', 'Could not verify the main model’s implicit startup settings. Using the CPU.'],
  ['主模型进程已更改，改用 CPU', 'The main model process changed. Using the CPU.'],
  ['显存余量不足，已减少 GPU 负载', 'Insufficient GPU memory. GPU offload was reduced.'],
  ['显存余量不足，改用 CPU', 'Insufficient GPU memory. Using the CPU.'],
  ['GPU 加载、探测或运行失败，改用 CPU', 'GPU loading, probing or inference failed. Using the CPU.'],
  ['资料或向量缓存已更改', 'Materials or the vector cache changed'],
  ['等待当前资料版本的索引就绪', 'Waiting for the current materials index to be ready'],
  ['等待业务空闲或资料更新完成', 'Waiting for foreground requests or material updates to finish'],
  ['嵌入服务未提供视觉能力，保留文字索引', 'Image embeddings are unavailable. The text index is retained.'],
  ['图像请求中断，保留文字检索，稍后重试', 'Image request interrupted. Text search remains available. Will retry.'],
  ['部分图像无法读取，稍后重试', 'Some images could not be read. Will retry.'],
  ['嵌入服务未接受图像，已保留文字向量，稍后重试', 'The embedding service rejected images. Text vectors were retained. Will retry.'],
]);

for (const [message, en] of [
  ['缺少嵌入预设、目录或模型文件', 'Missing embedding preset, directory or model file'],
  ['嵌入预设、模型或探测结果无效', 'Invalid embedding preset, model or probe result'],
  ['嵌入服务超时', 'Embedding service timed out'],
  ['嵌入服务不可用', 'Embedding service unavailable'],
]) {
  runtimeMessages.set(message, en);
  runtimeMessages.set(message + '，稍后自动重试', en + '. Will retry automatically.');
}

const runtimeErrors = new Map([
  ['等待重新核验驻留模型、预设与推理能力', 'Waiting to recheck the loaded model, preset and reasoning capabilities'],
  ['视觉服务暂不可用，稍后重试', 'Vision service temporarily unavailable. Will retry.'],
  ['视觉识别不可用，请核对模型、投影和图片解码组件', 'Vision unavailable. Check the model, projector and image decoder.'],
  ['请检查缓存文件归属、权限及磁盘空间', 'Check cache ownership, permissions and disk space'],
  ['资料向量缓存暂不可用，稍后重试', 'Material vector cache temporarily unavailable. Will retry.'],
]);

const placementDetails = new Map([
  ['保留主模型显存余量后，没有可安全卸载的嵌入层', 'No embedding layers fit after reserving memory for the main model.'],
  ['缺少同目录本机工具', 'The required tool is missing from the server directory.'],
  ['无法读取设备信息或运行 llama-fit-params', 'Could not read device information or run llama-fit-params.'],
  ['llama-fit-params 与 llama-server 版本不一致', 'llama-fit-params and llama-server have different versions.'],
  ['无法确认当前主模型已启用显存拟合', 'Could not verify that GPU memory fitting is enabled for the main model.'],
  ['fit-target 数量与可见显卡数量不一致', 'The fit-target count does not match the visible GPU count.'],
  ['嵌入显存估算总时限已用尽', 'The GPU memory estimate timed out.'],
  ['本机设备探测超时', 'The device probe timed out.'],
  ['无法运行本机设备探测工具', 'Could not run the device probe.'],
  ['无法核验本机 ROCm 设备', 'Could not verify the local ROCm devices.'],
  ['无法识别推理工具构建版本', 'Could not identify the inference tool build.'],
  ['设备探测输出超限', 'The device probe exceeded its output limit.'],
  ['设备或系统资源数值无效', 'A device or system resource value is invalid.'],
  ['无法验证虚拟或外部设备的独占映射', 'Could not verify a unique mapping for virtual or external devices.'],
  ['缺少本机 HIP 后端', 'The local HIP backend is missing.'],
  ['HIP 设备报告无效', 'The HIP device report is invalid.'],
  ['HIP 物理设备重复或地址无效', 'HIP reported duplicate physical devices or invalid addresses.'],
  ['无法识别推理设备列表', 'Could not parse the list of inference devices.'],
  ['推理设备重复或显存无效', 'The inference device list contains duplicates or invalid memory sizes.'],
  ['推理设备与 HIP 映射不一致', 'Inference devices do not match the HIP mapping.'],
  ['无法按 PCI 地址核对显卡及容量', 'Could not verify the GPUs and their memory sizes by PCI address.'],
  ['显卡容量已变化', 'GPU memory capacity changed.'],
  ['模型路由器监听进程已更改', 'The model router listener changed.'],
  ['无法确认模型子进程归属', 'Could not verify ownership of the model worker.'],
  ['主模型未驻留或有无法核对的环境配置', 'The main model is not loaded or its environment could not be verified.'],
  ['无法核对主模型启动参数及显存余量', 'Could not verify the main model startup options and memory reserve.'],
  ['主模型启动参数缺少值', 'A main model startup option is missing its value.'],
  ['主模型启动参数重复指定 fit-target', 'The main model startup options specify fit-target more than once.'],
  ['主模型的设备配置继承或节名不明确', 'The main model has ambiguous device inheritance or section names.'],
  ['无法解析主模型参数', 'Could not parse the main model options.'],
  ['主模型设备或显存余量设置有歧义', 'The main model device or memory reserve settings are ambiguous.'],
  ['显存拟合返回了不同的上下文、未知参数或无效分层', 'The memory estimate changed the context or returned unknown options or invalid layers.'],
  ['显存拟合返回的多卡切分无效', 'The memory estimate returned an invalid multi-GPU split.'],
  ['设备估算结果不完整', 'The device memory estimates are incomplete.'],
  ['无法验证估算设备或模型大小', 'Could not verify the estimated devices or model size.'],
  ['降档前设备或主模型显存余量已变化', 'The devices or memory reserve changed before the reduced allocation could be tried.'],
]);

export function embeddingDevice(value: string | undefined, t: Localize) {
  if (!value) return '—';
  const placement = /^([\w.,-]+)（(全部|\d+)层，投影 ([\w.-]+)）$/.exec(value);
  if (!placement) return value;
  const [, devices, count, projector] = placement;
  const layers = count === '全部' ? 'all layers' : count + (count === '1' ? ' layer' : ' layers');
  return t(value, `${devices} (${layers}, projector on ${projector})`);
}

export function runtimeMessage(message: string | undefined, t: Localize) {
  if (!message) return '';
  const en = runtimeMessages.get(message);
  if (en) return t(message, en);
  const fallback = /^(显存估算失败|主模型或显存探测失败)，改用 CPU（(.+)）$/s.exec(message);
  if (fallback) {
    const cause = fallback[1] === '显存估算失败' ? 'GPU memory estimation failed.' : 'Main model or GPU memory probe failed.';
    const reason = fallback[2];
    const reserve = /^主模型驻留后 ([\da-f:.]+) 空闲显存 (\d+) MiB，低于预留 (\d+) MiB$/i.exec(reason);
    const detail = reserve
      ? `${reserve[1]} has ${reserve[2]} MiB free after loading the main model, below the ${reserve[3]} MiB reserve.`
      : placementDetails.get(reason) ?? 'Check the service logs for details.';
    return t(message, `${cause} Using the CPU. ${detail}`);
  }
  const gpu = /^GPU 加载、探测或运行失败（([A-Za-z_]\w*)），改用 CPU$/.exec(message);
  if (gpu) return t(message, `GPU loading, probing or inference failed (${gpu[1]}). Using the CPU.`);
  if (message.includes('改用 CPU')) return t(message, 'Using the CPU for embeddings. Check the service logs for details.');
  const error = /^(.+)( \([A-Za-z_]\w*\))$/.exec(message);
  const detail = error && runtimeErrors.get(error[1]);
  return error && detail ? t(message, detail + error[2]) : message;
}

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
