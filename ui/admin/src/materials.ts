import { ApiError, readableError, type api, type Localize } from './api';
import type { Entry, KnowledgeStatus, OfficialUnderstanding, Proof } from './knowledge';

export const root = '/materials-sync';
export const materialReadTimeoutMs = 12_000;
export const materialWriteTimeoutMs = 30_000;

// The deadline includes response.json(). A transport can still deliver a buffered reply after abort.
async function bounded<T>(request: typeof api, path: string, lifetime: AbortSignal, method: string, body: unknown, read: boolean) {
  lifetime.throwIfAborted();
  const controller = new AbortController();
  const signal = AbortSignal.any([lifetime, controller.signal]);
  const timer = setTimeout(() => controller.abort(new ApiError(408,
    read ? 'materials_read_timeout' : 'materials_write_unknown', '')), read ? materialReadTimeoutMs : materialWriteTimeoutMs);
  let rejectRead: (reason: unknown) => void;
  const stopped = new Promise<never>((_, reject) => { rejectRead = reject; });
  const abort = () => rejectRead(signal.reason);
  signal.addEventListener('abort', abort, { once: true });
  try {
    const result = await Promise.race([request<T>(path, method, body, signal), stopped]);
    signal.throwIfAborted();
    return result;
  } finally {
    clearTimeout(timer);
    signal.removeEventListener('abort', abort);
  }
}

export function readMaterial<T>(request: typeof api, path: string, lifetime: AbortSignal, body?: unknown) {
  return bounded<T>(request, path, lifetime, body === undefined ? 'GET' : 'POST', body, true);
}

export function unknownWrite(error: unknown) {
  return error instanceof ApiError && error.code === 'materials_write_unknown';
}

export async function writeMaterial<T>(request: typeof api, path: string, body: unknown, signal: AbortSignal, method = 'POST') {
  try {
    return await bounded<T>(request, path, signal, method, body, false);
  } catch (error) {
    if (signal.aborted || error instanceof ApiError && (error.status >= 400 && error.status < 500 && error.status !== 408
        || ['settings_write_failed', 'materials_unavailable', 'knowledge_queue_mismatch', 'maintenance'].includes(error.code))) throw error;
    throw new ApiError(0, 'materials_write_unknown', '');
  }
}

export async function readReport(request: typeof api, id: string, signal: AbortSignal) {
  const task = await readMaterial<Task>(request, root + '/report?id=' + encodeURIComponent(id), signal);
  if (!id || task?.id !== id || !task.status) throw new ApiError(409, 'materials_report_mismatch', '');
  return task;
}

// Supersede only earlier reads owned by the same view.
export function materialReader(lifetime: AbortSignal) {
  let active: AbortController | undefined;
  return async function read<T>(request: typeof api, path: string) {
    lifetime.throwIfAborted();
    active?.abort();
    const controller = new AbortController();
    active = controller;
    try {
      return await readMaterial<T>(request, path, AbortSignal.any([lifetime, controller.signal]));
    } finally {
      if (active === controller) active = undefined;
    }
  };
}
export const sections = ['Products', 'ServiceSupport', 'SocialMedia', 'SalesNetwork', 'AboutVASTARMOR', 'Knowledge'];
export const performanceKeys = [
  'requestsPerSecond', 'maxInFlight', 'parserThreads', 'networkRetries', 'maxRoundMinutes', 'maxRequests',
] as const;
export const presets = ['conservative', 'balanced', 'performance'] as const;
export type Preset = typeof presets[number] | 'custom';
type PerformanceKey = typeof performanceKeys[number];
type CollectionLimits = Record<Exclude<PerformanceKey, 'parserThreads'>, number> & { parserThreads: number | 'auto' };

export interface Schedule {
  revision: string;
  settings: CollectionLimits & {
    enabled: boolean;
    dailyAt: string;
    hybrid: boolean;
    maxVersions: number;
    idleSeconds: number;
    validityEffort?: string;
    reasoningEffort?: string;
    reviewEffort?: string;
    previewEffort?: string;
    reasoningModel?: string;
  };
}

export interface ScheduleSnapshot extends Schedule {
  options: {
    ranges: Record<PerformanceKey, { minimum: number; maximum: number }>;
    presets: Record<typeof presets[number], CollectionLimits>;
    autoThreads: number;
  };
}

export function savedPreset({ settings, options }: ScheduleSnapshot): Preset {
  return presets.find(name => performanceKeys.every(key => settings[key] === options.presets[name][key])) ?? 'custom';
}

export interface Edition {
  version: number;
  versionName: string;
  createdAt: string;
  documentCount: number;
  assetCount: number;
  assetBytes: number;
  restrictedCount: number;
  verifiedCount: number;
  citableCount?: number;
  sections: Record<string, number>;
}

interface Versions {
  revision: string;
  version: number;
  versionName: string;
  latestVersion: number;
  latestVersionName: string;
}

export interface Library extends Versions {
  items: Edition[];
}

export interface EvidenceCounts {
  pages: number;
  fields: number;
  assets: number;
  images: number;
  galleryImages?: number;
  spreadsheets: number;
  restricted: number;
  conflicts: number;
}

export type LibraryCoverage = Record<string, EvidenceCounts & {
  documents: number; verified: number; citable: number; metadataOnly: number; unavailable: number; partial?: number;
}>;
export type CrawlCoverage = Record<string, EvidenceCounts & {
  discovered: number; parsed: number; expectedAssets?: number; fieldCounts?: Record<string, number>;
}>;

export interface Discovery {
  pages: number;
  unsupported: string[];
  unlisted?: string[];
  columns?: {
    url: string; title: string; category: string; pages: number; articles: number;
    status: 'parsed' | 'unsupported' | 'incomplete';
  }[];
  sitemap?: {
    status?: string; reason?: string; discovered?: number; numericMissing?: number;
    numericLive?: string[]; failed?: string[];
  };
  drivers?: {
    groups: { url: string; title: string; entries: number }[];
    total: number; groupOnly: string[]; totalOnly: string[]; conflicts: string[]; complete: boolean;
  };
}

// Compact reports omit the issue list and older reports may lack counters.
export type ExternalCoverage = Partial<{
  complete: boolean;
  albums: number; memberships: number; articles: number; verified: number;
  images: number; videos: number; blocked: number; pending: number;
  issueCount: number;
  issues: {url: string; reason: string}[];
  requests: number; bytes: number;
}>;

export type ReviewStatus = 'pending' | 'approved' | 'rejected' | 'revoked';
export interface Reviews {
  version: number;
  revision: string;
  items: {
    id: string; path: string; title: string; url: string; sha256: string; scope: string;
    text: string; locator: string; method: string; status: ReviewStatus; basis: string; error?: string; condition?: string;
    automatic?: boolean; deferred?: string; proof?: Proof;
  }[];
}
export interface ReviewDecision {
  version: number;
  revision: string;
  ids: string[];
  action: 'approve' | 'reject' | 'revoke';
}

export const stageKeys = {
  validity: 'validityEffort', understand: 'reasoningEffort', verify: 'reviewEffort', public_review: 'previewEffort',
} as const;
export type Stage = keyof typeof stageKeys;
export type EffortKey = typeof stageKeys[Stage];
export type Efforts = Partial<Record<Stage, string>>;
export const stages = Object.keys(stageKeys) as Stage[];

export interface Reasoning {
  model: string;
  identity: string;
  ready: boolean;
  multimodal: boolean;
  levels: string[];
  effective: string;
  effectiveByStage?: Efforts;
  savedByStage?: Efforts;
  actualByStage?: Efforts;
  confirmation?: { effort: string; reason: string } | null;
  reason: string;
  notice?: string;
}

export interface ParallelProgress {
  parallelForeground?: number;
  parallelForegroundWaiting?: number;
  parallelBudget?: number;
  parallelLimit?: number;
  parallelTarget?: number;
  parallelActive?: number;
  parallelSubmitted?: number;
  parallelBatch?: number;
  parallelReason?: string;
  parallelReasonCode?: string;
  active?: number;
  waiting?: number;
  candidates?: number;
  compatible?: number;
  preparedWidth?: number;
  width?: number;
}

export interface JointProgress {
  mode: 'solo' | 'shared' | 'rotation' | 'blocked';
  vision: number;
  embedding: number;
  reason?: string;
}

export interface Overview extends Versions {
  available: true;
  lastCheckedAt: string | null;
  lastCompleteUpdateAt?: string | null;
  lastSupplementAt?: string | null;
  citableCount?: number;
  earliestVerifiedAt?: string | null;
  latestVerifiedAt?: string | null;
  coverage?: LibraryCoverage;
  lastCoverage?: CrawlCoverage | null;
  lastCoverageAt?: string | null;
  lastCoverageKind?: string | null;
  lastCoverageComplete?: boolean | null;
  pendingReviewCount?: number | null;
  discovery?: Discovery | null;
  external?: ExternalCoverage | null;
  reviewCounts?: Record<ReviewStatus, number> & { cacheUnavailable?: boolean; unverifiedCount?: number; queued: number; failed: number; done: number; total: number } | null;
  publicPreview?: {
    unavailable: boolean; refreshing?: boolean; pending: number; allowed: number; retry: number; denied: number;
  };
  visionStatus?: 'waiting' | 'processing' | 'paused' | 'ready' | 'unavailable';
  reasoning?: Reasoning;
  visionProgress?: ParallelProgress & {
    purpose?: string;
    reasonCode?: 'no_projection' | 'unreleased';
    done: number; total: number; reason: string;
    cancelled: number; releaseMs: number; unreleased: number; resumed: number;
    calibration?: 'ready' | 'missing' | 'invalid' | 'unsupported' | 'testing' | 'checking';
    recalibrate?: string;
  };
  running: boolean;
  taskId: string | null;
  action: string | null;
  progress: { phase?: string; done?: number; total?: number; bytes?: number };
  nextAt: string | null;
  hybridStatus?: 'disabled' | 'starting' | 'waiting' | 'paused' | 'building' | 'ready' | 'unavailable';
  indexProgress?: { done: number; total: number; reason: string };
  embeddingProgress?: ParallelProgress;
  jointProgress?: JointProgress;
  knowledgeIndex?: KnowledgeStatus['knowledgeIndex'] | null;
  embeddingModel: string;
  embeddingDevice: string;
  embeddingDimensions: number;
  embeddingReason: string;
  localChanges?: string[];
  error: string | null;
}

export interface Filters {
  section: string; status: string; q: string; source: string;
}

export interface MaterialRow {
  title: string;
  dataset?: string;
  analysisState?: Entry['state'];
  path: string;
  section: string;
  sourceUrl: string;
  sourceStatus: string;
  verifiedAt: string;
  warning: string;
  restricted: boolean;
  citable?: boolean;
  conflict?: boolean;
  metadataOnly?: boolean;
  partial?: boolean;
}

export interface MaterialDetail extends MaterialRow {
  body: string;
  identity: string;
  identityReview: boolean;
  htmlArchive: 'stored' | 'digest' | 'none';
  metadata: Record<string, unknown>;
  source: Record<string, unknown> & {
    understanding?: OfficialUnderstanding;
    facts?: { skus?: string[]; applies_to?: string };
    seed?: { model?: string }[];
  };
  assets: { url: string; sha256: string; mime: string; size: number }[];
  restriction: string;
}

export interface MaterialList {
  items: MaterialRow[];
  total: number;
  page: number;
  pageSize: number;
}

export interface CollectionStats {
  settings: CollectionLimits;
  effectiveThreads: number;
  peakParsers: number;
  peakInFlight: number;
  peakRssBytes?: number;
  retries: number;
  redirects: number;
  notModified: number;
  throttled: number;
  networkErrors: number;
  timeouts: number;
  budgetReasons: string[];
  durationMs: Partial<Record<'pages' | 'assets' | 'external' | 'compare' | 'preload' | 'publish', number>>;
  mainAssets?: {
    total: number; successful: number; successfulAt45Minutes: number; failed: number; unattempted: number;
    historicalProbes: number; peakBuffered: number; peakBufferedBytes: number;
  };
}

export interface Task {
  id: string;
  kind: string;
  status: string;
  startedAt: string;
  finishedAt: string | null;
  report?: {
    counts?: { pages?: number; assets?: number; bytes?: number; records?: number };
    collection?: CollectionStats;
    complete?: boolean;
    coverage?: CrawlCoverage;
    discovery?: Discovery;
    external?: ExternalCoverage;
    pendingReviewCount?: number;
    published?: number;
    version?: number;
    versionName?: string | null;
    prunedVersions?: number[];
    prunedVersionNames?: (string | null)[];
    changes?: { path?: string; kind: string; detail?: string; source?: string }[];
    errors?: string[];
    error?: string;
  };
}

const schedulingReasons: Record<string, [string, string]> = {
  checking: ['等待核对模型和设备', 'Waiting to verify the model and hardware'],
  missing: ['尚无本机校准记录，自动评估并发容量', 'No local calibration record. Adjusting concurrency automatically.'],
  invalid: ['校准记录失效，自动评估并发容量', 'Calibration is no longer valid. Adjusting concurrency automatically.'],
  automatic: ['自动评估并发容量', 'Adjusting concurrency automatically'],
  foreground_pressure: ['按前台需求调整后台额度', 'Adjusting the background limit for foreground demand'],
  foreground_suspended: ['暂停新发，等待前台排队消退和槽位归属稳定', 'Dispatch paused until the foreground queue clears and slot ownership is verified'],
  joint_capacity: ['受双模型可用资源限制', 'Limited by the resources available to both models'],
  failure_backoff: ['模型处理失败，降低并发重试', 'Retrying with fewer requests after a model failure'],
  device_changed: ['显卡或模型实例已变化，等待重新核实', 'Waiting to verify a changed GPU or model instance'],
  release_slow: ['让出槽位用时较长，缩小批次', 'Reducing batch size because slots took too long to free up'],
  waiting_idle: ['等待连续空闲', 'Waiting for the idle period'],
  identity_lost: ['嵌入设备身份已变化，暂停派发', 'Dispatch paused after the embedding device changed'],
  unsupported: ['无法核实 GPU 容量或槽位配置，使用单路', 'GPU capacity or slot configuration could not be verified. Using one slot.'],
  testing: ['隔离测量中', 'Measuring concurrency in isolation'],
  ready: ['按已验证的最高可用并发调度', 'Using the highest verified concurrency available'],
  stage_limit: ['按当前阶段和实际档位的校准结果限制并发', 'Concurrency is limited by calibration for the current stage and reasoning level'],
  telemetry_stale: ['资源遥测已过期，使用单路', 'Resource telemetry has expired. Using one slot.'],
  stabilizing: ['等待连续三次稳定采样', 'Waiting for three consecutive stable samples'],
  resource_pressure: ['按显存、主存和可用处理器余量降档', 'Reduced concurrency based on available GPU memory, RAM and CPU capacity'],
  batch_pressure: ['按本批实测开销和上下文余量降档', 'Reduced concurrency based on measured batch usage and remaining context'],
  context_exceeded: ['当前片段超过模型上下文容量，单独记录失败', 'This segment exceeds the model context limit. Its failure is recorded separately.'],
  context_wait: ['等待共享上下文释放，保留前台余量', 'Waiting for shared context to free up while reserving space for chat'],
};

export function schedulingReason(progress: ParallelProgress | undefined, t: Localize, embedding = false) {
  const code = progress?.parallelReasonCode;
  if (embedding) {
    if (code === 'context_wait') {
      return t('等待嵌入上下文释放，保留前台检索余量', 'Waiting for embedding context to free up while reserving space for search');
    }
    if (code === 'telemetry_stale') return t('等待有效资源采样', 'Waiting for a fresh resource sample');
  }
  return code && Object.hasOwn(schedulingReasons, code) ? t(...schedulingReasons[code]) : progress?.parallelReason?.trim();
}

const labels: Record<string, [string, string]> = {
  Products: ['产品资料', 'Products'],
  ServiceSupport: ['服务支持', 'Service & support'],
  SocialMedia: ['社交媒体', 'Social media'],
  SalesNetwork: ['销售网络', 'Sales network'],
  AboutVASTARMOR: ['关于瀚铠', 'About VASTARMOR'],
  Knowledge: ['后台录入', 'Imported materials'],
  body_verified: ['正文已核验', 'Text verified'],
  metadata_unchanged: ['目录未变', 'Listing unchanged'],
  unavailable: ['访问失败', 'Unavailable'],
  changed_unverified: ['变化待核验', 'Awaiting verification'],
  restricted: ['仅提供来源', 'Source only'],
  citable: ['可引用', 'Citable'],
  removed: ['已下架', 'Removed'],
  check: ['检查差异', 'Check for changes'],
  update: ['更新资料', 'Update'],
  scheduled: ['定时更新', 'Scheduled update'],
  supplement: ['补采外链', 'Fetch linked sources'],
  external: ['采集官方外链', 'Checking linked sources'],
  review: ['资料审核', 'Review evidence'],
  approve: ['确认', 'Approve'],
  reject: ['拒绝', 'Reject'],
  revoke: ['撤销', 'Revoke'],
  pending: ['待审核', 'Pending review'],
  unverified: ['待补复核', 'Awaiting verification'],
  approved: ['已确认', 'Approved'],
  rejected: ['已拒绝', 'Rejected'],
  revoked: ['已撤销', 'Revoked'],
  pending_review: ['目录待核验', 'Listing to verify'],
  vision: ['图片识别', 'Image recognition'],
  understanding: ['多模态理解', 'Multimodal analysis'],
  xlsx: ['参数表解析', 'Spreadsheet'],
  checked: ['已核对', 'Checked'],
  parsed: ['已解析', 'Parsed'],
  unsupported: ['未适配', 'Unsupported'],
  incomplete: ['采集未完成', 'Incomplete'],
  absent: ['未提供', 'Not available'],
  partial: ['部分覆盖', 'Partial coverage'],
  metadata_only: ['仅元数据', 'Metadata only'],
  waiting: ['等待空闲', 'Waiting for idle'],
  paused: ['已暂停', 'Paused'],
  processing: ['正在识别', 'Processing'],
  ready: ['已就绪', 'Ready'],
  rollback: ['切换版本', 'Switch version'],
  pages: ['采集网页', 'Reading pages'],
  assets: ['检查原件', 'Checking originals'],
  compare: ['比对资料', 'Comparing documents'],
  publish: ['发布资料', 'Publishing'],
  running: ['运行中', 'Running'],
  success: ['已完成', 'Completed'],
  failed: ['失败', 'Failed'],
  cancelled: ['已取消', 'Cancelled'],
  interrupted: ['已中断', 'Interrupted'],
  added: ['新增', 'Added'],
  changed: ['修改', 'Changed'],
  conflict: ['冲突', 'Conflict'],
  asset: ['原件变化', 'Asset changed'],
  series: ['产品系列', 'Series'],
  model: ['型号', 'Model'],
  skus: ['产品编号', 'SKUs'],
  overview: ['产品概览', 'Overview'],
  specifications: ['完整规格', 'Specifications'],
  description_images: ['介绍图', 'Description images'],
  gallery_images: ['展示图', 'Gallery images'],
  disclaimer: ['官网声明', 'Website notice'],
  downloads: ['下载', 'Downloads'],
  driver: ['驱动信息', 'Driver details'],
  drivers: ['驱动列表', 'Driver entries'],
  groups: ['分组', 'Groups'],
  directory: ['目录', 'Directory'],
  language: ['语言', 'Language'],
  applies_to: ['适用范围', 'Scope'],
  manual_images: ['手册图片', 'Manual images'],
  filters: ['筛选条件', 'Filters'],
  filter: ['筛选项', 'Filter'],
  name: ['名称', 'Name'],
  entries: ['条目', 'Entries'],
  phone: ['电话', 'Phone'],
  codes: ['二维码', 'QR codes'],
  banners: ['横幅', 'Banners'],
  featured: ['首页推荐', 'Featured'],
  published_date: ['发布日期', 'Publication date'],
  stores: ['店铺', 'Stores'],
  contacts: ['联系方式', 'Contacts'],
};

export function label(key: string, t: Localize) {
  return Object.hasOwn(labels, key) ? t(...labels[key]) : key;
}

// Only canonical public column addresses from the Chinese site become links in imported reports.
const reserved = new Set([
  'system', 'manager', 'manage', 'login', 'logout', 'signin', 'register', 'private', 'internal', 'preview',
  'user', 'member', 'account', 'password', 'auth', 'api', 'static', 'template', 'upload', 'uploadfiles',
  'en', 'english', 'backend', 'dashboard', 'cache', 'config', 'cms', 'draft',
]);
// Keep specialised first-level lists and leaves out of standalone column links.
const specialised = new Set([
  'superalloy', 'alloy', 'starrysky', 'explorer', 'egpu-dock', 'radeon-ai-pro',
  'list_19', 'list_20', 'list_21', 'list_22', 'list_69', 'vga', 'download', 'news', 'wallpaper',
]);
const fixed = new Set([...specialised, 'network', 'manual', 'policy', 'about', 'brand', 'privacyclause',
  'useclause', 'product', 'service', 'media']);
export function publicColumn(url: string) {
  const site = 'https://www.vastarmor.com.cn/';
  if (typeof url !== 'string' || !url.startsWith(site)) return false;
  const single = url.endsWith('.html');
  if (!single && !url.endsWith('/')) return false;
  const parts = url.slice(site.length, single ? -5 : -1).split('/');
  const depth = parts.length - Number(single);
  if (depth > 8 || !parts.every(part => /^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$/.test(part)
    && !part.toLowerCase().split(/[_-]/).some(word => reserved.has(word) || /^(admin|whir)/.test(word)))) return false;
  if (depth > 1) return true;
  const root = parts[0].toLowerCase();
  const taken = single && depth === 1 ? specialised : fixed;
  return !taken.has(root) && !taken.has(root.replace(/_[0-9]+$/, ''));
}

export function linkedIncomplete(external?: ExternalCoverage) {
  return external?.complete === false || (external?.pending ?? 0) > 0 || (external?.blocked ?? 0) > 0;
}

export function linkedSummary(external: ExternalCoverage, t: Localize) {
  const state = linkedIncomplete(external) ? t('外链未完成', 'Linked sources incomplete')
    : external.complete === true ? t('外链已完成', 'Linked sources complete') : t('外链状态未知', 'Linked source status unknown');
  return [state, t('待补采 ', 'Queued ') + (external.pending ?? '—'), t('访问受限 ', 'Blocked ') + (external.blocked ?? '—')].join(' · ');
}

export function taskStatus(task: Task, t: Localize) {
  if (task.status === 'success' && (task.report?.complete === false || linkedIncomplete(task.report?.external))) {
    return t('任务结束', 'Finished');
  }
  return label(task.status, t);
}

export function bytes(size: number) {
  const units = ['B', 'KiB', 'MiB', 'GiB'];
  let unit = 0;
  while (size >= 1024 && unit < units.length - 1) {
    size /= 1024;
    unit++;
  }
  return size.toFixed(unit === 0 ? 0 : 1) + ' ' + units[unit];
}

// All timestamps in this workspace follow the scheduler, including on machines outside China.
const clock = new Intl.DateTimeFormat('sv-SE', {
  timeZone: 'Asia/Shanghai', year: 'numeric', month: '2-digit', day: '2-digit',
  hour: '2-digit', minute: '2-digit', second: '2-digit', hourCycle: 'h23',
});
export function timestamp(value: string | null) {
  if (!value || value === 'unknown') return '—';
  if (value.length === 10 || isNaN(Date.parse(value))) return value;
  return clock.format(new Date(value));
}

type NamedEdition = Pick<Edition, 'version' | 'versionName'>;

// The server orders by creation instant, breaking exact ties by ID. Keep names intact.
export function editionHint(item: NamedEdition, items: NamedEdition[], t: Localize) {
  if (!item.versionName) return '';
  const peers = items.filter(peer => peer.versionName === item.versionName);
  if (peers.length < 2) return '';
  const ordinal = peers.length - peers.findIndex(peer => peer.version === item.version);
  return t('同秒 ', 'Same second ') + ordinal + '/' + peers.length;
}

export function libraryError(error: unknown, t: Localize) {
  if (error instanceof ApiError && error.code === 'stale_revision') {
    return t('资料版本已变化，请重新核对版本后重试。', 'The library has changed. Check the selected version and try again.');
  }
  return readableError(error, t);
}
