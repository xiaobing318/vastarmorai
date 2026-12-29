import type { Localize } from './api';
import type { Efforts, MaterialDetail } from './materials';

export interface Entry {
  id: string;
  dataset: string;
  name: string;
  digest: string;
  model: string;
  state?: 'pending' | 'ready' | 'partial' | 'skipped';
  skipped?: string[];
  restricted: boolean;
  fragments: number;
  pending: number;
  unreviewedTextCount?: number;
  unverifiedCount?: number;
}

export interface Proof {
  kind: 'fact' | 'record' | 'observation';
  index: number;
  location?: string;
  row?: number;
  digest?: string;
  input?: string;
  evidence: number;
  evidenceDigest?: string;
  stage: 'verify' | 'manual';
  effort?: string;
  decision: 'supported' | 'uncertain' | 'conflict';
  manual?: 'approved' | 'rejected';
  withheld?: boolean;
}

// Exports leave nulls where private text was removed to keep proof indices stable.
type EvidenceSlots = (string | null)[];

export interface Evidence {
  text?: string;
  unreviewedText?: [number, number][];
  unconfirmedRows?: number[];
  worksheet?: Array<{ locator: string; row: number; text: string; placeholder?: boolean } | null>;
  proofs?: Proof[];
  pending?: string[];
  rows?: number[];
  candidates?: EvidenceSlots;
  records?: Record<string, unknown>[];
  observationCandidates?: EvidenceSlots;
  observations?: string[];
  witnesses?: Partial<Record<Proof['kind'], EvidenceSlots>>;
  actualByStage?: Efforts & { confirm?: string };
  confirmReason?: string;
}

export type TextSource = 'manual' | 'official';

export function rangeLabel(start: number, end: number, t: Localize) {
  const range = start + 1 === end ? String(end) : (start + 1) + '–' + end;
  return t('第 ' + range + ' 个字符', (start + 1 === end ? 'Character ' : 'Characters ') + range);
}

export function gapCount(parts: Evidence[]) {
  return parts.reduce((count, part) => count + (part.unreviewedText?.length ?? 0), 0);
}

export function textGaps(part: Evidence) {
  if (!part.unreviewedText?.length) return [];
  // Python records half-open Unicode code point offsets, not UTF-16 offsets.
  const original = Array.from(part.text ?? '');
  return part.unreviewedText.map(([start, end]) => ({ start, end, text: original.slice(start, end).join('') }));
}

export function gapReason(t: Localize) {
  return t('这些范围未形成可独立复核的完整候选，无法直接核准。请核对断句、表头及同页遗漏。相关画面暂停公开。',
    'These ranges lack complete candidates for independent review and cannot be approved directly. Check sentence breaks, table headers and missing content on the same page. Affected images are withheld.');
}

export function gapAction(source: TextSource, t: Localize) {
  return source === 'manual'
    ? t('核对录入原件后选择「重新理解」。仍有遗漏时，保留完整段落与表头，修正后替换录入。',
      'Check the imported original and choose Reanalyze. If gaps remain, replace the import with a corrected copy that keeps paragraphs and table headers intact.')
    : t('核对官网正文和附件。来源修正后，在「官网资料」中立即更新并补建理解副本。',
      'Check the website and attachments. Once corrected at the source, use Update now and analyze archived materials on the Official website tab.');
}

function retainedCount(slots?: EvidenceSlots) {
  return slots?.reduce((n, value) => value == null ? n : n + 1, 0) ?? 0;
}

export function unverifiedCount(part: Evidence, bound = part.proofs?.length ?? 0) {
  const facts = retainedCount(part.candidates);
  const candidates = facts + (part.records?.length ?? 0) + retainedCount(part.observationCandidates ?? part.observations);
  const legacy = part.proofs ? 0 : Math.min(facts, part.pending?.length ?? 0);
  return Math.max(0, candidates - bound - legacy);
}

export function reviewable(entry: Entry) {
  return Math.max(0, entry.pending - (entry.unverifiedCount ?? 0));
}

export function analysisLevels(parts: Evidence[]) {
  const levels = parts.flatMap(part => [part.actualByStage?.understand, part.actualByStage?.confirm]);
  return [...new Set(levels.filter(level => level !== undefined).map(level => level === 'webui-max' ? '' : level))];
}

export function proofState(proof: Proof) {
  if (proof.manual === 'rejected') return 'rejected';
  if (proof.manual === 'approved') return 'approved';
  return !proof.withheld && proof.decision === 'supported' && proof.stage === 'verify' && proof.evidence >= 0
    ? 'approved' : 'pending';
}

export type Occurrence = Pick<Proof, 'kind' | 'index' | 'row'>;

export function unverifiedRows(part: Evidence) {
  if (!part.proofs) return [];
  const bound = new Set(part.proofs.map(proof => proof.kind + '/' + proof.index));
  const rows: { ref: Occurrence; text: string }[] = [];
  for (const kind of ['fact', 'record', 'observation'] as const) {
    const values = kind === 'fact' ? part.candidates : kind === 'record' ? part.records :
      part.observationCandidates ?? part.observations;
    values?.forEach((value, index) => {
      if (value == null || bound.has(kind + '/' + index)) return;
      const ref = {kind, index, row: kind === 'fact' ? part.rows?.[index] : undefined};
      rows.push({ref, text: typeof value === 'string' ? value : JSON.stringify(value)});
    });
  }
  return rows;
}

export function proofLabel(proof: Occurrence, t: Localize) {
  const type = proof.kind === 'record' ? t('原生记录', 'Native record') :
    proof.kind === 'observation' ? t('图像观察', 'Image observation') : t('候选事实', 'Proposed fact');
  return type + ' ' + (proof.index + 1) + (proof.row ? ' · ' + t('原表行号', 'Source row') + ' ' + proof.row : '');
}

export function proofResult(proof: Proof, t: Localize) {
  if (proof.withheld) return t('暂缓核准', 'Approval deferred');
  if (proof.decision === 'conflict') return t('证据冲突', 'Conflicting evidence');
  if (proof.decision === 'supported' && proof.evidence >= 0) return t('证据支持', 'Supported');
  return t('独立复核未能确认', 'Inconclusive verification');
}

// Preserve the source occurrence even when rows repeat or are displayed in a different order.
export function reviewRows(part: Evidence & { location?: string }) {
  const seen = new Set<string>(), duplicates = new Set<string>();
  const rows = [];
  for (const proof of part.proofs ?? []) {
    if (!proof || !Number.isSafeInteger(proof.index) || proof.index < 0) continue;
    const { kind, index } = proof;
    const key = kind + '/' + index;
    if (seen.has(key)) duplicates.add(key);
    seen.add(key);
    const candidate = kind === 'fact' ? part.candidates?.[index] :
      kind === 'record' ? part.records?.[index] :
      kind === 'observation' ? (part.observationCandidates ?? part.observations)?.[index] : undefined;
    const row = kind === 'fact' ? part.rows?.[index] ?? 0 : 0;
    if (candidate == null || (proof.row ?? 0) !== row || proof.location !== undefined && proof.location !== part.location) continue;
    const witness = proof.evidence < 0 ? undefined : kind === 'record'
      ? JSON.stringify(part.records?.[proof.evidence]) : part.witnesses?.[kind]?.[proof.evidence];
    const text = typeof candidate === 'string' ? candidate : JSON.stringify(candidate);
    const cell = kind === 'fact' ? part.worksheet?.[index] : undefined;
    const source = cell && cell.row === row && cell.text === text ? cell : undefined;
    rows.push({ key, proof, text, witness, state: proofState(proof), source });
  }
  return rows.filter(row => !duplicates.has(row.key));
}

export function confirmationReason(reason: string, t: Localize) {
  if (reason === '初筛疑似无信息') return t(reason, 'Initial screening found little information');
  if (reason === '初筛不确定') return t(reason, 'Initial screening was inconclusive');
  if (reason === '理解判空，使用最高有效档确认') return t(reason, 'Analysis found no information. Rechecked at the highest supported level.');
  return reason;
}

export interface Fragment extends Evidence {
  frameSafety?: 'blocked' | 'unknown';
  location: string;
  sourceLocation?: string;
  text: string;
  visual: boolean;
  records: Record<string, unknown>[];
  summary: string;
  uncertain?: string;
  facts: string[];
  pending: string[];
  approved?: string[];
  automatic?: string[];
  deferred?: Record<string, string>;
  rejected?: string[];
  revoked?: string[];
}

export interface OfficialFragment extends Evidence, Pick<Fragment,
  'location' | 'sourceLocation' | 'visual' | 'summary' | 'uncertain' | 'automatic' | 'deferred'> {
  url: string;
  sha256: string;
  name?: string;
}

// location binds the review. A skipped position may only have its ordinal among retained rows.
export function locationLabel(part: { location: string; sourceLocation?: string }, t: Localize) {
  if (part.sourceLocation) return localizeLocation(part.sourceLocation, t);
  // Summary and review lists may lack the sheet name. Preserve the entire
  // original label, including a name which itself ends in a row range.
  if (/^工作表 .+ 行 \d+–\d+( 第 \d+ 段)?( 原始行 \d+)?$/s.test(part.location)) {
    return part.location + t('（分段范围按非空行序号）', ' (ranges for segments use non-empty row positions)');
  }
  return part.location;
}

export function localizeLocation(label: string, t: Localize) {
  return label.replace(/ 非空行序号 (?=\d+–\d+(?: 第 \d+ 段)?(?: 原始行 \d+)?$)/,
    t(' 非空行序号 ', ' non-empty row positions '));
}

export function deferredReason({ deferred }: Pick<Fragment, 'deferred'>, fact: string) {
  // A fact can be any text, including the name of a property on Object.prototype.
  return deferred && Object.hasOwn(deferred, fact) && typeof deferred[fact] === 'string' ? deferred[fact] : '';
}

export function approvalLabel(automatic: boolean, t: Localize) {
  return automatic ? t('自动核准', 'Automatically approved') : t('人工核准', 'Manually approved');
}

export function officialScope({ source, metadata, identityReview }: Pick<MaterialDetail,
  'source' | 'metadata' | 'identityReview'>, t: Localize) {
  if (identityReview) return '';
  const models = source.facts?.skus ?? (!source.facts && Array.isArray(source.seed)
    ? source.seed.map(row => row?.model) : []);
  if (Array.isArray(models) && models.length && models.every(name => typeof name === 'string' && name.trim()))
    return [...new Set(models)].join(' / ');
  const scope = source.facts?.applies_to ?? metadata.applies_to;
  if (scope === 'graphics_cards') return t('显卡', 'Graphics cards');
  return typeof scope === 'string' ? scope : '';
}

interface SkipDetail {
  location: string;
  reason?: 'empty' | 'missing' | 'unsupported' | 'detail';
  attempts?: number;
}

export function skipNote(item: SkipDetail, t: Localize) {
  const { reason, attempts } = item;
  const label = reason === 'empty' ? t('模型未发现有效信息', 'Model found no information')
    : reason === 'missing' ? t('未获得有效摘要', 'No usable summary')
    : reason === 'unsupported' ? t('缺少处理能力，待补', 'Incomplete. Required capability unavailable')
    : reason === 'detail' ? t('局部内容未采用', 'Optional detail omitted')
    : t('原因未知', 'Reason unknown');
  const count = attempts !== undefined && Number.isSafeInteger(attempts) && attempts >= 0 ? attempts : t('未知', 'unknown');
  const note = label + ' · ' + t('尝试次数', 'Attempts') + ' ' + count;
  return reason === 'missing' && typeof count === 'number' && count >= 3
    ? note + t(' · 自动重试已结束，待人工核查', ' · Automatic retries exhausted. Manual review needed') : note;
}

// Older copies may have a location without a reason, even after a partial backfill.
export function skippedLocations({ skipped = [], skipDetails = [] }: Pick<EntryDetail, 'skipped' | 'skipDetails'>) {
  const byLocation = new Map(skipDetails.map(item => [item.location, item]));
  return skipped.map(location => byLocation.get(location) ?? { location });
}

interface ProcessingInfo {
  executionProcessor?: string;
  reasoningEffort?: string;
}

export interface OfficialUnderstanding extends ProcessingInfo {
  binding: string;
  processor: string;
  state: 'ready' | 'partial' | 'missing';
  fragments: OfficialFragment[];
  overview: string;
  difference?: string;
  errors?: string[];
  skipped?: (SkipDetail & Pick<OfficialFragment, 'name' | 'url' | 'sha256'>)[];
}

export function officialState(state: OfficialUnderstanding['state'] | undefined, t: Localize) {
  switch (state) {
    case 'ready': return t('已理解', 'Analysis complete');
    case 'partial': return t('部分理解', 'Partial analysis');
    case 'missing': return t('缺少原件', 'Original missing');
    default: return t('暂无理解副本', 'No analysis available');
  }
}

// A page or an earlier revision can share an address with a stored attachment.
export function matchingOriginal(fragment: Pick<OfficialFragment, 'url' | 'sha256'>,
  assets: Pick<OfficialFragment, 'url' | 'sha256'>[]) {
  return /^[0-9a-f]{64}$/.test(fragment.sha256) && assets.some(asset =>
    asset.sha256 === fragment.sha256 && asset.url === fragment.url);
}

export interface EntryDetail extends Omit<Entry, 'pending' | 'fragments'>, ProcessingInfo {
  fragments: Fragment[];
  version: number;
  restriction: string;
  overview?: string;
  processor?: string;
  relatedDigests?: { name: string; digest: string }[];
  skipDetails?: SkipDetail[];
  summaryDisposition?: 'waiting' | 'retained';
}

export interface Batch {
  understood?: number;
  partial?: number;
  skipped?: number;
  retained?: number;
  lastAction?: 'cancel' | 'keep';
  lastRevision?: string;
  id: string;
  dataset: string;
  status: 'open' | 'cancelling' | 'conflict' | 'completed' | 'cancelled' | 'kept';
  revision: string;
  total: number;
  done: number;
  message: string;
}

export interface BatchDecision {
  batchId: string;
  revision: string;
  action: 'cancel' | 'keep';
}

export interface BatchPage {
  batch: Batch;
  page: number;
  pageSize: number;
  total: number;
  added: number;
  replaced: number;
  published: number;
  conflicts: number;
  issue: '' | 'items' | 'rollback' | 'publish' | 'integrity';
  items: {
    id: string;
    name: string;
    change: 'new' | 'replace';
    published: boolean;
    reason: '' | 'missing' | 'changed' | 'restricted';
    outcome?: '' | 'ready' | 'partial' | 'skipped' | 'retained';
  }[];
}

export function batchOutcome(outcome: BatchPage['items'][number]['outcome'], t: Localize) {
  switch (outcome) {
    case 'ready': return t('已发布且已理解', 'Published and analyzed');
    case 'partial': return t('已发布且部分理解', 'Published with partial analysis');
    case 'skipped': return t('已跳过', 'Skipped');
    case 'retained': return t('保留原资料', 'Previous material kept');
    default: return t('结果待定或未记录', 'Pending or not recorded');
  }
}

export function batchCounts(batch: Batch, t: Localize) {
  const { understood, partial, skipped, retained, done } = batch;
  const counts = { ready: understood, partial, skipped, retained };
  const parts = [];
  let unknown = done;
  for (const outcome of ['ready', 'partial', 'skipped', 'retained'] as const) {
    const count = counts[outcome];
    if (count === undefined) continue;
    unknown -= count;
    parts.push(batchOutcome(outcome, t) + ' ' + count);
  }
  if (unknown > 0) parts.push(t('结果未知', 'Unknown outcome') + ' ' + unknown);
  return parts.join(' · ');
}

export function decisionAccepted(batch: Batch | undefined, decision: BatchDecision) {
  return batch?.id === decision.batchId && batch.lastRevision === decision.revision && batch.lastAction === decision.action;
}

interface SummaryWait {
  reason?: 'missing' | 'isolated';
  id: string;
  name: string;
  location: string;
  attempts: number;
}

export interface OfficialWait extends SummaryWait {
  path: string;
  skipped: boolean;
}

export interface ImportWait extends SummaryWait {
  web?: boolean;
  entryId: string;
  digest: string;
}

export interface Job {
  summaryWait?: ImportWait;
  batchId?: string | null;
  id: string;
  dataset: string;
  status: 'queued' | 'running' | 'paused' | 'cancelled' | 'completed' | 'failed';
  action: string;
  total: number;
  done: number;
  message: string;
}

export interface KnowledgeStatus {
  revision: string;
  entries: Entry[];
  jobs: Job[];
  batches?: Batch[];
  knowledgeIndex?: {
    revision: string;
    textDone: number;
    textTotal: number;
    imageDone: number;
    imageTotal: number;
    officialImageDone?: number;
    officialImageTotal?: number;
    reason: string;
  };
}

export type StatusUpdate = Omit<KnowledgeStatus, 'entries'> & { entries?: Entry[] };

export function mergeStatus(previous: KnowledgeStatus | undefined, update: StatusUpdate): KnowledgeStatus {
  const entries = update.entries ?? (previous?.revision === update.revision ? previous.entries : undefined);
  if (!entries) throw Error('Missing imports for the current revision');
  return { ...update, entries };
}

export function collectionCounts(entries: Entry[]) {
  const counts = new Map<string, number>();
  for (const entry of entries) counts.set(entry.dataset, (counts.get(entry.dataset) ?? 0) + 1);
  return counts;
}

export function entryState(entry: Entry) {
  return entry.restricted ? 'restricted' : entry.state || (entry.model ? 'ready' : 'pending');
}

export function filterEntries(entries: Entry[], dataset: string, search: string, state: string) {
  const needle = search.trim().normalize('NFC').toLowerCase();
  return entries.filter(entry => entry.dataset === dataset &&
    (!state || (state === 'review' ? reviewable(entry) > 0 : state === 'unverified' ? !!entry.unverifiedCount :
      state === 'unreviewed' ? !!entry.unreviewedTextCount : entryState(entry) === state)) &&
    entry.name.toLowerCase().includes(needle));
}

export interface Upload {
  name: string;
  file: File;
}

export interface Preview {
  restricted?: boolean;
  name: string;
  size: number;
  change: 'new' | 'replace' | 'same';
  warnings: string[];
}

export const accept = '.txt,.md,.markdown,.csv,.png,.jpg,.jpeg,.webp,.gif,.bmp,.pdf,.docx,.pptx,.xlsx,.htm,.html,.mp4,.webm';

export function suffix(name: string) {
  return name.slice(name.lastIndexOf('.')).toLowerCase();
}

export function targetName(file: File) {
  // The top directory is chosen by the operator and can change between imports.
  return (file.webkitRelativePath || file.name).replace(/^[^/]+\//, '').normalize('NFC');
}

export function fileIssue({ name, file }: Upload, t: Localize) {
  if (!name || [...name].length > 1024 || /[:\\\p{Cc}\p{Cs}]/u.test(name)
      || name.split('/').some(part => !part.trim() || part === '.' || part === '..' || [...part].length > 255))
    return t('相对路径无效', 'Invalid relative path');
  if (!accept.split(',').includes(suffix(name))) return t('不支持此格式', 'Unsupported type');
  if (file.size === 0) return t('空文件', 'Empty file');
  if (file.size > 32 * 1024 * 1024) return t('文件超过 32 MiB', 'File exceeds 32 MiB');
  return '';
}

export function batchIssue(dataset: string, files: Upload[], url: string, t: Localize) {
  dataset = dataset.trim().normalize('NFC');
  if (!dataset || dataset === '.' || dataset === '..' || [...dataset].length > 128 || /[/\\\p{Cc}\p{Cs}]/u.test(dataset))
    return t('请填写有效的资料集名称，最多 128 个字符，不含斜线或反斜线。', 'Enter a collection name of up to 128 characters without slashes or backslashes.');
  if (url) {
    const page = URL.canParse(url) ? new URL(url) : null;
    if (!page || page.protocol !== 'https:' || page.username || page.password)
      return t('请填写无需登录的公开 HTTPS 网址。', 'Enter a public HTTPS URL without credentials.');
  }
  if (!files.length && !url) return t('请选择文件或填写网址。', 'Choose files or enter a URL.');
  if (files.length + Number(!!url) > 512 || files.reduce((n, item) => n + item.file.size, 0) > 512 * 1024 * 1024)
    return t('每批最多 512 件，合计不超过 512 MiB。', 'Each batch is limited to 512 items and 512 MiB.');
  const seen = new Set<string>();
  for (const item of files) {
    const issue = fileIssue(item, t);
    if (issue) return item.name + ' · ' + issue;
    const key = item.name.normalize('NFC').toLowerCase();
    if (seen.has(key)) return t('同一批次存在重名文件', 'Duplicate file in this batch') + ' · ' + item.name;
    seen.add(key);
  }
  return '';
}

export function uploadOrder(files: Upload[]) {
  // Referenced images must be available before the server validates local HTML.
  const html = (item: Upload) => Number(/\.html?$/i.test(item.name));
  return [...files].sort((a, b) => html(a) - html(b));
}

const importNotices: Record<string, string> = {
  '动态画面格式不符、数据损坏或时间轴不完整': 'Invalid animation or video format, damaged data or incomplete timeline.',
  '画面边长超过 32768 或面积超过 4000 万像素': 'A frame exceeds 32,768 pixels per side or 40 million pixels in total.',
  '无法读取画面时间轴': 'Cannot read the frame timeline.',
  '仅支持 GIF、H.264 编码的 MP4 或 VP9 编码的 WebM': 'Use a GIF, an H.264 MP4 or a VP9 WebM file.',
  '动态画面时长超过 5 分钟': 'The animation or video exceeds 5 minutes.',
  '画面数据块过多': 'Too many frame data blocks.',
  '动态画面超过 32 MiB': 'The animation or video exceeds 32 MiB.',
  '文件含二进制内容或不支持的控制字符': 'The file contains binary data or unsupported control characters.',
  '网页正文大小超限或为空': 'The page is empty or exceeds 5 MiB.',
  '静态网页无法读取': 'Cannot read the static HTML page.',
  '网页无可见正文': 'The page has no visible content.',
  '无法在时限内从公开网络获取完整网页': 'The public page download timed out. Retry or import a local copy with its images.',
  '无法从公开网络获取网页，请检查网址和网络连接': 'Cannot fetch the public page. Check the URL and network connection.',
  '正文配图下载失败，原资料未更改': 'A required image could not be downloaded. The original is unchanged.',
  '网页正文配图超过 16 张或引用过长': 'The page has more than 16 required images or an image reference is too long.',
  '网页地址过长': 'The page URL is too long.',
  '网址应为可公开访问的 HTTPS 地址': 'Enter a publicly accessible HTTPS URL.',
  '仅支持公开 HTTPS 网址，地址过长或协议无效': 'Use a public HTTPS URL. The address is too long or the protocol is invalid.',
  '网页响应头过大': 'The response headers are too large.',
  '页面或配图未返回完整的公开原件': 'The site did not return the complete original page or image.',
  '请输入 HTML 网页地址': 'Enter the URL of an HTML page.',
  '网页正文或配图超过大小限制': 'The page exceeds 5 MiB or the page and its images exceed 32 MiB.',
  '网页或配图没有内容': 'The page or image is empty.',
  '网址跳转次数过多': 'Too many redirects.',
};

export function importNotice(message: string, t: Localize) {
  if (Object.hasOwn(importNotices, message)) return t(message, importNotices[message]);
  const omitted = /^有 ([1-9]\d*) 张装饰性配图未保存$/.exec(message)?.[1];
  if (omitted) return t(message, omitted === '1' ? '1 decorative image was not saved.' :
    `${omitted} decorative images were not saved.`);
  return message;
}

const labels: Record<string, [string, string]> = {
  restricted: ['已受限', 'Restricted'], open: ['处理中', 'Processing'], cancelling: ['正在撤销', 'Undoing'],
  conflict: ['撤销冲突', 'Undo conflict'], kept: ['已保留', 'Kept'],
  skipped: ['已跳过', 'Skipped'], pending: ['待理解', 'Pending analysis'], ready: ['已理解', 'Analyzed'], partial: ['部分理解', 'Partial analysis'],
  new: ['新增', 'Add'], replace: ['替换', 'Replace'], same: ['未变化，跳过', 'Unchanged, skip'],
  queued: ['排队中', 'Queued'], running: ['处理中', 'Running'], failed: ['失败', 'Failed'],
  paused: ['已暂停', 'Paused'], cancelled: ['已取消', 'Cancelled'], completed: ['完成', 'Completed'],
  pause: ['暂停', 'Pause'], resume: ['继续', 'Resume'], retry: ['重试', 'Retry'], cancel: ['取消任务', 'Cancel job'],
  import: ['导入', 'Import'], enrich: ['自动理解', 'Analyze'], reprocess: ['重新理解', 'Reanalyze'],
  withdraw: ['撤下', 'Withdraw'], approve: ['人工核准', 'Manual approval'],
  reject: ['拒绝', 'Reject'], revoke: ['撤销核准', 'Revoke approval'],
};

export function caption(key: string, t: Localize) {
  return Object.hasOwn(labels, key) ? t(...labels[key]) : key;
}

const progressMessages: Record<string, string> = {
  '原件已暂存': 'Original staged',
  '等待理解成功后替换原件': 'The original will be replaced after successful analysis.',
  '全部资料未变化': 'All materials are unchanged.',
  '三次未取得有效摘要，等待人工核查': 'No usable summary after three attempts. Manual review needed.',
  '同一画面隔离后无可用内容，等待人工核查': 'No usable content after isolating the frame. Manual review needed.',
  '批次发布记录或撤销快照不完整，请保留当前结果': 'The publication record or undo snapshot is incomplete. Keep the current results.',
  '本批已发布的资料已被修改、撤下或删除，已暂停整批处理': 'Published items were changed, withdrawn or deleted. The batch is paused.',
  '撤销目标已变化': 'The items selected for undo have changed.',
  '已处理，等待合并发布': 'Processed. Waiting for publication.',
  '已有有效理解，等待合并核对': 'Current analysis is valid. Waiting for the final check.',
  '跳过已变更的条目': 'Skipped an item that changed.',
  '处理策略或资料已变化，重新核对': 'Settings or materials changed. Checking again.',
  '模型处理暂未完成，将自动重试': 'Analysis is incomplete. Retrying automatically.',
  '已隔离失败条目': 'Failed items were set aside.',
  '模型未发现有效信息，已跳过并保留原资料': 'No usable information found. The original was kept.',
};

export function jobMessage(message: string, t: Localize) {
  return Object.hasOwn(progressMessages, message) ? t(message, progressMessages[message]) : message;
}

export function jobControls(status: Job['status'], batchId?: string | null) {
  const cancel = batchId ? [] : ['cancel'];
  if (status === 'failed') return ['retry', ...cancel];
  if (status === 'paused') return ['resume', ...cancel];
  if (status === 'queued' || status === 'running') return ['pause', ...cancel];
  return [];
}
