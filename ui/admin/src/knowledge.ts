import type { Localize } from './api';
import type { MaterialDetail } from './materials';

export interface Entry {
  id: string;
  dataset: string;
  name: string;
  digest: string;
  model: string;
  state?: 'pending' | 'ready' | 'partial';
  restricted: boolean;
  fragments: number;
  pending: number;
}

export interface Fragment {
  location: string;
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

export interface OfficialFragment extends Pick<Fragment,
  'location' | 'text' | 'visual' | 'summary' | 'uncertain' | 'pending' | 'automatic' | 'deferred'> {
  url: string;
  sha256: string;
  name?: string;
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

export interface OfficialUnderstanding {
  binding: string;
  processor: string;
  state: 'ready' | 'partial' | 'missing';
  fragments: OfficialFragment[];
  overview: string;
  difference?: string;
  errors?: string[];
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

export interface EntryDetail extends Omit<Entry, 'pending' | 'fragments'> {
  fragments: Fragment[];
  version: number;
  restriction: string;
  overview?: string;
  processor?: string;
  relatedDigests?: { name: string; digest: string }[];
}

export interface Job {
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

export interface Upload {
  name: string;
  file: File;
}

export interface Preview {
  name: string;
  size: number;
  change: 'new' | 'replace' | 'same';
  warnings: string[];
}

export const accept = '.txt,.md,.markdown,.csv,.png,.jpg,.jpeg,.webp,.gif,.bmp,.pdf,.docx,.pptx,.xlsx,.htm,.html';

export function suffix(name: string) {
  return name.slice(name.lastIndexOf('.')).toLowerCase();
}

export function targetName(file: File) {
  // The top directory is chosen by the operator and can change between imports.
  return (file.webkitRelativePath || file.name).replace(/^[^/]+\//, '').normalize('NFC');
}

export function fileIssue({ name, file }: Upload, t: Localize) {
  if (!name || [...name].length > 1024 || /[:\\\x00-\x1f\x7f]/.test(name)
      || name.split('/').some(part => !part || part === '.' || part === '..' || [...part].length > 255))
    return t('相对路径无效', 'Invalid relative path');
  if (!accept.split(',').includes(suffix(name))) return t('不支持此格式', 'Unsupported type');
  if (file.size === 0) return t('空文件', 'Empty file');
  if (file.size > 32 * 1024 * 1024) return t('文件超过 32 MiB', 'File exceeds 32 MiB');
  return '';
}

export function batchIssue(dataset: string, files: Upload[], url: string, t: Localize) {
  if (!dataset || [...dataset].length > 128 || /[/\\\x00-\x1f\x7f]/.test(dataset))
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

const labels: Record<string, [string, string]> = {
  pending: ['等待理解', 'Pending analysis'], ready: ['已理解', 'Analyzed'], partial: ['部分理解', 'Partial analysis'],
  new: ['新增', 'Add'], replace: ['替换', 'Replace'], same: ['未变化，跳过', 'Unchanged, skip'],
  queued: ['排队中', 'Queued'], running: ['处理中', 'Running'], failed: ['失败', 'Failed'],
  paused: ['已暂停', 'Paused'], cancelled: ['已取消', 'Cancelled'], completed: ['完成', 'Completed'],
  pause: ['暂停', 'Pause'], resume: ['继续', 'Resume'], retry: ['重试', 'Retry'], cancel: ['取消任务', 'Cancel job'],
  import: ['导入', 'Import'], enrich: ['自动理解', 'Analyze'], reprocess: ['重新理解', 'Reanalyze'],
  withdraw: ['撤下', 'Withdraw'], approve: ['确认并发布', 'Approve and publish'],
  reject: ['拒绝', 'Reject'], revoke: ['撤销核准', 'Revoke approval'],
};

export function caption(key: string, t: Localize) {
  return Object.hasOwn(labels, key) ? t(...labels[key]) : key;
}

export function jobControls(status: Job['status']) {
  if (status === 'failed') return ['retry', 'cancel'];
  if (status === 'paused') return ['resume', 'cancel'];
  if (status === 'queued' || status === 'running') return ['pause', 'cancel'];
  return [];
}
