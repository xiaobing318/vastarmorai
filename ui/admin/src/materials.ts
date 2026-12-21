import { ApiError, readableError, type Localize } from './api';

export const root = '/materials-sync';
export const sections = ['Products', 'ServiceSupport', 'SocialMedia', 'SalesNetwork', 'AboutVASTARMOR'];
export interface Schedule {
  revision: string;
  settings: {
    enabled: boolean;
    dailyAt: string;
    hybrid: boolean;
    maxVersions: number;
    idleSeconds: number;
    requestsPerSecond: 1 | 2;
  };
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

export interface Overview extends Versions {
  available: true;
  lastCheckedAt: string | null;
  running: boolean;
  taskId: string | null;
  action: string | null;
  progress: { phase?: string; done?: number; total?: number; bytes?: number };
  nextAt: string | null;
  hybridStatus?: 'disabled' | 'starting' | 'waiting' | 'paused' | 'building' | 'ready' | 'unavailable';
  indexProgress?: { done: number; total: number; reason: string };
  embeddingModel: string;
  embeddingDevice: string;
  embeddingDimensions: number;
  embeddingReason: string;
  localChanges?: string[];
  error: string | null;
}

export interface MaterialRow {
  title: string;
  path: string;
  section: string;
  sourceUrl: string;
  sourceStatus: string;
  verifiedAt: string;
  warning: string;
  restricted: boolean;
}

export interface MaterialDetail extends MaterialRow {
  body: string;
  identity: string;
  identityReview: boolean;
  htmlArchive: 'stored' | 'digest' | 'none';
  metadata: Record<string, unknown>;
  source: Record<string, unknown>;
  assets: { url: string; sha256: string; mime: string; size: number }[];
  restriction: string;
}

export interface MaterialList {
  items: MaterialRow[];
  total: number;
  page: number;
  pageSize: number;
}

export interface Task {
  id: string;
  kind: string;
  status: string;
  startedAt: string;
  finishedAt: string | null;
  report?: {
    counts?: { pages: number; assets: number; bytes: number; records: number };
    complete?: boolean;
    published?: number;
    version?: number;
    versionName?: string | null;
    prunedVersions?: number[];
    prunedVersionNames?: (string | null)[];
    changes?: { path: string; kind: string; detail: string; source: string }[];
    errors?: string[];
    error?: string;
  };
}

const labels: Record<string, [string, string]> = {
  Products: ['产品资料', 'Products'],
  ServiceSupport: ['服务支持', 'Service & support'],
  SocialMedia: ['社交媒体', 'Social media'],
  SalesNetwork: ['销售网络', 'Sales network'],
  AboutVASTARMOR: ['关于瀚铠', 'About VASTARMOR'],
  body_verified: ['正文已核验', 'Text verified'],
  metadata_unchanged: ['目录未变', 'Listing unchanged'],
  unavailable: ['访问失败', 'Unavailable'],
  changed_unverified: ['变化待核验', 'Awaiting verification'],
  restricted: ['仅提供来源', 'Source only'],
  removed: ['已下架', 'Removed'],
  check: ['检查差异', 'Check for changes'],
  update: ['更新资料', 'Update'],
  scheduled: ['定时更新', 'Scheduled update'],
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
};

export function label(key: string, t: Localize) {
  return Object.hasOwn(labels, key) ? t(...labels[key]) : key;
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
