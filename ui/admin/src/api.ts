export type Language = 'zh' | 'en';
export type Localize = (zh: string, en: string) => string;
export type ServiceAction = 'start' | 'stop' | 'restart';
export interface Settings {
  provider?: string;
  fallbackToFree?: boolean;
  autoEngineOrder?: string[];
  referencesFile?: string;
  root?: string;
  defaultLimit?: number;
  maxLimit?: number;
  perResultCharacterLimit?: number;
  totalCharacterLimit?: number;
}
export function copySettings(settings: Settings): Settings {
  const copy = { ...settings };
  if (settings.autoEngineOrder) copy.autoEngineOrder = [...settings.autoEngineOrder];
  return copy;
}
export function sameSettings(left: Settings, right: Settings): boolean {
  const keys = Object.keys(left) as (keyof Settings)[];
  return keys.length === Object.keys(right).length &&
    keys.every((key) => {
      if (!Object.hasOwn(right, key)) return false;
      const a = left[key], b = right[key];
      if (Array.isArray(a) && Array.isArray(b))
        return a.length === b.length && a.every((id, index) => id === b[index]);
      return a === b;
    });
}
export interface AutoEngine {
  id: string;
  label: string;
  scope: 'general' | 'encyclopedia';
}
export interface Service {
  id: string;
  type: string;
  enabled: boolean;
  configurationStatus?: 'current' | 'removed' | 'pendingRestart' | 'typeChanged';
  configuredType?: string;
  preferredPort: number;
  settings: Settings;
  status: string;
  port: number | null;
  restarts: number;
  lastAction?: string | null;
  effectiveSettings: Settings | null;
  error?: string | null;
}
export interface ServiceList {
  snapshotAt: number;
  revision: string;
  materialsStatus: 'ok' | 'disabled' | 'unavailable' | 'degraded' | 'unknown';
  configuredKeys: Record<string, boolean>;
  autoEngineCatalog: AutoEngine[];
  defaultAutoEngineOrder: string[];
  services: Service[];
}
export interface Session {
  authenticated: boolean;
  csrfToken?: string;
}
export interface SetupStatus {
  setupRequired: boolean;
  codePath: string | null;
  expiresInSeconds: number;
  expired: boolean;
}
export interface GatewaySettings {
  maxModelRequestMiB: number;
  maxConcurrentModelRequests: number;
  modelRequestBodyTimeoutSeconds: number;
  enableCorsProxy: boolean;
}
export interface GatewaySnapshot {
  revision: string;
  saved: GatewaySettings;
  effective: GatewaySettings;
  defaults: GatewaySettings;
  ranges: Record<Exclude<keyof GatewaySettings, 'enableCorsProxy'>, { minimum: number; maximum: number }>;
  restartRequired: boolean;
}
export interface SettingsChange {
  revision: string;
  settings: Settings;
  key?: string;
}

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  imageIssue?: { position: number; reason: string };
  constructor(status: number, code: string, message: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}
export const adminApiPrefix = '/vastarmorai/admin/api';
export const knowledgeRoot = '/materials-sync/knowledge';
export const adminReadTimeoutMs = 30_000;
let csrf = '';
export function setCsrf(token?: string) {
  csrf = token ?? '';
}

// Buffered replies can arrive even when the transport has already been aborted.
export async function whileActive<T>(signal: AbortSignal, start: () => Promise<T>): Promise<T> {
  signal.throwIfAborted();
  let abort: () => void;
  const stopped = new Promise<never>((_, reject) => {
    abort = () => reject(signal.reason);
    signal.addEventListener('abort', abort, { once: true });
  });
  try {
    const result = await Promise.race([start(), stopped]);
    signal.throwIfAborted();
    return result;
  } finally {
    signal.removeEventListener('abort', abort!);
  }
}

export async function api<T>(path: string, method = 'GET', body?: unknown, signal?: AbortSignal): Promise<T> {
  signal?.throwIfAborted();
  if (method !== 'GET' && method !== 'HEAD') return send<T>(path, method, body, signal);

  // Keep the deadline through both success and error bodies. View cancellation
  // and shorter library deadlines still take precedence over this fallback.
  const deadline = new AbortController();
  const read = signal ? AbortSignal.any([signal, deadline.signal]) : deadline.signal;
  const timer = setTimeout(() => deadline.abort(new ApiError(408, 'read_timeout', '')), adminReadTimeoutMs);
  try {
    return await whileActive(read, () => send<T>(path, method, body, read));
  } finally {
    clearTimeout(timer);
  }
}

async function send<T>(path: string, method: string, body: unknown, signal?: AbortSignal): Promise<T> {
  const headers = new Headers({ Accept: 'application/json' });
  const readOnly = method === 'GET' || method === 'HEAD';
  const upload = method === 'POST' && path.startsWith(knowledgeRoot + '/upload?') && body instanceof File;
  if (!readOnly) {
    headers.set('Content-Type', upload ? 'application/octet-stream' : 'application/json');
    if (csrf) headers.set('X-CSRF-Token', csrf);
  }
  const response = await fetch(adminApiPrefix + path, {
    method,
    headers,
    credentials: 'same-origin',
    cache: 'no-store',
    keepalive: method === 'DELETE' && path.startsWith('/materials-sync/tickets/'),
    signal,
    redirect: 'error',
    body: readOnly ? undefined : upload ? body : JSON.stringify(body ?? {}),
  });
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    const failure = new ApiError(response.status, String(error?.error ?? ''), String(error?.detail ?? ''));
    const issue = error?.imageIssue;
    if (upload && failure.status === 400 && failure.code === 'invalid_fields'
        && Number.isSafeInteger(issue?.position) && issue.position > 0 && typeof issue.reason === 'string') {
      failure.imageIssue = { position: issue.position, reason: issue.reason };
    }
    throw failure;
  }
  return response.status === 204 || method === 'HEAD' ? {} as T : await response.json() as T;
}

export function passwordHint(t: Localize) {
  return t(
    '新密码至少 15 个字符，最多 1024 个 UTF-8 字节，不能使用旧版默认密码。',
    'Use at least 15 characters and at most 1024 UTF-8 bytes. The previous default password is prohibited.',
  );
}

export function passwordError(value: string, confirmation: string, t: Localize) {
  if (Array.from(value).length < 15 || new TextEncoder().encode(value).length > 1024)
    return passwordHint(t);
  return value === confirmation ? '' : t('两次输入的新密码不一致。', 'The new passwords do not match.');
}

export function readableError(error: unknown, t: Localize): string {
  if (!(error instanceof ApiError))
    return t(
      '无法连接管理服务。请检查服务状态后重试。',
      'Cannot reach the manager. Check the service and try again.',
    );
  if (error.status === 429)
    return t('尝试次数过多，请稍后重试。', 'Too many attempts. Try again later.');
  if (error.code === 'stale_revision')
    return t(
      '配置已被其他操作更新。请重新载入配置后再保存。',
      'Configuration has changed. Reload the settings before saving.',
    );
  if (error.code === 'knowledge_queue_mismatch')
    return t(
      '导入队列与当前资料库不匹配。录入和任务处理已暂停。请停服核对原库及配套的原队列文件，恢复后再核对任务。不要删除队列或用副本替换。',
      'The import queue does not match the library. Imports and task processing are paused. Stop the services and check the original library and its matching queue file. Do not delete or replace the queue with a copy. Check the tasks after recovery.',
    );
  if (error.imageIssue) {
    const { position, reason } = error.imageIssue;
    const description = new Map([
      ['reference', 'Use a relative path within the selected folder and upload the page and image together. For a public site, you can also enter the HTTPS page address under “Public web page”.'],
      ['missing', 'Image missing. Select the page and image in the same batch and keep their relative folder structure.'],
      ['format', 'Invalid or unsupported image. Check that it is a PNG, JPEG, GIF, WebP or BMP.'],
      ['size', 'The page and its images exceed 32 MiB. Reduce the image size and try again.'],
    ]).get(reason);
    if (description) return t(error.message, `Body image #${position}. ${description}`);
  }
  const messages: Record<string, [string, string]> = {
    invalid_credentials: ['密码不正确，请重新输入。', 'Incorrect password. Try again.'],
    invalid_password: ['密码不符合长度或安全要求。', 'The password does not meet the length or security requirements.'],
    invalid_setup_code: ['设置码不正确，请重新读取本机文件。', 'Incorrect setup code. Check the local file again.'],
    setup_expired: ['设置码已过期，请获取新码。', 'The code has expired. Request a new one.'],
    setup_complete: ['已完成设密，请使用新密码登录。', 'Setup is complete. Sign in with the new password.'],
    setup_required: ['请先设置管理密码。', 'Set the administrator password first.'],
    setup_unavailable: ['无法安全生成设置码。请检查运行目录权限，修复后重启服务。', 'Cannot securely create a setup code. Check the run directory permissions and restart the service.'],
    maintenance: ['服务正在维护，请稍后重试。', 'Maintenance is in progress. Try again later.'],
    credential_write_failed: ['无法保存新密码。', 'The new password could not be saved.'],
    settings_unavailable: ['暂时无法读取服务配置。', 'Service settings are currently unavailable.'],
    settings_write_failed: ['未能保存配置。请检查目录权限后重试。', 'Settings could not be saved. Check directory permissions and try again.'],
    analytics_unavailable: ['暂时无法读取用量统计。', 'Usage analytics are currently unavailable.'],
    read_timeout: ['读取管理数据超时，请重试。', 'The request timed out. Try again.'],
    materials_write_unknown: ['操作结果未知。请刷新并核对当前状态，系统不会自动重复提交。', 'Outcome unknown. Refresh and check the current state. This request will not be resent automatically.'],
    materials_entry_mismatch: ['返回的原件与所选资料不一致，请重新载入后核对。', 'The returned document does not match the selection. Reload to check again.'],
    materials_report_mismatch: ['任务报告与提交凭据不一致，请按任务号重新查询。', 'This report does not match the submitted task. Check again using the task ID.'],
    materials_read_timeout: ['资料库读取超时，请重试或重新载入。', 'Library read timed out. Retry or reload.'],
    materials_unavailable: ['资料库暂不可用，请检查服务状态。', 'Materials are unavailable. Check the service status.'],
    materials_busy: ['资料库正在执行其他任务，请稍后重试。', 'Another materials task is running. Try again later.'],
    materials_not_found: ['资料或下载凭据已失效，请刷新后重试。', 'This item or download has expired. Refresh and try again.'],
    materials_download_failed: ['未能准备下载文件，请重试。', 'Could not prepare the download. Try again.'],
    unknown_service: ['该实例已从配置中移除。', 'This instance is no longer configured.'],
    invalid_settings: ['配置校验失败。', 'Settings validation failed.'],
    operation_failed: ['实例操作失败。', 'The instance operation failed.'],
  };
  if (messages[error.code]) {
    const label = t(...messages[error.code]);
    return error.message ? label + ' ' + error.message : label;
  }
  if (error.status === 401)
    return t(
      '密码无效或登录已过期，请重新登录。',
      'The password is incorrect or your session has expired.',
    );
  if (error.status === 403)
    return t(
      '此操作未获授权。请刷新页面后再试。',
      'This action was denied. Refresh the page and try again.',
    );
  return error.message || t('操作失败', 'Operation failed') + ' (' + (error.code || error.status) + ')';
}

export function statusLabel(status: string, t: Localize) {
  const labels: Record<string, [string, string]> = {
    ok: ['正常', 'Healthy'],
    degraded: ['部分异常', 'Degraded'],
    unavailable: ['不可用', 'Unavailable'],
    running: ['运行中', 'Running'],
    ready: ['运行中', 'Running'],
    starting: ['启动中', 'Starting'],
    stopping: ['停止中', 'Stopping'],
    stopped: ['已停止', 'Stopped'],
    disabled: ['已停用', 'Disabled'],
    failed: ['故障', 'Failed'],
    error: ['故障', 'Failed'],
    pending: ['等待启动', 'Pending'],
    unknown: ['未知', 'Unknown'],
  };
  const label = labels[status];
  return label ? t(...label) : status;
}
export function live(service: Service) {
  return service.status === 'running' || service.status === 'ready';
}

export function canEditSettings(service: Service) {
  return (service.configurationStatus ?? 'current') === 'current'
    && ['websearch', 'materials'].includes(service.type);
}

// Match AdminSettings.apply and Supervisor.change_instance. The server alone
// can tell whether a supplied key differs from the one already stored.
export function settingsImpact(services: Service[], selected: Service, settings: Settings, keyEntered: boolean) {
  const restarts: string[] = [], ifKeyChanges: string[] = [], retries: string[] = [];
  for (const row of services) {
    if (!canEditSettings(row)) continue;
    const current = row.id === selected.id;
    const saved = current ? settings : row.settings;
    const apply = current && (!sameSettings(saved, row.settings) ||
      (live(row) && (!row.effectiveSettings || !sameSettings(saved, row.effectiveSettings))));
    const shared = keyEntered && selected.type === 'websearch' && settings.provider && settings.provider !== 'auto'
      && row.type === 'websearch' && saved.provider === settings.provider;
    if (!apply && !shared) continue;
    if (live(row)) (apply ? restarts : ifKeyChanges).push(row.id);
    else if (row.enabled && row.status === 'failed') retries.push(row.id);
  }
  return { restarts, ifKeyChanges, retries };
}

// Keep the editor mounted while another administrator starts or stops the process.
export function stableService(service: Service): boolean {
  return live(service) || ['stopped', 'disabled', 'failed', 'error'].includes(service.status);
}

export function canRunAction(service: Service, action: ServiceAction): boolean {
  if (!stableService(service)) return false;
  if (service.configurationStatus === 'pendingRestart') return false;
  if (service.configurationStatus === 'removed' || service.configurationStatus === 'typeChanged')
    return action === 'stop' && live(service);
  if (action === 'start') return !live(service);
  if (action === 'restart') return live(service);
  return service.enabled || live(service);
}

export const providers = [
  ['auto', 'Auto'],
  ['brave', 'Brave'],
  ['tavily', 'Tavily'],
  ['exa', 'Exa'],
  ['perplexity', 'Perplexity'],
  ['deepseek', 'DeepSeek'],
] as const;
