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
  lastAction?: string | null;
  effectiveSettings: Settings | null;
  error?: string | null;
}
export interface ServiceList {
  revision: string;
  configuredKeys: Record<string, boolean>;
  autoEngineCatalog: AutoEngine[];
  defaultAutoEngineOrder: string[];
  services: Service[];
}
export interface Session {
  authenticated: boolean;
  csrfToken?: string;
}
export interface SettingsChange {
  revision: string;
  settings: Settings;
  key?: string;
}

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  constructor(status: number, code: string, message: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}
export const adminApiPrefix = '/vastarmorai/admin/api';
let csrf = '';
export function setCsrf(token?: string) {
  csrf = token ?? '';
}

export async function api<T>(path: string, method = 'GET', body?: unknown, signal?: AbortSignal): Promise<T> {
  const headers = new Headers({ Accept: 'application/json' });
  const readOnly = method === 'GET' || method === 'HEAD';
  if (!readOnly) {
    headers.set('Content-Type', 'application/json');
    if (csrf) headers.set('X-CSRF-Token', csrf);
  }
  const response = await fetch(adminApiPrefix + path, {
    method,
    headers,
    credentials: 'same-origin',
    cache: 'no-store',
    signal,
    body: readOnly ? undefined : JSON.stringify(body ?? {}),
  });
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    throw new ApiError(response.status, String(error?.error ?? ''), String(error?.detail ?? ''));
  }
  return response.status === 204 || method === 'HEAD' ? {} as T : await response.json() as T;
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
  const messages: Record<string, [string, string]> = {
    invalid_credentials: ['密码不正确，请重新输入。', 'Incorrect password. Try again.'],
    invalid_password: ['密码须为 1 至 1024 个 UTF-8 字节。', 'Passwords must be 1 to 1024 UTF-8 bytes.'],
    credential_write_failed: ['无法保存新密码。', 'The new password could not be saved.'],
    settings_unavailable: ['暂时无法读取服务配置。', 'Service settings are currently unavailable.'],
    analytics_unavailable: ['暂时无法读取用量统计。', 'Usage analytics are currently unavailable.'],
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

export function canRunAction(service: Service, action: ServiceAction): boolean {
  if (['starting', 'stopping'].includes(service.status)) return false;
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
