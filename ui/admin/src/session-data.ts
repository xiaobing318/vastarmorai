export interface SessionRow {
  id: string;
  revision?: number; // Live-only rows have no committed archive revision.
  title: string;
  titleMayBeTruncated?: boolean;
  titleTruncated?: boolean;
  updatedAt: number;
  receivedAt?: number;
  syncState?: 'pending' | 'committed';
  questionCount?: number;
  models: string[];
}

export interface SessionList {
  sessions: SessionRow[];
  revision: number;
  pendingCount?: number;
  nextCursor: string | null;
}

export interface Download {
  id: string;
  name: string;
  mime: string;
  size?: number;
  original?: boolean;
}

export interface Original extends Download {
  messageId: string;
  index: number;
}

export interface ArchivedExtra {
  name?: string;
  type?: string;
  content?: string;
  size?: number;
  _archiveDownloads?: Download[];
}

export interface ArchivedMessage {
  id: string;
  timestamp?: number;
  role: string;
  content?: unknown;
  reasoningContent?: string;
  thinking?: string;
  parent?: string | null;
  type?: string;
  model?: string;
  toolCalls?: unknown;
  toolCallId?: string;
  extra?: ArchivedExtra[];
  _archiveExportId?: string;
  _archiveSHA256?: string;
}

export interface SessionTreePage {
  id: string;
  revision: number;
  currNode: string | null;
  coverage?: string | null;
  syncState?: 'pending' | 'committed';
  nodes: import('./session-tree').TreeNode[];
  nextCursor: string | null;
}

export interface MessageBatch {
  revision?: number;
  messages: ArchivedMessage[];
  originals: Original[];
  consumed: number;
}

export interface ArchiveState {
  id: string;
  epoch: number;
  revision: number;
  currNode: string | null;
  coverage?: string | null;
  syncState: 'pending' | 'committed';
  manifestDigest: string | null;
}

export interface ArchiveView extends SessionTreePage, Omit<MessageBatch, 'revision'> {
  epoch: number;
  manifestDigest: string | null;
  selectedId: string | null;
}

export type SessionRequest = <T>(path: string, method?: string, body?: unknown, signal?: AbortSignal) => Promise<T>;

export function displayValue(value: unknown): string {
  if (value == null) return '';
  return typeof value === 'string' ? value : JSON.stringify(value, null, 2);
}

interface ToolCall {
  id?: string;
  function?: { name?: string; arguments?: unknown };
}

export function toolCalls(value: unknown): ToolCall[] {
  if (typeof value === 'string') {
    try { value = JSON.parse(value); } catch { return []; }
  }
  return Array.isArray(value)
    ? value.filter((call) => call !== null && typeof call === 'object')
    : [];
}

export function archiveTime(timestamp: number | undefined, language: 'zh' | 'en'): string {
  if (typeof timestamp !== 'number' || !Number.isFinite(new Date(timestamp).getTime())) return '—';
  return new Intl.DateTimeFormat(language === 'zh' ? 'zh-CN' : 'en-GB', {
    dateStyle: 'medium', timeStyle: 'short',
  }).format(timestamp);
}

