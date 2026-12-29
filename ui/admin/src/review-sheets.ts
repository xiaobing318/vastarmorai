import type { Localize } from './api';
import type { Proof, TextSource } from './knowledge';

export const reviewPageSize = 20;
export const guideLimit = 1000;
export const choices = ['accept', 'original', 'guide'] as const;
export type Choice = typeof choices[number];
export type SheetFilter = 'pending' | 'deferred' | 'restricted' | 'conflict' | 'all';
export type Queue = Exclude<SheetFilter, 'all'> | 'automatic';
export type ReviewCounts = Record<Queue, number>;

export interface Sheet {
  sheetId: string;
  origin: TextSource;
  title: string;
  path?: string;
  entryId?: string;
  counts: ReviewCounts;
  restricted?: boolean;
  conflict?: boolean;
}

export interface SheetItem {
  itemId: string;
  location: string;
  sourceLocation?: string;
  text: string;
  basis?: string;
  scope?: string;
  condition?: string;
  proof?: Proof;
  state: 'automatic' | 'pending' | 'restricted' | 'approved' | 'rejected' | 'revoked';
  queue: Queue | null;
  choices: Choice[];
  reason?: string;
  original: {
    text?: string;
    visual?: boolean;
    sha256?: string;
    name?: string;
    records?: Record<string, unknown>[];
    preview?: boolean;
  };
}

interface Page<T> {
  version: number;
  revision: string;
  epoch: number;
  total: number;
  items: T[];
}

export type Sheets = Page<Sheet> & { totals: ReviewCounts };
export type SheetPage = Page<SheetItem> & Sheet & { snapshot: string };

export interface Decision {
  itemId: string;
  choice: Choice;
  guide?: string;
}

export type Draft = Decision | { itemId: string; choice: 'exclude' };

type Target = Pick<SheetPage, 'sheetId' | 'version' | 'revision' | 'epoch' | 'snapshot'> & {operationId: string};
export type ReviewChunk = Target & { seq: number; last: boolean; items: Decision[] };

export interface Receipt {
  operationId: string;
  sheetId: string;
  state: 'staging' | 'staged' | 'queued' | 'processing' | 'done' | 'failed' | 'aborted' | 'expired';
  seq?: number;
  digest?: string;
  version?: number;
  revision?: string;
  accepted?: number;
  original?: number;
  guided?: number;
  message?: string;
}

export function allowed(sheet: Sheet, item: SheetItem, choice: Choice) {
  if (sheet.restricted || sheet.conflict || !item.choices?.includes(choice)) return false;
  if (item.queue === 'conflict' || item.proof?.decision === 'conflict') return false;
  if (item.state === 'restricted') return choice === 'guide';
  if (item.state === 'pending') return true;
  return choice !== 'accept' && (item.state === 'automatic' || item.state === 'approved');
}

export function batchEligible(scope: SheetFilter, sheet: Sheet, item: SheetItem) {
  return scope === 'pending' && item.queue === 'pending' && item.state === 'pending' && allowed(sheet, item, 'accept');
}

export function queueLabel(queue: Queue, t: Localize) {
  switch (queue) {
    case 'pending': return t('待处理', 'Pending');
    case 'conflict': return t('证据冲突', 'Conflicting evidence');
    case 'deferred': return t('已搁置', 'Deferred');
    case 'restricted': return t('受限', 'Restricted');
    case 'automatic': return t('自动通过', 'Auto-approved');
  }
}

export function validCounts(a: ReviewCounts, b: ReviewCounts = a) {
  return (['pending', 'conflict', 'deferred', 'restricted', 'automatic'] as const)
    .every(key => Number.isSafeInteger(a?.[key]) && a[key] >= 0 && a[key] === b?.[key]);
}

// Build the local image path from the pinned sheet. Never fetch a URL supplied by an original.
export function reviewPreview(path: string, page: SheetPage, item: SheetItem) {
  if (item.original?.preview !== true) return '';
  const params = new URLSearchParams({ version: String(page.version), revision: page.revision, epoch: String(page.epoch),
    snapshot: page.snapshot, itemId: item.itemId });
  return path + '/preview?' + params;
}

export function guideIssue(value = '') {
  // Check the full input before trimming, including format characters such as a leading BOM.
  if (/(?![\n\t])[\p{Cc}\p{Cf}\p{Cs}]/u.test(value)) return 'character';
  if (!value.trim() || Array.from(value).length > guideLimit) return 'length';
}

export function validGuide(value = '') {
  return guideIssue(value) === undefined;
}

export function choiceLabel(choice: Choice, t: Localize) {
  switch (choice) {
    case 'accept': return t('接受模型观点', 'Accept model interpretation');
    case 'original': return t('拒绝模型观点，采用原资料', 'Reject interpretation and use the original');
    case 'guide': return t('自定义观点', 'Custom guidance');
  }
}

// Measure the same UTF-8 JSON body that api() sends, including escapes and the envelope.
export function reviewChunks(page: SheetPage, operationId: string, drafts: Iterable<Draft>) {
  const { sheetId, version, revision, epoch, snapshot } = page;
  const target = { operationId, sheetId, version, revision, epoch, snapshot };
  const chunks: ReviewChunk[] = [];
  const seen = new Set<string>();
  const encoder = new TextEncoder();
  const bytes = (value: unknown) => encoder.encode(JSON.stringify(value)).length;
  const next = (): ReviewChunk => ({ ...target, seq: chunks.length, last: false, items: [] });
  let chunk = next(), size = bytes(chunk);
  for (const draft of drafts) {
    const { itemId, choice } = draft;
    if (!itemId || seen.has(itemId)) throw Error('Invalid review item');
    seen.add(itemId);
    if (choice === 'exclude') continue;
    if (!choices.includes(choice) || (choice === 'guide' && !validGuide(draft.guide))) throw Error('Invalid decision');
    const item: Decision = choice === 'guide' ? { itemId, choice, guide: draft.guide!.trim() } : { itemId, choice };
    const length = bytes(item);
    if (chunk.items.length && (chunk.items.length >= 50 || size + length + 1 > 32768)) {
      chunks.push(chunk);
      chunk = next();
      size = bytes(chunk);
    }
    size += length + Number(chunk.items.length > 0);
    if (size > 32768) throw Error('Review item too large');
    chunk.items.push(item);
  }
  if (!chunk.items.length) throw Error('No decisions');
  chunk.last = true;
  chunks.push(chunk);
  return chunks;
}

export function validStage(chunk: ReviewChunk, reply: Pick<Receipt, 'operationId' | 'state' | 'seq' | 'digest'>) {
  return reply?.operationId === chunk.operationId && reply.seq === chunk.seq &&
    (chunk.last ? reply.state === 'staged' && typeof reply.digest === 'string' && !!reply.digest : reply.state === 'staging');
}

export function validReceipt(id: string, reply: Receipt, chunks?: ReviewChunk[]) {
  if (!id || reply?.operationId !== id || !reply.sheetId || (chunks && reply.sheetId !== chunks[0].sheetId)) return false;
  if (reply.state === 'staged' || reply.state === 'staging') {
    if (!Number.isSafeInteger(reply.seq) || reply.seq! < 0) return false;
    const chunk = chunks?.[reply.seq!];
    return !chunks || !!chunk && validStage(chunk, reply);
  }
  return ['queued', 'processing', 'done', 'failed', 'aborted', 'expired'].includes(reply.state);
}

export function sheetCounts({ counts }: Pick<Sheet, 'counts'>, t: Localize) {
  return (['pending', 'conflict', 'deferred', 'restricted', 'automatic'] as const)
    .map(queue => queueLabel(queue, t) + ' ' + counts[queue]).join(' · ');
}

const reasons: Record<string, string> = {
  '该官网资料尚未通过来源核验': 'This website source has not been verified.',
  '请等待同一原件及位置的独立复核': 'Awaiting independent verification of this location in the original.',
  '审核证据不完整或当前画面受限': 'Incomplete review evidence or a restricted image.',
  '复核与原件存在冲突，暂不能采纳': 'Verification conflicts with the original. Acceptance is unavailable.',
  '缺少独立复核证据': 'Missing independent verification evidence.',
  '原件已撤下': 'Original withdrawn.',
  '已保留原件并拒绝此观点': 'The original was kept and this interpretation rejected.',
  '此位置已有明确否决': 'This location has an explicit rejection.',
  '原件不完整或受限': 'Incomplete or restricted original.',
  '现有证据互相冲突': 'The available evidence conflicts.',
  '缺少可独立核对的原件依据': 'The original lacks independently verifiable evidence.',
  '请对照原件与独立复核依据': 'Check the original against the independent evidence.',
};

export function reviewReason(reason: string, t: Localize) {
  return Object.hasOwn(reasons, reason) ? t(reason, reasons[reason]) : reason;
}
