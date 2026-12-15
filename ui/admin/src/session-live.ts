import { ApiError } from './api';
import type { ArchivedMessage, SessionRequest } from './session-data';
import type { TreeNode } from './session-tree';

export interface LiveRow { id: string; title: string; updatedAt: number; epoch: number; active: boolean }
type Status = 'streaming' | 'interrupted' | 'finishing' | 'archived' | 'gap';
interface LiveNode extends TreeNode { generation: number; status: Status; sha256?: string; model?: string }
interface Piece {
  id: string; generation: number; status: Status; sha256?: string;
  contentOffset: number; content: string; reasoningOffset: number; reasoningContent: string; toolCalls?: string;
}
interface Page {
  cursor: string; reset: boolean; nodes: LiveNode[]; currNode: string | null; body: Piece | null; more: boolean;
  removed?: string[];
  structureMore?: boolean;
}
interface Projected extends ArchivedMessage {
  content: string;
  reasoningContent: string;
  generation: number;
  status: Status;
}

// A helper owns one HTTP wait and its retries. Visibility and scope changes invalidate the wait itself.
function polling(run: (signal: AbortSignal) => Promise<void>, failed: (error: unknown) => void) {
  let stopped = false;
  let timer: number | undefined;
  let controller: AbortController | null = null;
  let retry = 300;
  function schedule(delay = 0) {
    clearTimeout(timer);
    if (!stopped && !document.hidden) timer = window.setTimeout(read, delay);
  }
  async function read() {
    if (stopped || document.hidden) return;
    const own = new AbortController();
    controller = own;
    let delay = 0;
    try {
      await run(own.signal);
      retry = 300;
    } catch (error) {
      if (own.signal.aborted) return;
      failed(error);
      if (error instanceof ApiError && [401, 403].includes(error.status)) { stopped = true; return; }
      delay = retry;
      retry = Math.min(retry * 2, 10000);
    } finally {
      if (controller === own) {
        controller = null;
        if (!own.signal.aborted) schedule(delay);
      }
    }
  }
  function restart() {
    controller?.abort();
    schedule();
  }
  document.addEventListener('visibilitychange', restart);
  schedule();
  return {
    restart,
    stop() {
      stopped = true;
      controller?.abort();
      clearTimeout(timer);
      document.removeEventListener('visibilitychange', restart);
    },
  };
}

export function watchLiveList(request: SessionRequest, update: (rows: LiveRow[]) => void, failed: (error: unknown) => void) {
  let cursor = '';
  return polling(async signal => {
    const params = new URLSearchParams();
    if (cursor) params.set('cursor', cursor);
    const page = await request<{ cursor: string; sessions: LiveRow[] }>('/sessions/live' +
      (cursor ? '?' + params : ''), 'GET', undefined, signal);
    if (signal.aborted) return;
    cursor = page.cursor;
    update(page.sessions);
  }, failed);
}

interface DetailEvents {
  structure: (nodes: TreeNode[], current: string | null, removed: ReadonlySet<string>) => void;
  bodies: (records: ReadonlyMap<string, ArchivedMessage>) => void;
  connection: (gap: boolean) => void;
  error: (error: unknown) => void;
  committed: () => void;
}

function append(previous: Projected | undefined, piece: Piece, meta: LiveNode | undefined) {
  const same = previous?.generation === piece.generation;
  const content = same ? previous.content : '';
  const reasoning = same ? previous.reasoningContent : '';
  if (piece.contentOffset !== content.length || piece.reasoningOffset !== reasoning.length) return null;
  const sha = piece.sha256 ?? meta?.sha256;
  const calls = piece.toolCalls ?? (same ? previous.toolCalls : undefined);
  if (same && !piece.content && !piece.reasoningContent && previous.status === piece.status &&
      previous._archiveSHA256 === sha && previous.toolCalls === calls) return previous;
  return {
    ...meta, id: piece.id, role: meta?.role ?? previous?.role ?? 'assistant', type: meta?.type ?? undefined,
    generation: piece.generation, status: piece.status, _archiveSHA256: sha,
    content: content + piece.content, reasoningContent: reasoning + piece.reasoningContent,
    toolCalls: calls,
  } satisfies Projected;
}

export function watchLiveDetail(request: SessionRequest, sessionId: string, events: DetailEvents) {
  const base = '/sessions/' + encodeURIComponent(sessionId) + '/live';
  let message: string | null = null;
  let cursor = '';
  const nodes = new Map<string, LiveNode>();
  const generations = new Map<string, number>();
  const records = new Map<string, Projected>();
  const checked = new Map<string, string>();
  const retired = new Set<string>();
  const removed = new Set<string>();
  let removedSnapshot: ReadonlySet<string> = new Set();
  let current: string | null = null;
  let visible = new Set<string>();
  let stopped = false;
  let auxiliary: AbortController | null = null;
  const fetched = new Map<string, string>();
  const awaitingPreview = new Set<string>();
  const missingFromGateway = new Set<string>();
  let partialTree: { reset:boolean; nodes:Map<string, LiveNode>; removed:Set<string> } | null = null;

  function payload(selected: string | null, after: string, signal: AbortSignal, bodyOnly = false) {
    const params = new URLSearchParams();
    if (selected) params.set('message', selected);
    if (bodyOnly) params.set('bodyOnly', '1');
    if (after) params.set('cursor', after);
    return request<Page>(base + (params.size ? '?' + params : ''), 'GET', undefined, signal);
  }
  function publishBodies() {
    const overlay = new Map<string, ArchivedMessage>();
    for (const [id, record] of records) {
      if (retired.has(id)) continue;
      // Keep the raw high surrogate for the next JS offset, but wait for its low half before painting.
      const open = record.status !== 'finishing' && record.status !== 'archived';
      overlay.set(id, open ? { ...record, content: stripPartial(record.content),
        reasoningContent: stripPartial(record.reasoningContent) } : record);
    }
    events.bodies(overlay);
  }
  function publishStructure() {
    events.structure([...nodes.values()].filter(node => !retired.has(node.id)), current, removedSnapshot);
  }
  function retireConfirmed(id: string) {
    const node = nodes.get(id), record = records.get(id);
    if (!node) return false;
    const sha = node.sha256 ?? (record?.generation === node.generation ? record._archiveSHA256 : undefined);
    if (!sha || checked.get(id) !== sha || retired.has(id)) return false;
    retired.add(id);
    records.delete(id);
    if (id === message) { received = undefined; catchingUp = false; }
    publishBodies();
    return true;
  }
  function applyNodes(page: Page) {
    let changed = false;
    for (const id of page.removed ?? []) {
      if (removed.has(id)) continue;
      removed.add(id);
      missingFromGateway.delete(id);
      removedSnapshot = new Set(removed);
      nodes.delete(id); fetched.delete(id); awaitingPreview.delete(id); checked.delete(id); retired.delete(id);
      if (records.delete(id)) publishBodies();
      if (id === message) received = undefined;
      changed = true;
    }
    if (page.reset) {
      const next = new Set(page.nodes.map(node => node.id));
      const reading = new Set<string>();
      for (const start of [...visible, ...records.keys(), message]) {
        let id = start;
        while (id && !reading.has(id)) {
          reading.add(id);
          id = nodes.get(id)?.parent ?? null;
        }
      }
      for (const id of nodes.keys()) {
        // Keep the last readable projection if the producing gateway lost its live cache.
        if (!next.has(id)) {
          if (reading.has(id) && !retired.has(id)) {
            const old = nodes.get(id)!;
            nodes.set(id, { ...old, status: 'gap' });
            missingFromGateway.add(id);
          } else {
            nodes.delete(id); retired.delete(id); fetched.delete(id); awaitingPreview.delete(id); checked.delete(id);
            missingFromGateway.delete(id);
            changed = true;
          }
        }
      }
    }
    for (const node of page.nodes) {
      if (node.generation < (generations.get(node.id) ?? 0)) continue;
      missingFromGateway.delete(node.id);
      generations.set(node.id, node.generation);
      if (removed.delete(node.id)) { removedSnapshot = new Set(removed); changed = true; }
      const old = nodes.get(node.id);
      if (node.status === 'archived' && (old?.status !== 'archived' || old.sha256 !== node.sha256)) events.committed();
      if (old?.generation !== node.generation) {
        fetched.delete(node.id);
        retired.delete(node.id);
      }
      if (old?.preview !== node.preview) fetched.delete(node.id);
      if (old?.preview !== node.preview || old.generation !== node.generation || old.status !== node.status) {
        awaitingPreview.delete(node.id);
      }
      if (old?.status !== node.status || old.sha256 !== node.sha256) {
        const known = records.get(node.id);
        if (known?.generation === node.generation && node.sha256) {
          known._archiveSHA256 = node.sha256;
          publishBodies();
        }
      }
      nodes.set(node.id, node);
      if (retireConfirmed(node.id)) changed = true;
      if (!old || old.generation !== node.generation || old.parent !== node.parent || old.preview !== node.preview ||
          old.labelTruncated !== node.labelTruncated || old.role !== node.role || old.type !== node.type ||
          old.toolOwner !== node.toolOwner || old.toolCallIndex !== node.toolCallIndex) changed = true;
    }
    if (changed || current !== page.currNode) {
      current = page.currNode;
      publishStructure();
    }
  }
  function collectNodes(page: Page) {
    if (page.reset) partialTree = null;
    if (!page.structureMore && !partialTree) { applyNodes(page); return; }
    partialTree ??= { reset:page.reset, nodes:new Map(), removed:new Set() };
    for (const id of page.removed ?? []) { partialTree.nodes.delete(id); partialTree.removed.add(id); }
    for (const node of page.nodes) { partialTree.removed.delete(node.id); partialTree.nodes.set(node.id, node); }
    if (!page.structureMore) {
      applyNodes({ ...page, reset:partialTree.reset, nodes:[...partialTree.nodes.values()], removed:[...partialTree.removed] });
      partialTree = null;
    }
  }
  // Fetch complete visible live ancestors once per generation. The selected node owns the continuous subscription.
  async function readAncestors() {
    if (auxiliary || stopped || document.hidden) return;
    const wanted = [...visible].find(id => {
      const node = nodes.get(id);
      return node && !missingFromGateway.has(id) && !retired.has(id) && !awaitingPreview.has(id) && id !== message && node.status !== 'archived' &&
        fetched.get(id) !== node.generation + ':' + node.status;
    });
    if (!wanted) return;
    const own = new AbortController();
    auxiliary = own;
    const node = nodes.get(wanted)!;
    try {
      let after = '';
      let record: Projected | undefined;
      let page: Page;
      do {
        page = await payload(wanted, after, own.signal, true);
        if (own.signal.aborted || !visible.has(wanted) || nodes.get(wanted)?.generation !== node.generation) return;
        if (page.reset) record = undefined;
        if (page.body) {
          if (page.body.generation !== node.generation) return;
          record = append(record, page.body, node) ?? undefined;
          if (!record) return;
        }
        after = page.cursor;
      } while (page.more);
      if (record && displayable(record)) {
        if (!caughtUp(record, records.get(wanted))) return;
        records.set(wanted, record);
        publishBodies();
        fetched.set(wanted, node.generation + ':' + node.status);
      } else if (node.preview === nodes.get(wanted)?.preview) awaitingPreview.add(wanted);
    } catch {
      // A failed snapshot gets another opportunity on the next poll or viewport change.
      return;
    } finally {
      if (auxiliary === own) auxiliary = null;
    }
    void readAncestors();
  }

  // The gateway can restart at offset zero while this reader still has a longer trusted frame.
  // Subsequent offsets belong to its new wire baseline, not the text currently on screen.
  let received: Projected | undefined;
  let catchingUp = false;
  function caughtUp(next: Projected, shown?: Projected) {
    return !shown || shown.generation !== next.generation ||
      next.content.startsWith(shown.content) && next.reasoningContent.startsWith(shown.reasoningContent);
  }
  function displayable(record: Projected) {
    return record.content.length > 0 || record.reasoningContent.length > 0 ||
      !!record.toolCalls && record.toolCalls !== '[]' || record.status === 'archived';
  }
  const watch = polling(async signal => {
    const page = await payload(message, cursor, signal);
    if (signal.aborted) return;
    collectNodes(page);
    if (page.reset) { received = undefined; catchingUp = true; }
    const currentGeneration = page.body && page.body.generation >= (generations.get(page.body.id) ?? 0);
    if (currentGeneration && page.body && page.body.id === message && !retired.has(message) && !removed.has(message)) {
      const next = append(received, page.body, partialTree?.nodes.get(message) ?? nodes.get(message));
      if (!next) {
        cursor = ''; received = undefined; catchingUp = true;
        throw new Error('Live message offset changed');
      }
      received = next;
    }
    cursor = page.cursor;
    if (!page.more && currentGeneration && received && message === received.id && !retired.has(message) && !removed.has(message)) {
      if (!catchingUp || caughtUp(received, records.get(message))) {
        catchingUp = false;
        if (displayable(received) && records.get(message) !== received) {
          records.set(message, received);
          publishBodies();
        }
      }
    }
    const status = message && nodes.get(message)?.status;
    events.connection(status === 'gap' || status === 'interrupted' ||
      !!(message && records.has(message) && (catchingUp || !nodes.has(message))));
    void readAncestors();
  }, events.error);
  function visibility() { if (document.hidden) auxiliary?.abort(); }
  document.addEventListener('visibilitychange', visibility);
  return {
    select(id: string | null) {
      if (id === message) return;
      message = id;
      cursor = '';
      partialTree = null;
      received = undefined;
      catchingUp = false;
      auxiliary?.abort();
      watch.restart();
    },
    visible(ids: string[]) {
      visible = new Set(ids);
      let changed = false;
      for (const id of records.keys()) {
        if (!visible.has(id) && id !== message) {
          records.delete(id); changed = true;
        }
      }
      for (const id of checked.keys()) if (!visible.has(id) && id !== message) checked.delete(id);
      for (const id of fetched.keys()) if (!visible.has(id) && id !== message) fetched.delete(id);
      for (const id of awaitingPreview) if (!visible.has(id) && id !== message) awaitingPreview.delete(id);
      if (changed) publishBodies();
      void readAncestors();
    },
    archived(record: ArchivedMessage) {
      if (!record._archiveSHA256 || !visible.has(record.id) && record.id !== message) return;
      if (checked.get(record.id) === record._archiveSHA256) return;
      checked.set(record.id, record._archiveSHA256);
      if (retireConfirmed(record.id)) publishStructure();
    },
    stop() {
      stopped = true;
      auxiliary?.abort();
      watch.stop();
      document.removeEventListener('visibilitychange', visibility);
    },
  };
}

function stripPartial(text: string) {
  const last = text.charCodeAt(text.length - 1);
  return last >= 0xd800 && last <= 0xdbff ? text.slice(0, -1) : text;
}
