import { ApiError } from './api';
import type { ArchiveState, ArchiveView, SessionRequest, SessionTreePage } from './session-data';

export function archiveChanged(error: unknown) {
  return error instanceof ApiError && error.status === 409 &&
    (error.code === 'stale_revision' || error.code === 'snapshot_expired');
}

interface ReaderEvents {
  selected: () => string | null;
  view: (tree: SessionTreePage, seed: ArchiveView | null, complete: boolean) => void;
  seed: (view: ArchiveView) => void;
  status: (state: ArchiveState) => void;
  error: (error: unknown) => void;
}

/** Read only the publication marker while idle. Never clear the previous frame during a fetch. */
export function watchArchive(request: SessionRequest, id: string, events: ReaderEvents) {
  const base = '/sessions/' + encodeURIComponent(id);
  let marker: string | null = null;
  let complete = false;
  let showing = false;
  let stopped = false;
  let rerun = false;
  let retry = 500;
  let timer: number | undefined;
  let controller: AbortController | null = null;
  let rescue: AbortController | null = null;
  let nextRescue = 0;
  let seedRequest = 0;
  let deliveredSeed = 0;

  async function tree(signal: AbortSignal, snapshot: boolean) {
    const first = await request<SessionTreePage>(base + '/tree' + (snapshot ? '?snapshot=1' : ''), 'GET', undefined, signal);
    const nodes = first.nodes.slice();
    let cursor = first.nextCursor;
    while (cursor && !signal.aborted) {
      const params = new URLSearchParams({ cursor, revision: String(first.revision) });
      if (snapshot) params.set('snapshot', '1');
      const page = await request<SessionTreePage>(base + '/tree?' + params, 'GET', undefined, signal);
      if (page.revision !== first.revision) throw new ApiError(409, 'stale_revision', '');
      if (page.nextCursor === cursor) throw new Error('Tree cursor did not advance');
      nodes.push(...page.nodes);
      cursor = page.nextCursor;
    }
    return { ...first, nodes, nextCursor: null };
  }

  function schedule(ms: number) {
    clearTimeout(timer);
    if (!stopped && !document.hidden) timer = window.setTimeout(() => void read(), ms);
  }

  async function read() {
    if (controller || stopped || document.hidden) return;
    const own = new AbortController();
    controller = own;
    const signal = own.signal;
    let delay = 1800;
    try {
      if (showing) {
        const state = await request<ArchiveState>(base + '/state', 'GET', undefined, signal);
        if (signal.aborted) return;
        events.status(state);
        if (complete && marker === identity(state)) { retry = 500; return; }
      }
      const selected = events.selected();
      const query = selected ? '?' + new URLSearchParams({ selected }) : '';
      const serial = ++seedRequest;
      const view = await request<ArchiveView>(base + '/view' + query, 'GET', undefined, signal);
      if (signal.aborted) return;
      const eligible = () => serial >= deliveredSeed && (!events.selected() || view.selectedId === events.selected());
      if (!showing || !complete || !view.revision) {
        const seed = eligible() ? view : null;
        if (seed) deliveredSeed = serial;
        events.view(view, seed, !view.revision);
        showing = true;
      } else if (selected && eligible()) {
        deliveredSeed = serial;
        events.seed(view);
      }
      if (!view.revision) {
        marker = identity(view);
        complete = true;
        return;
      }
      let full: SessionTreePage;
      try {
        full = await tree(signal, false);
      } catch (error) {
        if (signal.aborted || !archiveChanged(error)) throw error;
        full = await tree(signal, true);
      }
      if (signal.aborted) return;
      const same = full.revision === view.revision;
      const seed = same && eligible() ? view : null;
      if (seed) deliveredSeed = serial;
      events.view(full, seed, true);
      showing = complete = true;
      marker = same ? identity(view) : null;
      retry = 500;
    } catch (error) {
      if (signal.aborted) return;
      events.error(error);
      if (error instanceof ApiError && (error.status === 401 || error.status === 403 ||
          error.code === 'session_not_found' || error.code === 'archive_format_unsupported')) {
        stopped = true;
      }
      delay = retry;
      retry = Math.min(10000, retry * 2);
    } finally {
      if (controller === own) {
        controller = null;
        schedule(rerun ? 80 : delay);
        rerun = false;
      }
    }
  }

  function refresh() {
    if (controller) rerun = true;
    else schedule(0);
  }
  async function recover() {
    // A reader can enter a historical branch while a large tree is still being captured.
    // This transaction retrieves the selected body without waiting for that capture or its revision.
    const selected = events.selected();
    if (!selected || !showing || stopped || document.hidden || rescue || Date.now() < nextRescue) return;
    const own = new AbortController();
    const serial = ++seedRequest;
    rescue = own;
    try {
      const view = await request<ArchiveView>(base + '/view?' + new URLSearchParams({ selected }),
        'GET', undefined, own.signal);
      if (!own.signal.aborted && selected === events.selected() && serial >= deliveredSeed) {
        deliveredSeed = serial;
        events.seed(view);
      }
    } catch {
      // The normal state watcher already distinguishes removal, authentication and temporary outages.
    } finally {
      if (rescue === own) { rescue = null; nextRescue = Date.now() + 750; }
    }
  }
  function cancelRecovery() { rescue?.abort(); rescue = null; nextRescue = 0; }
  function visibility() {
    if (document.hidden) {
      clearTimeout(timer);
      controller?.abort();
      cancelRecovery();
    } else refresh();
  }
  document.addEventListener('visibilitychange', visibility);
  void read();
  return {
    refresh, recover, cancelRecovery,
    stop() {
      stopped = true;
      clearTimeout(timer);
      controller?.abort();
      cancelRecovery();
      document.removeEventListener('visibilitychange', visibility);
    },
  };
}

function identity(state: Pick<ArchiveState, 'epoch' | 'revision' | 'manifestDigest'>) {
  return JSON.stringify([state.epoch, state.revision, state.manifestDigest]);
}
