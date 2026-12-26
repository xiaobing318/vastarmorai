import { onMount, untrack } from 'svelte';
import { knowledgeRoot, type api } from './api';
import { materialReader } from './materials';
import { mergeStatus, type KnowledgeStatus, type StatusUpdate } from './knowledge';

export function knowledgeStatus(request: () => typeof api, revision: () => string, onupdate?: () => void) {
  const controller = new AbortController(), { signal } = controller;
  const read = materialReader(signal);
  let status = $state.raw<KnowledgeStatus>();
  let error = $state<unknown>(null);
  let sequence = 0, polling = false;

  async function refresh() {
    const nonce = ++sequence;
    polling = true;
    try {
      const query = status ? '?' + new URLSearchParams({ revision: status.revision }) : '';
      const update = await read<StatusUpdate>(request(), knowledgeRoot + '/status' + query);
      if (!signal.aborted && nonce === sequence) {
        status = mergeStatus(status, update);
        onupdate?.();
        error = null;
      }
    } catch (e) {
      if (!signal.aborted && nonce === sequence) error = e;
    } finally {
      if (nonce === sequence) polling = false;
    }
  }

  $effect(() => {
    revision();
    untrack(() => void refresh());
  });
  onMount(() => {
    function poll() {
      if (!document.hidden && !polling) void refresh();
    }
    const timer = window.setInterval(poll, 5000);
    document.addEventListener('visibilitychange', poll);
    return () => {
      controller.abort();
      document.removeEventListener('visibilitychange', poll);
      window.clearInterval(timer);
    };
  });
  return { get status() { return status; }, get error() { return error; }, refresh };
}
