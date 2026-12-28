<script lang="ts">
  import { onMount, tick, untrack } from 'svelte';
  import { SvelteMap, SvelteSet } from 'svelte/reactivity';
  import { ApiError, type Language, type Localize } from './api';
  import { archiveTime, type ArchivedMessage, type MessageBatch, type SessionRequest } from './session-data';
  import { archiveBodies, type ArchiveBody } from './session-reader-data';
  import type { TreeNode, buildSessionTree } from './session-tree';
  import SessionMessage from './SessionMessage.svelte';

  let { path, model, selectedId, base, revision, seed, archived, liveBodies, removedLiveIds, onVisible, onArchived,
    request, language, t, select, checkDownload, onError, focusGraph, previous }: {
    path: TreeNode[]; model: ReturnType<typeof buildSessionTree>; selectedId: string; base: string; revision: number;
    seed: MessageBatch | null; archived: ReadonlyMap<string, TreeNode>; liveBodies: ReadonlyMap<string, ArchivedMessage>;
    removedLiveIds: ReadonlySet<string>;
    onVisible?: (ids: string[]) => void; onArchived?: (message: ArchivedMessage, revision: number) => void;
    request: SessionRequest; language: Language; t: Localize; select: (id: string) => void;
    checkDownload: (path: string) => Promise<boolean>; onError: (error: unknown) => void; focusGraph: () => void;
    previous: Map<string, ArchiveBody>;
  } = $props();

  // Sections keep a long chain navigable while only the nearby rows subscribe to message reads.
  const groups = $derived.by(() => {
    const parts: TreeNode[][] = [];
    // Anchor group keys at the selected end. Prepending older ancestors after /view
    // fills the tree must not remount the selected article and its open disclosures.
    for (let end = path.length; end > 0; end -= 12) parts.push(path.slice(Math.max(0, end - 12), end));
    parts.reverse();
    return parts;
  });
  const near = new SvelteSet<string>();
  const bodies = new SvelteMap<string, ArchiveBody>();
  const seeded = $derived(archiveBodies(seed, seed?.revision ?? revision));
  const lastLive = new SvelteMap<string, ArchivedMessage>();
  const readErrors = new SvelteSet<string>();
  const retained = untrack(() => previous);
  const groupElements = new Map<string, HTMLElement>();
  const rowElements = new Map<string, HTMLElement>();
  const groupSizes = new Map<string, number>();
  const rowSizes = new Map<string, number>();
  const wanted = new Set<string>();
  let groupObserver: IntersectionObserver;
  let rowObserver: IntersectionObserver;
  let scroller: HTMLElement;
  let content: HTMLElement;
  let live = false;
  let inflight: AbortController | null = null;
  let retryTimer: number | undefined;
  let retryDelay = 1000;
  let followSelection = $state(true);
  let pinnedScroll = 0;
  const initialRevision = untrack(() => revision);

  $effect.pre(() => {
    const projections = liveBodies;
    const currentRevision = revision;
    const withdrawn = removedLiveIds;
    untrack(() => {
      if (currentRevision !== initialRevision || (lastLive.has(selectedId) &&
        lastLive.get(selectedId) !== projections.get(selectedId))) followSelection = false;
      for (const [id, message] of projections) {
        if (!withdrawn.has(id) && (id === selectedId || wanted.has(id))) lastLive.set(id, message);
      }
    });
  });
  function published(id: string) {
    const cached = bodies.get(id);
    return cached?.revision === revision ? cached : seeded.get(id) ?? cached;
  }
  $effect.pre(() => {
    const records = seeded;
    const viewRevision = revision;
    untrack(() => {
      for (const [id, record] of records) {
        if (id !== selectedId && !rowElements.has(id) && !wanted.has(id)) continue;
        if (record.revision === viewRevision || bodies.get(id)?.revision !== viewRevision) bodies.set(id, record);
        if (record.revision === viewRevision) onArchived?.(record.message, record.revision);
      }
    });
  });
  $effect(() => {
    const currentRevision = revision;
    archived;
    untrack(() => {
      inflight?.abort();
      inflight = null;
      clearTimeout(retryTimer);
      retryDelay = 1000;
      void readVisible();
    });
  });
  $effect(() => {
    for (const id of lastLive.keys()) {
      if (removedLiveIds.has(id) || (!liveBodies.has(id) && published(id)?.revision === revision)) lastLive.delete(id);
    }
  });

  function revealEndpoint() {
    if (!followSelection) return;
    const selected = rowElements.get(selectedId);
    if (!selected) scroller.scrollTop = scroller.scrollHeight;
    else {
      const window = scroller.getBoundingClientRect();
      const row = selected.getBoundingClientRect();
      if (row.height >= scroller.clientHeight || row.top < window.top) scroller.scrollTop += row.top - window.top;
      else if (row.bottom > window.bottom) scroller.scrollTop += row.bottom - window.bottom;
    }
    pinnedScroll = scroller.scrollTop;
  }
  function releaseOnScroll() {
    const end = Math.max(0, scroller.scrollHeight - scroller.clientHeight);
    if (Math.abs(scroller.scrollTop - Math.min(pinnedScroll, end)) > 2) followSelection = false;
  }
  function releaseForDisclosure(event: MouseEvent) {
    if (event.target instanceof Element && event.target.closest('.session-message summary')) {
      followSelection = false;
    }
  }

  function roleName(role: string) {
    switch (role) {
      case 'user': return t('用户', 'User');
      case 'assistant': return t('助手', 'Assistant');
      case 'tool': return t('工具', 'Tool');
      case 'system': return t('系统', 'System');
      default: return role;
    }
  }
  function watchGroup(element: HTMLElement, id: string) {
    groupElements.set(id, element);
    groupObserver?.observe(element);
    return { destroy() { groupObserver?.unobserve(element); groupElements.delete(id); } };
  }
  function watchRow(element: HTMLElement, id: string) {
    rowElements.set(id, element);
    rowObserver?.observe(element);
    return { destroy() {
      rowObserver?.unobserve(element);
      if (rowElements.get(id) === element) {
        wanted.delete(id);
        bodies.delete(id);
        lastLive.delete(id);
        rowElements.delete(id);
      }
    } };
  }
  function forgetRow(id: string, element: HTMLElement) {
    wanted.delete(id);
    if (bodies.has(id) || seeded.has(id) || liveBodies.has(id)) {
      rowSizes.set(id, element.getBoundingClientRect().height);
      bodies.delete(id);
    }
    if (id !== selectedId) lastLive.delete(id);
  }
  async function readVisible() {
    if (!live || document.hidden || inflight || !revision) return;
    const controller = new AbortController();
    inflight = controller;
    const requestedRevision = revision;
    let ids: string[] = [];
    try {
      while (!controller.signal.aborted) {
        ids = [...wanted].filter(id => archived.has(id) && published(id)?.revision !== requestedRevision).slice(0, 20);
        if (!ids.length) break;
        const batch = await request<MessageBatch>(base + '/messages/read', 'POST',
          { ids, revision: requestedRevision }, controller.signal);
        if (controller.signal.aborted || revision !== requestedRevision) break;
        if (!Number.isInteger(batch.consumed) || batch.consumed < 1 || batch.consumed > ids.length ||
            batch.messages.length !== batch.consumed || batch.messages.some((m, i) => m.id !== ids[i])) {
          throw new Error('Invalid message batch');
        }
        for (const [id, record] of archiveBodies(batch, requestedRevision)) {
          if (wanted.has(id)) bodies.set(id, record);
          readErrors.delete(id);
          onArchived?.(record.message, requestedRevision);
        }
        retryDelay = 1000;
        // Unconsumed IDs remain wanted. Let layout settle after a large answer before reading the suffix.
        await new Promise<void>((done) => requestAnimationFrame(() => done()));
      }
    } catch (error) {
      if (!controller.signal.aborted) {
        for (const id of ids) readErrors.add(id);
        onError(error);
        if (!(error instanceof ApiError && [401, 403].includes(error.status))) {
          clearTimeout(retryTimer);
          retryTimer = window.setTimeout(() => void readVisible(), retryDelay);
          retryDelay = Math.min(retryDelay * 2, 15000);
        }
      }
    } finally {
      if (inflight === controller) inflight = null;
    }
  }
  export function snapshot(nextPath: Set<string>) {
    const shared = new Map<string, ArchiveBody>();
    const window = scroller.getBoundingClientRect();
    for (const [id, element] of rowElements) {
      if (!nextPath.has(id)) continue;
      const record = published(id);
      const row = element.getBoundingClientRect();
      if (record && row.bottom > window.top && row.top < window.bottom) shared.set(id, record);
    }
    return shared;
  }
  export async function focusSelected() {
    const node = path.at(-1);
    if (!node) return;
    const group = groups.at(-1)!;
    near.add(group.at(-1)!.id);
    await tick();
    const row = rowElements.get(node.id);
    if (live && row) {
      row.focus({ preventScroll: true });
      row.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    }
  }
  onMount(() => {
    live = true;
    groupObserver = new IntersectionObserver((entries) => {
      if (!live) return;
      for (const entry of entries) {
        const element = entry.target as HTMLElement;
        const id = element.dataset.groupId!;
        if (entry.isIntersecting) near.add(id);
        else if (near.has(id)) {
          groupSizes.set(id, entry.boundingClientRect.height);
          near.delete(id);
        }
      }
    }, { root: scroller, rootMargin: '320px 0px' });
    rowObserver = new IntersectionObserver((entries) => {
      if (!live) return;
      for (const entry of entries) {
        const element = entry.target as HTMLElement;
        const id = element.dataset.messageId!;
        if (rowElements.get(id) !== element) continue;
        if (entry.isIntersecting) {
          wanted.add(id);
          const shared = retained.get(id);
          const initial = seeded.get(id);
          const record = initial ?? shared;
          if (record && bodies.get(id)?.revision !== revision) bodies.set(id, record);
          retained.delete(id);
        } else forgetRow(id, element);
      }
      // Keep only records visible in both selections, including across very large sibling answers.
      retained.clear();
      onVisible?.([...wanted]);
      for (const id of wanted) {
        const record = published(id);
        if (record?.revision === revision) onArchived?.(record.message, record.revision);
      }
      void readVisible();
    }, { root: scroller, rootMargin: '360px 0px' });
    for (const element of groupElements.values()) groupObserver.observe(element);
    for (const element of rowElements.values()) rowObserver.observe(element);
    const resize = new ResizeObserver(revealEndpoint);
    resize.observe(content);
    resize.observe(scroller);
    scroller.addEventListener('scroll', releaseOnScroll);
    scroller.addEventListener('click', releaseForDisclosure, true);
    function visibility() {
      if (document.hidden) inflight?.abort();
      else void readVisible();
    }
    document.addEventListener('visibilitychange', visibility);
    revealEndpoint();
    return () => {
      live = false;
      inflight?.abort();
      clearTimeout(retryTimer);
      resize.disconnect();
      document.removeEventListener('visibilitychange', visibility);
      scroller.removeEventListener('scroll', releaseOnScroll);
      scroller.removeEventListener('click', releaseForDisclosure, true);
      groupObserver.disconnect();
      rowObserver.disconnect();
      onVisible?.([]);
      retained.clear();
    };
  });
</script>

<div class="session-path-toolbar">
  <h2>{t('对话路径', 'Conversation path')}</h2>
  <button class="session-reader-return text-action" onclick={focusGraph}>{t('返回所选节点', 'Return to selected node')}</button>
</div>
<section class="session-transcript" class:follow-selection={followSelection} aria-label={t('对话路径', 'Conversation path')} bind:this={scroller}
  onwheel={() => { followSelection = false; }} ontouchstart={() => { followSelection = false; }}>
  <div bind:this={content}>
  {#each groups as group (group.at(-1)!.id)}
    {@const first = group.at(-1)!.id}
    <div data-group-id={first} use:watchGroup={first}
      style:min-height={near.has(first) ? undefined : (groupSizes.get(first) ?? group.length * 120) + 'px'}>
      {#if near.has(first)}
        {#each group as node (node.id)}
          {@const record = published(node.id)}
          {@const draft = removedLiveIds.has(node.id) ? undefined :
            liveBodies.get(node.id) ?? (!record || record.revision !== revision ? lastLive.get(node.id) : undefined)}
          {@const message = draft ?? record?.message}
          <article class="session-message" class:user-message={node.role === 'user'} class:selected-message={node.id === selectedId}
            data-message-id={node.id} tabindex="-1" use:watchRow={node.id}
            style:min-height={message ? undefined : (rowSizes.get(node.id) ?? 104) + 'px'}>
            <header>
              <h2>{node.type === 'root' && !node.preview ? t('会话起点', 'Conversation start') : roleName(node.role)}</h2>
              {#if message?.model}<span>{message.model}</span>{/if}
              <time>{archiveTime(node.timestamp, language)}</time>
            </header>
            {#if message}
              <SessionMessage {base} revision={record?.revision ?? 0} {message} originals={record?.originals ?? []}
                archive={record?.message ?? null} streaming={!!draft}
                results={(model.toolResults.get(node.id) ?? []).map((id) => model.nodes.get(id)!)}
                {t} {checkDownload} {select} />
            {:else if !archived.has(node.id)}
              <div class="session-placeholder">{t('正在等待实时内容…', 'Waiting for live content…')}</div>
            {:else if !readErrors.has(node.id)}
              <div class="session-placeholder">{t('正在载入消息…', 'Loading message…')}</div>
            {/if}
            {#if readErrors.has(node.id)}
              <small class="session-placeholder" role="status">{t('暂时未能更新此消息，正在重试。', 'Could not update this message. Retrying.')}</small>
            {/if}
          </article>
        {/each}
      {/if}
    </div>
  {/each}
  </div>
</section>
