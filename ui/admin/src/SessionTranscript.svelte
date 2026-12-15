<script lang="ts">
  import { tick, untrack } from 'svelte';
  import { ApiError, type Language, type Localize } from './api';
  import type { ArchivedMessage, MessageBatch, SessionRequest, SessionTreePage } from './session-data';
  import type { ArchiveBody } from './session-reader-data';
  import { buildSessionTree, type TreeNode } from './session-tree';
  import SessionTree from './SessionTree.svelte';
  import SessionPath from './SessionPath.svelte';

  let { detail, seed = null, treeComplete = true, liveNodes = [], liveBodies = new Map(), liveCurrent = null,
    removedLiveIds = new Set(), onSelection, onVisible, onArchived, request, language, t, checkDownload, onError }: {
    detail: SessionTreePage; seed?: MessageBatch | null; treeComplete?: boolean;
    liveNodes?: TreeNode[]; liveBodies?: ReadonlyMap<string, ArchivedMessage>; liveCurrent?: string | null;
    removedLiveIds?: ReadonlySet<string>; onSelection?: (id: string | null) => void;
    onVisible?: (ids: string[]) => void; onArchived?: (message: ArchivedMessage, revision: number) => void;
    request: SessionRequest; language: Language; t: Localize;
    checkDownload: (path: string) => Promise<boolean>; onError: (error: unknown) => void;
  } = $props();
  let lastStructure: TreeNode[] = [];
  const liveTopology = $derived.by(() => {
    // Live previews change as the first characters arrive. They need no new graph layout.
    if (liveNodes.length !== lastStructure.length || liveNodes.some((node, index) => {
      const old = lastStructure[index];
      return node.id !== old.id || node.parent !== old.parent || node.role !== old.role ||
        node.type !== old.type || node.toolOwner !== old.toolOwner || node.toolCallIndex !== old.toolCallIndex;
    })) lastStructure = liveNodes;
    return lastStructure;
  });
  const liveById = $derived(new Map(liveNodes.filter(node => !removedLiveIds.has(node.id)).map(node => [node.id, node])));
  const archived = $derived(new Map(detail.nodes.map(node => [node.id, node])));
  const model = $derived.by(() => {
    const merged = new Map(archived);
    // The live feed can withdraw a draft, but only an archive read can remove
    // its published counterpart (including after a gateway cache restart).
    for (const node of liveTopology) if (!removedLiveIds.has(node.id)) merged.set(node.id, node);
    return buildSessionTree([...merged.values()]);
  });
  const base = $derived('/sessions/' + encodeURIComponent(detail.id));
  const currNode = $derived(liveCurrent && !removedLiveIds.has(liveCurrent) ? liveCurrent : detail.currNode);
  let selected = $state<string | null>(untrack(() => {
    // /live and /view race independently. Only the opening archive can make a
    // default selection; early delivery of a new draft must not select it.
    if (!detail.revision) return null;
    if (detail.currNode && archived.has(detail.currNode)) return detail.currNode;
    return detail.nodes.find(node => node.type !== 'root')?.id ?? detail.nodes[0]?.id ?? null;
  }));
  let removed = $state(false);
  let graph = $state<SessionTree>();
  let reader = $state<SessionPath>();
  let branch = $state<'all' | 'current'>('all');
  const currentPath = $derived(new Set(currNode ? model.path(currNode).map(node => node.id) : []));
  let previous = $state.raw(new Map<string, ArchiveBody>());
  const path = $derived(selected ? model.path(selected) : []);
  let returnSelection: string | null = null;

  $effect(() => {
    if (selected && treeComplete && !model.nodes.has(selected)) {
      selected = null;
      removed = true;
      branch = 'all';
    }
  });
  $effect(() => {
    const id = selected;
    untrack(() => onSelection?.(id));
  });
  function select(id: string) {
    if (!model.nodes.has(id)) return;
    if (branch === 'current' && !currentPath.has(id)) branch = 'all';
    if (id === selected) return;
    previous = reader?.snapshot(new Set(model.path(id).map(node => node.id))) ?? new Map();
    removed = false;
    selected = id;
  }
  async function selectFromReader(id: string) {
    select(id);
    await tick();
    if (selected === id) await reader?.focusSelected();
  }
  function changeBranch(event: Event) {
    const next = (event.currentTarget as HTMLSelectElement).value;
    if (next === 'current' && currNode && model.nodes.has(currNode)) {
      returnSelection = selected;
      branch = 'current';
      select(currNode);
    } else {
      branch = 'all';
      if (returnSelection) select(returnSelection);
    }
  }
  async function focusGraph() {
    if (branch === 'current') {
      branch = 'all';
      await tick();
    }
    graph?.focusSelected();
  }
  async function readLabel(id: string, cursor: string | null) {
    if (cursor?.startsWith('live:') || (!cursor && liveById.has(id))) {
      const query = new URLSearchParams({ message: id });
      if (cursor) query.set('cursor', cursor.slice(7));
      const page = await request<{ cursor: string; more: boolean; reset: boolean;
        body: { id: string; content: string; reasoningContent: string; status: string } | null
      }>(base + '/live?' + query);
      if (!page.body || page.body.id !== id || (cursor && page.reset) || page.body.status === 'gap') {
        throw new Error('Live label is unavailable');
      }
      const field = cursor ? cursor[5] : page.body.content ? 'c' : 'r';
      const reasoning = field === 'r';
      const value = reasoning ? page.body.reasoningContent : page.body.content;
      // Content precedes reasoning in a snapshot page, and labels use just one field.
      const more = page.more && (reasoning || !page.body.reasoningContent);
      return { text: value, nextCursor: more ? 'live:' + field + ':' + page.cursor : null };
    }
    const query = new URLSearchParams({ message: id, revision: String(detail.revision) });
    if (cursor) query.set('cursor', cursor);
    return request<{ text: string; nextCursor: string | null }>(base + '/label?' + query);
  }
  function labelError(error: unknown) {
    if (error instanceof ApiError && [404, 409].includes(error.status)) onError(error);
  }
</script>

{#if model.nodes.size || branch === 'current'}
  <label class="session-branch">{t('显示范围', 'Show')}
    <select value={branch} onchange={changeBranch}>
      <option value="all">{t('全部分支', 'All branches')}</option>
      <option value="current" disabled={!currNode || !model.nodes.has(currNode)}>{t('WebUI 当前分支', 'Current WebUI branch')}</option>
    </select>
  </label>
{/if}
{#if branch === 'all' && model.nodes.size}
  <SessionTree bind:this={graph} {model} {liveById} {treeComplete} selectedId={selected} {currNode} {t} {select}
    {readLabel} onLabelError={labelError} focusReader={() => { void reader?.focusSelected(); }} />
{/if}
{#if selected}
  {#key selected}
    <SessionPath bind:this={reader} {path} selectedId={selected} {model} {base} revision={detail.revision}
      {archived} {seed} {liveBodies} {removedLiveIds} {onVisible} {onArchived} {request} {language} {t}
      select={selectFromReader} {checkDownload} {onError} {focusGraph} {previous} />
  {/key}
{:else if removed}
  <p class="empty" role="status">{t('所选消息已移除，请选择其他节点。', 'The selected message was removed. Choose another node.')}</p>
{:else if model.nodes.size}
  <p class="empty">{t('选择节点以阅读对话。', 'Select a node to read the conversation.')}</p>
{:else}
  <p class="empty">{detail.revision ? t('这段会话尚无消息。', 'This session has no messages.') : t('正在等待会话消息…', 'Waiting for conversation messages…')}</p>
{/if}
