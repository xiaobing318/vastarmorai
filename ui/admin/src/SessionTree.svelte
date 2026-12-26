<script lang="ts">
  import {tick, untrack} from 'svelte';
  import type {Localize} from './api';
  import {firstTreeRow, layoutTree, type SessionTreeModel, type TreeNode, type TreePosition} from './session-tree';
  import NodeLabel from './NodeLabel.svelte';

  let {model, liveById, treeComplete = true, selectedId, currNode, t, select, readLabel, focusReader, onLabelError}: {
    model: SessionTreeModel;
    liveById?: ReadonlyMap<string, TreeNode>;
    treeComplete?: boolean;
    selectedId: string | null;
    currNode: string | null;
    t: Localize;
    select: (id: string) => void;
    readLabel: (id: string, cursor: string | null) => Promise<{text: string; nextCursor: string | null}>;
    focusReader: () => void;
    onLabelError?: (error: unknown) => void;
  } = $props();

  // All graph coordinates are in rem, including at browser/text zoom.
  const nodeWidth = 14, columnStep = 16.5, rowStep = 7, inset = 1;
  const x = (depth: number) => inset + depth * columnStep;
  const y = (row: number) => inset + row * rowStep;
  const midY = (row: number) => y(row) + 2.125;
  let closed = $state(new Set<string>()), openTools = $state(new Set<string>());
  const layout = $derived(layoutTree(model, closed, openTools));
  // A new sibling adds a lane inside the graph. Keep the reading pane below
  // it at the same screen position; the graph can be resized independently.
  const initialHeight = untrack(() => treeComplete
    ? Math.min(23, inset * 2 + (Math.max(1, layout.rows) - 1) * rowStep + 6) : 23);
  let scroller: HTMLDivElement;
  let rem = $state(16), width = $state(0), height = $state(0);
  let left = $state(0), top = $state(0);
  let focusedId = $state<string | null>(null);
  let hover = $state<{id: string; pointer: number} | null>(null);
  const componentId = $props.id();
  const referencePanelId = componentId + '-tool-references';
  const references = $derived(focusedId && openTools.has(focusedId) && !closed.has(focusedId)
    ? model.toolReferences.get(focusedId) ?? [] : []);
  const referencePageSize = 20;
  let referencePage = $state(0);
  const buttons = new Map<string, HTMLButtonElement>();
  // Browsers clamp CSS layout sizes on very deep/wide conversations. Scale just
  // the scrollbar range; the mounted viewport and its 14rem nodes remain 1:1.
  const maxCanvas = 4_000_000;
  const logicalWidth = $derived((inset * 2 + Math.max(0, layout.columns.length - 1) * columnStep + nodeWidth) * (rem || 16));
  const logicalHeight = $derived((inset * 2 + Math.max(0, layout.rows - 1) * rowStep + 6) * (rem || 16));
  const canvasWidth = $derived(Math.min(maxCanvas, logicalWidth));
  const canvasHeight = $derived(Math.min(maxCanvas, logicalHeight));
  const scaleX = $derived(canvasWidth > width ? (logicalWidth - width) / (canvasWidth - width) : 1);
  const scaleY = $derived(canvasHeight > height ? (logicalHeight - height) / (canvasHeight - height) : 1);
  const graphLeft = $derived(left * scaleX), graphTop = $derived(top * scaleY);
  const windowed = $derived.by(() => {
    const unit = rem || 16;
    const startCol = Math.max(0, Math.floor((graphLeft / unit - inset) / columnStep) - 1);
    const endCol = Math.min(layout.columns.length - 1, Math.ceil(((graphLeft + width) / unit - inset) / columnStep) + 1);
    const startRow = (graphTop / unit - inset) / rowStep - 1;
    const endRow = ((graphTop + height) / unit - inset) / rowStep + 1;
    const entries: TreePosition[] = [];
    const lines: string[] = [];
    for (let depth = startCol; depth <= endCol; depth++) {
      const col = layout.columns[depth];
      const nearX = x(depth), hub = nearX + (nodeWidth + columnStep) / 2;
      for (let i = firstTreeRow(col, startRow); i < col.length && col[i].row <= endRow; i++) {
        const p = col[i];
        entries.push(p);
        if (depth) lines.push(`M ${nearX} ${midY(p.row)} h ${-(columnStep - nodeWidth) / 2}`);
        if (p.visibleChildren.length) lines.push(`M ${nearX + nodeWidth} ${midY(p.row)} H ${hub}`);
      }
      // A tall fork may pass through this viewport with both endpoints off-screen.
      for (let i = firstTreeRow(col, startRow, true); i < col.length && col[i].firstRow <= endRow; i++) {
        const p = col[i];
        if (p.visibleChildren.length > 1) {
          lines.push(`M ${hub} ${midY(Math.max(p.firstRow, startRow))} V ${midY(Math.min(p.lastRow, endRow))}`);
        }
      }
    }
    // A focused item must remain mounted when the mouse scrolls the viewport elsewhere.
    const focused = focusedId && layout.positions.get(focusedId);
    if (focused && !entries.includes(focused)) entries.push(focused);
    return {entries, lines: lines.join(' ')};
  });
  function roleLabel(node: TreeNode) {
    switch (node.role) {
      case 'user': return t('用户', 'User');
      case 'assistant': return t('助手', 'Assistant');
      case 'tool': return t('工具', 'Tool');
      case 'system': return t('系统', 'System');
      default: return node.role;
    }
  }
  function fallback(node: TreeNode) {
    if (node.type === 'root') return t('会话起点', 'Conversation start');
    if (model.toolResults.has(node.id)) return t('工具调用', 'Tool calls');
    if (node.role === 'tool') return t('工具结果', 'Tool result');
    return t('查看消息', 'View message');
  }
  function register(button: HTMLButtonElement, id: string) {
    buttons.set(id, button);
    return {destroy() { buttons.delete(id); }};
  }
  function setFocus(id: string) {
    if (focusedId !== id) referencePage = 0;
    focusedId = id;
  }
  function reveal(id: string) {
    const path = model.path(id);
    const nextClosed = new Set(closed), nextTools = new Set(openTools);
    for (let i = 1; i < path.length; i++) {
      const parent = path[i - 1].id;
      nextClosed.delete(parent);
      if (path[i].toolOwner === parent) nextTools.add(parent);
    }
    if (nextClosed.size !== closed.size) closed = nextClosed;
    if (nextTools.size !== openTools.size) openTools = nextTools;
  }
  function place(id: string) {
    const pos = layout.positions.get(id);
    if (!pos || !scroller) return;
    const unit = rem || 16;
    const px = x(pos.depth) * unit, py = y(pos.row) * unit;
    const fit = (start: number, size: number, visible: number, scroll: number) =>
      start < scroll ? start - unit : start + size > scroll + visible ? start + size - visible + unit : scroll;
    scroller.scrollLeft = Math.max(0, fit(px, nodeWidth * unit, scroller.clientWidth, scroller.scrollLeft * scaleX) / scaleX);
    scroller.scrollTop = Math.max(0, fit(py, 6 * unit, scroller.clientHeight, scroller.scrollTop * scaleY) / scaleY);
    left = scroller.scrollLeft;
    top = scroller.scrollTop;
  }
  $effect(() => {
    const id = selectedId;
    let active = true;
    untrack(() => {
      if (hover?.id !== id) hover = null;
      if (id && model.nodes.has(id)) {
        setFocus(id);
        reveal(id);
        void tick().then(() => { if (active) place(id); });
      }
    });
    return () => { active = false; };
  });
  $effect(() => {
    if (focusedId && !model.nodes.has(focusedId)) focusedId = null;
  });
  let previousModel = untrack(() => model);
  $effect.pre(() => {
    const nextModel = model;
    if (nextModel === previousModel) return;
    previousModel = nextModel;
    // A fork inserted above this lane changes its coordinates even when the
    // same focused DOM button remains mounted. Anchor the *visible* lane.
    untrack(() => {
      if (!scroller || !buttons.size) return;
      const view = scroller.getBoundingClientRect();
      const startX = view.left + scroller.clientLeft, startY = view.top + scroller.clientTop;
      const focused = document.activeElement?.closest<HTMLElement>('[data-node-id]')?.dataset.nodeId;
      let anchor: { id: string; x: number; y: number } | undefined;
      let nearest = Infinity;
      for (const [id, button] of buttons) {
        if (!nextModel.nodes.has(id)) continue;
        const rect = button.getBoundingClientRect();
        if (rect.right <= startX || rect.left >= startX + scroller.clientWidth ||
            rect.bottom <= startY || rect.top >= startY + scroller.clientHeight) continue;
        const dx = rect.left - startX, dy = rect.top - startY;
        const score = id === focused ? -1 : dx * dx + dy * dy;
        if (score < nearest) { nearest = score; anchor = { id, x: dx, y: dy }; }
      }
      if (!anchor) return;
      const { id, x: dx, y: dy } = anchor;
      const oldLeft = scroller.scrollLeft, oldTop = scroller.scrollTop;
      void tick().then(() => {
        if (!scroller?.isConnected || model !== nextModel ||
            scroller.scrollTop !== oldTop || scroller.scrollLeft !== oldLeft) return;
        const position = layout.positions.get(id);
        if (!position) return;
        scroller.scrollLeft = Math.max(0, (x(position.depth) * (rem || 16) - dx) / scaleX);
        scroller.scrollTop = Math.max(0, (y(position.row) * (rem || 16) - dy) / scaleY);
        left = scroller.scrollLeft;
        top = scroller.scrollTop;
      });
    });
  });
  async function focusNode(id: string) {
    setFocus(id);
    place(id);
    await tick();
    if (focusedId === id) buttons.get(id)?.focus({preventScroll: true});
  }
  async function openReference(id: string) {
    reveal(id);
    select(id);
    await tick();
    await focusNode(id);
  }
  export async function focusSelected() {
    if (!selectedId) return;
    const id = selectedId;
    reveal(id);
    await tick();
    if (id !== selectedId) return;
    scroller.scrollIntoView({block: 'nearest'});
    await focusNode(id);
  }
  function toggle(id: string, toolsOnly: boolean) {
    referencePage = 0;
    const next = new Set(toolsOnly ? openTools : closed);
    if (next.has(id) && !(toolsOnly && closed.has(id))) next.delete(id);
    else next.add(id);
    if (toolsOnly) openTools = next;
    else closed = next;
    if (toolsOnly && closed.has(id)) {
      const branch = new Set(closed);
      branch.delete(id);
      closed = branch;
    }
    if (selectedId && !layout.positions.has(selectedId)) select(id);
    void focusNode(id);
  }
  function keys(event: KeyboardEvent, item: TreePosition) {
    const id = item.id;
    let target: string | undefined;
    switch (event.key) {
      case 'ArrowDown': target = layout.order[item.order + 1]?.id; break;
      case 'ArrowUp': target = layout.order[item.order - 1]?.id; break;
      case 'Home': target = layout.order[0]?.id; break;
      case 'End': target = layout.order[layout.order.length - 1]?.id; break;
      case 'ArrowRight':
        if (closed.has(id)) toggle(id, false);
        else if (model.toolResults.has(id) && !openTools.has(id)) toggle(id, true);
        else target = item.visibleChildren[0];
        break;
      case 'ArrowLeft':
        if (!closed.has(id) && openTools.has(id) && model.toolResults.has(id)) toggle(id, true);
        else if (item.visibleChildren.length) toggle(id, false);
        else target = model.parents.get(id);
        break;
      default: return;
    }
    event.preventDefault();
    if (target) void focusNode(target);
  }
  function enter(event: PointerEvent, id: string) {
    if (event.pointerType === 'mouse' || (event.pointerType === 'pen' && !event.buttons)) {
      hover = {id, pointer: event.pointerId};
    }
  }
  function leave(event: PointerEvent, id: string) {
    if (hover?.id === id && hover.pointer === event.pointerId) hover = null;
  }
</script>

<div class="graph-toolbar">
  <h2>{t('会话分支', 'Conversation branches')}</h2>
  {#if selectedId}<button type="button" class="text-action" onclick={focusReader}>{t('阅读所选路径', 'Read selected path')} ↓</button>{/if}
</div>
<div class="session-tree-scroll" style:height={initialHeight + 'rem'} bind:this={scroller} bind:clientWidth={width} bind:clientHeight={height}
  role="tree" aria-label={t('会话分支', 'Conversation branches')} tabindex="-1"
  onscroll={event => { left = event.currentTarget.scrollLeft; top = event.currentTarget.scrollTop; }}>
  <span class="rem-unit" aria-hidden="true" bind:clientWidth={rem}></span>
  <div class="tree-canvas" role="presentation" style:width={canvasWidth + 'px'} style:height={canvasHeight + 'px'}>
    {#if width && height && rem}
      <svg aria-hidden="true" class="tree-edges" style:left={left + 'px'} style:top={top + 'px'}
        {width} {height} viewBox={`${graphLeft / rem} ${graphTop / rem} ${width / rem} ${height / rem}`}>
        <path d={windowed.lines} fill="none" stroke="currentColor" stroke-width="1.5" vector-effect="non-scaling-stroke" />
      </svg>
    {/if}
    {#each windowed.entries as item (item.id)}
      {@const node = liveById?.get(item.id) ?? model.nodes.get(item.id)!}
      {@const hasChildren = model.children.has(item.id)}
      {@const linkedCount = model.toolResults.get(item.id)?.length ?? 0}
      {@const selected = selectedId === item.id}
      {@const current = currNode === item.id}
      <div class="graph-entry" role="presentation"
        style:left={x(item.depth) * (rem || 16) + left - graphLeft + 'px'}
        style:top={y(item.row) * (rem || 16) + top - graphTop + 'px'}>
        <button type="button" role="treeitem" class="graph-node" class:selected use:register={item.id}
          data-node-id={item.id} aria-level={item.depth + 1} aria-selected={selected}
          aria-posinset={item.siblingIndex} aria-setsize={item.siblingCount}
          aria-expanded={hasChildren ? item.visibleChildren.length > 0 : undefined}
          tabindex={focusedId === item.id || (!focusedId && item.order === 0) ? 0 : -1}
          onfocus={() => setFocus(item.id)}
          onkeydown={(event) => keys(event, item)}
          onpointerenter={(event) => enter(event, item.id)} onpointerleave={(event) => leave(event, item.id)}
          onpointercancel={(event) => leave(event, item.id)} onclick={() => select(item.id)}>
          <span class="node-heading"><strong>{roleLabel(node)}</strong>
            {#if current}<small>{t('WebUI 当前', 'WebUI current')}</small>{/if}
          </span>
          <NodeLabel {node} fallback={fallback(node)} hovered={hover?.id === item.id} {readLabel} {onLabelError}
            retryHint={t('未能读取剩余文字，重新悬停可重试。', 'Could not read the rest of this label. Hover again to retry.')} />
          {#if selected || model.detached.has(item.id)}
            <span class="node-status">{selected ? t('正在查看', 'Viewing') : ''}
              {model.detached.has(item.id) ? t('父链不完整', 'Incomplete ancestry') : ''}</span>
          {/if}
        </button>
        {#if hasChildren || linkedCount}
          <div class="node-actions">
            {#if (model.children.get(item.id)?.length ?? 0) > item.toolCount}
              <button type="button" tabindex={focusedId === item.id ? 0 : -1} data-children-for={item.id}
                aria-expanded={!closed.has(item.id)} onclick={() => toggle(item.id, false)}>
                {closed.has(item.id) ? t('展开分支', 'Expand branches') : t('收起分支', 'Fold branches')}</button>
            {/if}
            {#if linkedCount}
              <button type="button" tabindex={focusedId === item.id ? 0 : -1} data-tools-for={item.id}
                aria-expanded={!closed.has(item.id) && openTools.has(item.id)}
                aria-controls={focusedId === item.id && references.length ? referencePanelId : undefined}
                onclick={() => toggle(item.id, true)}>{t('工具结果', 'Tool results')} ({linkedCount}){item.toolContinuations ? t(' · 后续对话', ' · Replies') : ''}</button>
            {/if}
          </div>
        {/if}
      </div>
    {/each}
  </div>
</div>
{#if references.length}
  <section id={referencePanelId} class="tool-references" aria-label={t('关联工具结果', 'Linked tool results')}>
    <strong>{t('位于其他节点下的工具结果', 'Tool results elsewhere in the tree')}</strong>
    {#each references.slice(referencePage * referencePageSize, (referencePage + 1) * referencePageSize) as id, index (id)}
      {@const result = model.nodes.get(id)!}
      <button type="button" class="text-action" data-tool-reference={id} onclick={() => openReference(id)}>
        ↗ {t('定位结果', 'Go to result')} {referencePage * referencePageSize + index + 1} · {result.preview || roleLabel(result)}
      </button>
    {/each}
    {#if references.length > referencePageSize}
      <div>
        <button type="button" disabled={!referencePage} onclick={() => referencePage--}>{t('上一页', 'Previous')}</button>
        <button type="button" disabled={(referencePage + 1) * referencePageSize >= references.length} onclick={() => referencePage++}>{t('下一页', 'Next')}</button>
      </div>
    {/if}
  </section>
{/if}

<style>
  .graph-toolbar { display:flex; align-items:center; justify-content:space-between; gap:.75rem; margin-bottom:.45rem; }
  .graph-toolbar h2 { font-size:1rem; margin:0; }
  .graph-toolbar button { font-size:.875rem; }
  .session-tree-scroll { position:relative; width:100%; min-height:8rem; max-height:23rem; resize:vertical; overflow:auto; overscroll-behavior:contain;
    border:1px solid var(--line); border-radius:9px; background:#f7f9f7; }
  .rem-unit { position:absolute; width:1rem; height:0; pointer-events:none; }
  .tree-canvas { position:relative; min-width:100%; overflow:hidden; }
  .tree-edges { position:absolute; pointer-events:none; color:#7c9186; }
  .graph-entry { position:absolute; width:14rem; }
  .graph-node { width:14rem; height:4.25rem; display:flex; flex-direction:column; align-items:stretch;
    justify-content:center; gap:.1rem; padding:.3rem .65rem; text-align:left; background:white; border:1px solid #aebfb4;
    border-radius:8px; color:var(--ink); line-height:1.25; }
  .graph-node:hover { border-color:var(--green); }
  .graph-node.selected { background:#e7f3e9; border-color:var(--green); box-shadow:inset 0 0 0 1px var(--green); }
  .node-heading { display:flex; justify-content:space-between; align-items:baseline; gap:.3rem; }
  .node-heading strong { overflow:hidden; white-space:nowrap; text-overflow:ellipsis; font-size:.83rem; }
  .node-heading small, .node-status { font-size:.68rem; color:var(--green); white-space:nowrap; }
  .node-actions { display:flex; align-items:center; gap:.3rem; margin-top:.12rem; }
  .node-actions button { padding:0 .35rem; min-height:1.55rem; color:var(--green); font-size:.74rem;
    border:1px solid transparent; background:transparent; }
  .node-actions button:hover { background:var(--wash); border-color:var(--line); }
  .tool-references { display:grid; gap:.35rem; padding:.65rem 0; font-size:.85rem; }
  .tool-references > button { width:fit-content; max-width:100%; text-align:start; overflow-wrap:anywhere; }
</style>
