export interface TreeNode {
  id: string;
  parent: string | null;
  role: string;
  type?: string | null;
  timestamp?: number;
  preview: string;
  labelTruncated: boolean;
  toolOwner?: string | null;
  toolCallIndex?: number | null;
}

export function buildSessionTree(records: TreeNode[]) {
  const nodes = new Map(records.map(node => [node.id, node]));
  const parents = new Map<string, string>();
  const children = new Map<string, string[]>();
  const toolResults = new Map<string, string[]>();
  const toolReferences = new Map<string, string[]>();
  const detached = new Set<string>();
  const roots: string[] = [];

  function append(map: Map<string, string[]>, key: string, id: string) {
    const list = map.get(key);
    if (list) list.push(id);
    else map.set(key, [id]);
  }
  for (const node of nodes.values()) {
    if (node.parent && nodes.has(node.parent)) parents.set(node.id, node.parent);
    else if (node.parent) detached.add(node.id);
    if (node.role === 'tool' && node.toolOwner && nodes.has(node.toolOwner)) {
      append(toolResults, node.toolOwner, node.id);
    }
  }

  // Every valid parent edge is kept. Break one edge per cycle to make each
  // damaged component independently navigable, including self-parent records.
  const visited = new Set<string>();
  for (const id of nodes.keys()) {
    if (visited.has(id)) continue;
    const walk = new Set<string>();
    let cursor: string | undefined = id;
    while (cursor !== undefined && !visited.has(cursor)) {
      if (walk.has(cursor)) {
        parents.delete(cursor);
        detached.add(cursor);
        break;
      }
      walk.add(cursor);
      cursor = parents.get(cursor);
    }
    for (const seen of walk) visited.add(seen);
  }
  for (const id of nodes.keys()) {
    const parent = parents.get(id);
    if (parent === undefined) roots.push(id);
    else append(children, parent, id);
    const node = nodes.get(id)!;
    if (node.role === 'tool' && node.toolOwner && nodes.has(node.toolOwner) && node.toolOwner !== parent) {
      append(toolReferences, node.toolOwner, id);
    }
  }

  function path(id: string) {
    const ancestry: TreeNode[] = [];
    let cursor: string | undefined = id;
    while (cursor !== undefined && nodes.has(cursor)) {
      ancestry.push(nodes.get(cursor)!);
      cursor = parents.get(cursor);
    }
    return ancestry.reverse();
  }
  return {nodes, roots, parents, children, toolResults, toolReferences, detached, path};
}

export type SessionTreeModel = ReturnType<typeof buildSessionTree>;

export interface TreePosition {
  id: string;
  depth: number;
  row: number;
  order: number;
  firstRow: number;
  lastRow: number;
  visibleChildren: string[];
  toolCount: number;
  toolContinuations: boolean;
  siblingIndex: number;
  siblingCount: number;
}

/** One horizontal lane per leaf. Columns stay vertically sorted for windowed rendering. */
export function layoutTree(model: SessionTreeModel, closed: Set<string>, openTools: Set<string>) {
  const order: TreePosition[] = [];
  const positions = new Map<string, TreePosition>();
  const columns: TreePosition[][] = [];
  const stack = model.roots.map((id, index) => ({id, depth: 0, index, count: model.roots.length})).reverse();
  while (stack.length) {
    const {id, depth, index, count} = stack.pop()!;
    const kids = model.children.get(id) ?? [];
    const paired = (child: string) => model.nodes.get(child)?.toolOwner === id;
    const toolCount = kids.reduce((count, child) => count + Number(paired(child)), 0);
    const visibleChildren = closed.has(id) ? [] : openTools.has(id) ? kids : kids.filter(child => !paired(child));
    const toolContinuations = kids.some(child => paired(child) && model.children.has(child));
    const position = {id, depth, row: 0, firstRow: 0, lastRow: 0, order: order.length, visibleChildren,
      toolCount, toolContinuations, siblingIndex: index + 1, siblingCount: count};
    order.push(position);
    positions.set(id, position);
    (columns[depth] ??= []).push(position);
    for (let i = visibleChildren.length - 1; i >= 0; i--) {
      stack.push({id: visibleChildren[i], depth: depth + 1, index: i, count: visibleChildren.length});
    }
  }
  let leaf = 0;
  // Reverse preorder visits children first, assigning leaf lanes right to left.
  for (let i = order.length - 1; i >= 0; i--) {
    const position = order[i];
    const kids = position.visibleChildren;
    if (kids.length) {
      position.firstRow = positions.get(kids[0])!.row;
      position.lastRow = positions.get(kids[kids.length - 1])!.row;
      position.row = (position.firstRow + position.lastRow) / 2;
    } else {
      position.firstRow = position.lastRow = position.row = -leaf++;
    }
  }
  for (const position of order) {
    position.row += leaf - 1;
    position.firstRow += leaf - 1;
    position.lastRow += leaf - 1;
  }
  return {order, positions, columns, rows: leaf};
}

/** Start of the visible interval, or items.length if the interval follows the column. */
export function firstTreeRow(items: TreePosition[], minimum: number, edge = false) {
  let low = 0, high = items.length;
  while (low < high) {
    const middle = Math.floor((low + high) / 2);
    if ((edge ? items[middle].lastRow : items[middle].row) < minimum) low = middle + 1;
    else high = middle;
  }
  return low;
}
