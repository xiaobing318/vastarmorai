import assert from 'node:assert/strict';
import test from 'node:test';
import {buildSessionTree, firstTreeRow, layoutTree, type TreeNode} from '../src/session-tree.ts';

function node(id: string, parent: string | null = null, role = 'user', toolOwner?: string): TreeNode {
  return {id, parent, role, toolOwner, preview: id, labelTruncated: false};
}

test('indexes unordered forks by actual parents, including continuation through folded tools', () => {
  const model = buildSessionTree([
    node('follow', 'tool-a'), node('assistant', 'root', 'assistant'), node('alternative', 'root', 'assistant'),
    node('tool-b', 'assistant', 'tool', 'assistant'), node('root'),
    node('tool-a', 'assistant', 'tool', 'assistant'), node('foreign-result', 'alternative', 'tool', 'assistant'),
  ]);
  assert.deepEqual(model.roots, ['root']);
  assert.deepEqual(model.path('follow').map(n => n.id), ['root', 'assistant', 'tool-a', 'follow']);
  assert.deepEqual(model.path('foreign-result').map(n => n.id), ['root', 'alternative', 'foreign-result']);
  assert.deepEqual(model.toolResults.get('assistant'), ['tool-b', 'tool-a', 'foreign-result']);
  assert.deepEqual(model.toolReferences.get('assistant'), ['foreign-result']);
  const folded = layoutTree(model, new Set(), new Set());
  assert.deepEqual(folded.order.map(n => n.id), ['root', 'assistant', 'alternative', 'foreign-result']);
  assert.equal(folded.positions.get('assistant')!.toolContinuations, true);
  const expanded = layoutTree(model, new Set(), new Set(['assistant']));
  assert.equal(expanded.positions.get('follow')!.depth, 3);
  assert.equal(expanded.positions.get('foreign-result')!.depth, 2);
  assert.equal(expanded.positions.size, model.nodes.size);
  assert.deepEqual(expanded.positions.get('assistant')!.visibleChildren, ['tool-b', 'tool-a']);
});

test('makes cycles, orphans, and multiple roots individually reachable without inventing ancestry', () => {
  const model = buildSessionTree([node('orphan', 'missing'), node('self', 'self'), node('a', 'b'),
    node('b', 'c'), node('c', 'a'), node('root'), node('child', 'root')]);
  assert.deepEqual([...model.detached], ['orphan', 'self', 'a']);
  assert.deepEqual(model.path('b').map(n => n.id), ['a', 'c', 'b']);
  assert.deepEqual(model.path('missing'), []);
  assert.equal(layoutTree(model, new Set(), new Set()).order.length, 7);
});

test('lays out deep chains without recursion and looks up visible fork lanes', () => {
  const chain = Array.from({length: 35_000}, (_, i) => node(String(i), i ? String(i - 1) : null));
  const deep = buildSessionTree(chain);
  const layout = layoutTree(deep, new Set(), new Set());
  assert.equal(layout.columns.length, chain.length);
  assert.equal(layout.rows, 1);
  assert.equal(deep.path('34999').length, chain.length);
  const wide = buildSessionTree([node('root'), ...chain.slice(0, 1000).map(n => ({...n, parent: 'root'}))]);
  const result = layoutTree(wide, new Set(), new Set());
  assert.equal(result.positions.get('root')!.row, 499.5);
  assert.equal(firstTreeRow(result.columns[1], 764.5), 765);
  assert.equal(firstTreeRow(result.columns[0], 764.5, true), 0);
  assert.equal(result.positions.get('765')!.siblingIndex, 766);
});
