// A committed archive with a regenerated answer, parallel tools and a follow-up
// through one of those tools. The selected tool and its parent are on different pages.
export function reviewArchive(date, csrf, expect) {
  const inertText = '<img data-unsafe-archive src=x>';
  const longLabel = 'Regenerated answer '.repeat(8) + '续读🚀e\u0301终点';
  const toolPreview = 'Lookup result · '.repeat(4);
  const message = (id, role, content, parent, extra = {}) => ({
    id, role, content, parent, type: 'text', timestamp: date, ...extra,
  });
  const messages = [
    message('root', 'system', 'System context', null),
    message('u1', 'user', inertText, 'root', {
      _archiveExportId: 'export-u1',
      extra: [
        { name: 'diagram.svg', type: 'image', _archiveDownloads: [
          { id: 'preview-a', name: 'diagram.png', mime: 'image/png', original: false },
        ] },
        { type: 'text', name: 'notes.txt', content: 'Saved text only' },
      ],
    }),
    message('a1', 'assistant', 'Fixture answer', 'u1', {
      model: 'Fixture model', reasoningContent: 'Fixture reasoning',
      toolCalls: ['alpha', 'beta', 'gamma', 'delta'].map(id => ({ type: 'function', id,
        function: { name: id + '_lookup', arguments: '{}' } })),
    }),
    message('t1', 'tool', toolPreview + 'Alpha result', 'a1', { toolCallId: 'alpha' }),
    message('t2', 'tool', toolPreview + 'Beta result', 'a1', { toolCallId: 'beta' }),
    message('t3', 'tool', 0, 'a1', { toolCallId: 'gamma' }),
    message('t4', 'tool', false, 'a1', { toolCallId: 'delta' }),
    message('follow', 'assistant', 'Follow-up after alpha', 't1'),
    message('alternative', 'assistant', longLabel, 'u1'),
    message('edited', 'user', 'Edited question', 'root'),
  ];
  const byId = new Map(messages.map(item => [item.id, item]));
  const original = { id: 'file-a', messageId: 'u1', index: 0, name: 'diagram.svg', mime: 'image/svg+xml', size: 42 };
  const asNode = id => {
    const { parent, role, type, timestamp, content } = byId.get(id);
    const label = typeof content === 'string' ? content : JSON.stringify(content);
    const preview = label.startsWith(toolPreview) ? toolPreview : label.slice(0, 50);
    const labelTruncated = preview.length < label.length;
    return { id, parent, role, type, timestamp, preview,
      labelTruncated, toolOwner: role === 'tool' ? 'a1' : null, toolCallIndex: role === 'tool' ? Number(id[1]) - 1 : null };
  };
  const treeReads = [], bodyReads = [], labelReads = [];
  let blockedRead, blockedLabel;
  const fixture = {
    revision: 7, inertText, longLabel, treeReads, bodyReads, labelReads,
    delayRead(id) {
      const gate = Promise.withResolvers();
      blockedRead = { id, gate };
      return gate.resolve;
    },
    delayLabel() {
      blockedLabel = Promise.withResolvers();
      return blockedLabel.resolve;
    },
    async fetch(endpoint, url, options, respond) {
      const params = url.searchParams;
      if (endpoint.endsWith('/state') || endpoint.endsWith('/view')) {
        const state = { id:'review', epoch:1, revision:fixture.revision, currNode:'t1',
          manifestDigest:String(fixture.revision), coverage:'available-records', syncState:'committed' };
        if (endpoint.endsWith('/state')) return respond(state);
        const selectedId = params.get('selected') || state.currNode;
        const ids = [];
        for (let at = byId.get(selectedId); at; at = byId.get(at.parent)) ids.unshift(at.id);
        return respond({ ...state, selectedId, nodes:ids.map(asNode), nextCursor:null,
          messages: [byId.get(selectedId)], originals: [], consumed:1 });
      }
      if (endpoint === '/sessions/review/tree') {
        const cursor = params.get('cursor');
        expect(!cursor || cursor === 'next-tree-page', 'Invalid tree continuation cursor');
        treeReads.push({ cursor, revision: params.get('revision') });
        if (cursor && params.get('revision') !== String(fixture.revision)) return respond({ error: 'stale_revision' }, 409);
        const ids = cursor ? ['alternative', 't1', 'follow', 'edited', 't3', 't4'] : ['a1', 't2', 'root', 'u1'];
        return respond({ id: 'review', revision: fixture.revision, currNode: 't1',
          coverage: 'available-records', syncState: 'committed', nodes: ids.map(asNode),
          nextCursor: cursor ? null : 'next-tree-page' });
      }
      if (endpoint === '/sessions/review/messages/read') {
        expect(options.method === 'POST' && new Headers(options.headers).get('X-CSRF-Token') === csrf,
          'Message reads must carry the authenticated POST token');
        const { ids, revision } = JSON.parse(options.body);
        expect(Array.isArray(ids) && ids.length > 0 && ids.length <= 20, 'Invalid message read batch');
        if (revision !== fixture.revision) return respond({ error: 'stale_revision' }, 409);
        bodyReads.push({ ids, revision });
        if (blockedRead && ids.includes(blockedRead.id)) {
          const { gate } = blockedRead;
          blockedRead = undefined;
          await gate.promise;
        }
        // Exercise byte-budget continuations independently of the fixture's compact text.
        const consumed = Math.min(2, ids.length);
        const requested = ids.slice(0, consumed);
        expect(requested.every(id => byId.has(id)), 'Unknown message read target');
        return respond({ messages: requested.map(id => byId.get(id)),
          originals: requested.includes('u1') ? [original] : [], consumed });
      }
      if (endpoint === '/sessions/review/label') {
        expect(params.get('revision') === String(fixture.revision), 'Label fetch crossed an archive revision');
        expect(params.get('message') === 'alternative', 'Hover read an unrelated label');
        const cursor = params.get('cursor');
        const accent = longLabel.indexOf('\u0301');
        const segments = [longLabel.slice(0, 62), longLabel.slice(62, accent), longLabel.slice(accent)];
        const index = [null, 'second-label', 'last-label'].indexOf(cursor);
        expect(index >= 0, 'Label did not continue with the opaque server cursor');
        labelReads.push(cursor);
        if (index === 1 && blockedLabel) {
          const gate = blockedLabel;
          blockedLabel = undefined;
          await gate.promise;
        }
        return respond({ text: segments[index], nextCursor: ['second-label', 'last-label', null][index] });
      }
      throw Error('Unexpected archive request ' + endpoint);
    },
  };
  return fixture;
}
