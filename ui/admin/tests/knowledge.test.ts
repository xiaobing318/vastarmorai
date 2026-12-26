import test from 'node:test';
import assert from 'node:assert/strict';
import { adminApiPrefix, api, knowledgeRoot, setCsrf } from '../src/api.ts';
import { analysisLevels, gapCount, rangeLabel, reviewable, textGaps, unverifiedRows, unverifiedCount, proofState, reviewRows, approvalLabel, batchCounts, batchIssue, batchOutcome, decisionAccepted, skipNote, skippedLocations, deferredReason, fileIssue, jobControls, matchingOriginal, officialScope,
  collectionCounts, entryState, filterEntries, mergeStatus, officialState, targetName, uploadOrder, type Entry, type Upload } from '../src/knowledge.ts';

const t = (_zh: string, en: string) => en;
const item = (name: string, size = 42): Upload => ({ name, file: { size } as File });

test('folder imports strip one root and preserve paths, NFC, spaces and document relationships', () => {
  const name = '试验 + 甲 1.png';
  assert.equal(targetName({name} as File), name);
  assert.equal(targetName({name, webkitRelativePath: 'data/cafe\u0301/' + name} as File), 'café/' + name);
  const input = ['site/index.html', 'a.pdf', 'site/image.png', 'site/INDEX2.HTM'].map(name => item(name));
  assert.deepEqual(uploadOrder(input).map(x => x.name), ['a.pdf', 'site/image.png', 'site/index.html', 'site/INDEX2.HTM']);
  assert.equal(input[0].name, 'site/index.html');
});

test('unsafe or invalid choices are visible to the operator before upload', () => {
  for (const name of ['../doc.txt', 'root//a.txt', 'a/./c.txt', 'a\\c.txt', 'a:sample.txt', '/a.txt', 'bad\0a.txt',
    'invalid.bin', 'archive.zip', 'x'.repeat(252) + '.docx']) assert.ok(fileIssue(item(name), t), name);
  assert.ok(fileIssue(item('a.txt', 0), t));
  assert.ok(fileIssue(item('a.txt', 32 * 1024 * 1024 + 1), t));
  assert.equal(fileIssue(item('docs/幻灯片.PPTX', 32 * 1024 * 1024), t), '');
  assert.ok(batchIssue('bad/name', [item('a.txt')], '', t));
  assert.ok(batchIssue('set', [item('café.md'), item('cafe\u0301.MD')], '', t));
  for (const url of ['http://example.org/', 'https://user@example.org/', 'file:///bad', 'invalid'])
    assert.ok(batchIssue('set', [], url, t), url);
  assert.equal(batchIssue('set', [], 'https://www.example.org/path?x=1', t), '');
});

test('batch count and byte limits are independent and include an optional web page', () => {
  const batch = Array.from({length: 512}, (_, i) => item(i + '.png', 1024 * 1024));
  assert.equal(batchIssue('set', batch, '', t), '');
  assert.ok(batchIssue('set', batch, 'https://example.org/', t));
  batch[0] = item('0.png', 1024 * 1024 + 1);
  assert.ok(batchIssue('set', batch, '', t));
});

test('only application/octet-stream uploads use the binary body and keep the session protections', async t => {
  const file = new File(['原始文件内容'], 'doc.txt', {type: 'text/plain'});
  const path = knowledgeRoot + '/upload?' + new URLSearchParams({ id: 'batch', name: '测试/' + file.name });
  setCsrf('test-admin');
  const fetch = globalThis.fetch;
  t.after(() => { globalThis.fetch = fetch; setCsrf(); });
  globalThis.fetch = async (url, options) => {
    const upload = url === adminApiPrefix + path;
    const headers = new Headers(options?.headers);
    assert.equal(options?.method, 'POST');
    assert.equal(options.credentials, 'same-origin');
    assert.equal(options.cache, 'no-store');
    assert.equal(options.redirect, 'error');
    assert.equal(headers.get('X-CSRF-Token'), 'test-admin');
    assert.equal(headers.get('Content-Type'), upload ? 'application/octet-stream' : 'application/json');
    assert.equal(options.body, upload ? file : '{}');
    return Response.json({ ok: true });
  };
  await api(path, 'POST', file);
  await api(knowledgeRoot + '/commit', 'POST', file);
  await api('/materials-sync/update', 'POST', {});
});

test('only live or resumable jobs offer controls', () => {
  assert.deepEqual(jobControls('running'), ['pause', 'cancel']);
  assert.deepEqual(jobControls('paused'), ['resume', 'cancel']);
  assert.deepEqual(jobControls('failed'), ['retry', 'cancel']);
  assert.deepEqual(jobControls('completed'), []);
  assert.deepEqual(jobControls('cancelled'), []);
});

test('review outcomes distinguish approval methods and match only the exact candidate', () => {
  const deferred = { '256 GB': '单位不符', ['__proto__']: '归属不明' };
  assert.equal(deferredReason({ deferred }, '256 GB'), '单位不符');
  assert.equal(deferredReason({ deferred }, '256 Gb'), '');
  assert.equal(deferredReason({ deferred }, 'constructor'), '');
  assert.equal(deferredReason({ deferred }, '__proto__'), '归属不明');
  assert.equal(deferredReason({}, '256 GB'), '');
  assert.equal(approvalLabel(true, t), 'Automatically approved');
  assert.equal(approvalLabel(false, t), 'Manually approved');
});

test('archived website details distinguish missing originals from editions without analysis', () => {
  assert.equal(officialState(undefined, t), 'No analysis available');
  assert.equal(officialState('missing', t), 'Original missing');
  assert.equal(officialState('partial', t), 'Partial analysis');
  assert.equal(officialState('ready', t), 'Analysis complete');
});

test('website scope uses this edition’s source and omits uncertain identities', () => {
  const source = { seed: [{model: 'Seed'}] };
  const detail = { source, metadata: {}, identityReview: false };
  assert.equal(officialScope(detail, t), 'Seed');
  assert.equal(officialScope({...detail, identityReview: true}, t), '');
  assert.equal(officialScope({...detail, source: {...source, facts: {skus: ['A', 'B']}}}, t), 'A / B');
  assert.equal(officialScope({...detail, source: {...source, facts: {}}}, t), '');
  assert.equal(officialScope({...detail, source: {}, metadata: {applies_to: 'graphics_cards'}}, t), 'Graphics cards');
});

test('website fragments can offer only the matching archived attachment for this edition', () => {
  const image = {url: 'https://www.vastarmor.com.cn/images/test.png', sha256: 'a'.repeat(64)};
  assert.equal(matchingOriginal(image, [image]), true);
  assert.equal(matchingOriginal(image, []), false);
  assert.equal(matchingOriginal(image, [{...image, sha256: 'b'.repeat(64)}]), false);
  assert.equal(matchingOriginal(image, [{...image, url: image.url + '?other'}]), false);
  const missing = {...image, sha256: ''};
  assert.equal(matchingOriginal(missing, [missing]), false);
});

test('dataset names match Unicode normalization, path and code point rules', () => {
  const name = '测😀'.repeat(63) + '试e\u0301';
  assert.equal(batchIssue('  ' + name + '  ', [item('a.txt')], '', t), '');
  for (const invalid of [name + 'x', '\u009F', 'A\u0080B', '.', '..', '   ', 'X\\Y', '\uD800'])
    assert.ok(batchIssue(invalid, [item('a.txt')], '', t));
});

test('status deltas keep entries only for the same revision and refresh job data', () => {
  const old = { revision: 'r1', jobs: [], entries: [] };
  const partial = { revision: 'r1', jobs: [], batches: [] };
  const next = mergeStatus(old, partial);
  assert.equal(next.entries, old.entries);
  assert.equal(next.jobs, partial.jobs);
  assert.equal(next.batches, partial.batches);
  assert.throws(() => mergeStatus(undefined, partial));
  assert.throws(() => mergeStatus(next, {...partial, revision: 'r2'}));
  const replacement = { ...partial, entries: [], revision: 'r2' };
  assert.equal(mergeStatus(next, replacement).entries, replacement.entries);
});

test('collection selection stays exact across names, states and search filters', () => {
  const item: Entry = { id: 'a', name: '水冷-café.txt', dataset: '显卡', state: 'ready', model: '',
    fragments: 1, digest: '', restricted: false, pending: 1 };
  const other = {...item, id: 'b', dataset: '显卡B'};
  const hidden = {...item, id: 'c', restricted: true, pending: 0};
  const data = [item, other, hidden];
  assert.deepEqual([...collectionCounts(data)], [['显卡', 2], ['显卡B', 1]]);
  assert.deepEqual(filterEntries(data, '显卡', 'cafe\u0301', 'review'), [item]);
  assert.deepEqual(filterEntries(data, '显卡', 'TXT', 'restricted'), [hidden]);
  assert.deepEqual(filterEntries(data, '显卡', '', 'ready'), [item]);
  assert.deepEqual(filterEntries(data, '显卡B', '', ''), [other]);
  assert.equal(entryState({...item, state: undefined}), 'pending');
  assert.equal(entryState({...item, state: undefined, model: 'legacy'}), 'ready');
});

test('batch settlement counts distinguish partial, skipped, retained and unknown results', () => {
  const batch = { id: 'one', dataset: 'test', revision: 'r', status: 'completed', total: 5, done: 5, message: '' } as const;
  assert.equal(batchCounts(batch, t), 'Unknown outcome 5');
  assert.equal(batchCounts({...batch, understood: 1, partial: 1, skipped: 1, retained: 1}, t),
    'Published and analyzed 1 · Published with partial analysis 1 · Skipped 1 · Previous material kept 1 · Unknown outcome 1');
  assert.equal(batchOutcome('', t), 'Pending or not recorded');
  assert.equal(batchOutcome('retained', zh => zh), '保留原资料');
  assert.equal(batchCounts({...batch, status: 'cancelled', done: 1, understood: 0, partial: 0, retained: 0, skipped: 1}, t),
    'Published and analyzed 0 · Published with partial analysis 0 · Skipped 1 · Previous material kept 0');
});

test('skip reasons follow the location, without guesses from old entries or truncated error messages', () => {
  const skipped = Array.from({length: 65}, (_, i) => 'P' + i);
  const notes = skippedLocations({skipped, skipDetails: [
    {location: 'P64', reason: 'missing', attempts: 3},
    {location: 'P60', reason: 'empty', attempts: 1},
    {location: 'P61', reason: 'unsupported', attempts: 0},
    {location: 'P62', reason: 'detail'},
  ]});
  assert.deepEqual(notes.map(item => item.location), skipped);
  assert.equal(skipNote(notes[0], t), 'Reason unknown · Attempts unknown');
  assert.equal(skipNote(notes[60], t), 'Model found no information · Attempts 1');
  assert.equal(skipNote(notes[61], t), 'Incomplete. Required capability unavailable · Attempts 0');
  assert.equal(skipNote(notes[62], t), 'Optional detail omitted · Attempts unknown');
  assert.equal(skipNote(notes[64], zh => zh), '未获得有效摘要 · 尝试次数 3 · 自动重试已结束，待人工核查');
  assert.equal(skipNote({location: 'A', reason: 'missing', attempts: 2}, t), 'No usable summary · Attempts 2');
  assert.equal(skipNote({location: 'A', attempts: -1}, t), 'Reason unknown · Attempts unknown');
});

test('batch members never expose cancellation through legacy single-job controls', () => {
  assert.deepEqual(jobControls('paused', 'batch'), ['resume']);
  assert.deepEqual(jobControls('queued', 'batch'), ['pause']);
  assert.deepEqual(jobControls('running', 'batch'), ['pause']);
  assert.deepEqual(jobControls('failed', 'batch'), ['retry']);
});

test('a decision receipt needs the exact batch, prior revision and action even for terminal states', () => {
  const body = { batchId: 'one', revision: 'r1', action: 'cancel' } as const;
  const batch = { id: 'one', revision: 'r2', status: 'conflict', total: 2, done: 1, dataset: 'A',
    message: '', lastAction: 'cancel', lastRevision: 'r1' } as const;
  assert.equal(decisionAccepted(batch, body), true);
  assert.equal(decisionAccepted(undefined, body), false);
  assert.equal(decisionAccepted({...batch, id: 'two'}, body), false);
  assert.equal(decisionAccepted({...batch, status: 'cancelled', lastRevision: 'r0'}, body), false);
  assert.equal(decisionAccepted({...batch, status: 'kept', lastAction: 'keep'}, body), false);
  assert.equal(decisionAccepted({...batch, status: 'completed', lastRevision: undefined}, body), false);
  assert.equal(decisionAccepted({...batch, status: 'kept', lastAction: 'keep'}, {...body, action: 'keep'}), true);
});

test('uncovered text keeps Unicode positions separate from unverified candidates and pending decisions', () => {
  const part = { text: '甲🌀乙字', unreviewedText: [[1, 2], [2, 4]] as [number, number][], candidates: ['word'],
    records: [{type: 12}], proofs: [], actualByStage: {understand: 'low'} };
  assert.equal(gapCount([{}, part]), 2);
  assert.deepEqual(textGaps(part).map(row => row.text), ['🌀', '乙字']);
  assert.equal(rangeLabel(1, 2, t), 'Character 2');
  assert.equal(rangeLabel(2, 4, zh => zh), '第 3–4 个字符');
  assert.equal(unverifiedCount(part), 2);
  assert.deepEqual(unverifiedRows(part).map(row => row.ref.kind), ['fact', 'record']);
  assert.deepEqual(unverifiedRows({...part, proofs: undefined}), []);
  const entry = { pending: 2, unverifiedCount: 2, unreviewedTextCount: 2, dataset: 'Text', name: 'A' } as Entry;
  assert.equal(reviewable(entry), 0);
  assert.deepEqual(filterEntries([entry], 'Text', '', 'review'), []);
  assert.deepEqual(filterEntries([entry], 'Text', '', 'unreviewed'), [entry]);
  assert.deepEqual(filterEntries([entry], 'Text', '', 'unverified'), [entry]);
  assert.deepEqual(analysisLevels([{}, part, {actualByStage: {understand: 'low', confirm: 'high'}}]), ['low', 'high']);
  assert.deepEqual(analysisLevels([{actualByStage: {understand: '', confirm: 'webui-max'}}]), ['']);
});

test('repeated source rows and records keep their original positions and withheld support stays pending', () => {
  const base = {kind: 'fact', stage: 'verify', index: 0, evidence: 0, decision: 'supported', row: 3} as const;
  assert.equal(proofState({...base, evidence: -1}), 'pending');
  assert.equal(proofState({...base, withheld: true}), 'pending');
  assert.equal(proofState({...base, withheld: true, manual: 'approved'}), 'approved');
  const part = {
    rows: [3, 7, 8], candidates: ['same','same','same'], records: [{id: 1},{id: 2}],
    observationCandidates: ['red', 'blue'], witnesses: {fact: ['A','B']},
    proofs: [{...base, index: 1, row: 7, evidence: 1}, {...base, manual: 'rejected' as const},
      {...base, index: 2, row: 8, withheld: true}, {...base, kind: 'record' as const, index: 1, evidence: 1, row: 0},
      {...base, kind: 'observation' as const, index: 1, row: 0, decision: 'uncertain' as const}],
  };
  const rows = reviewRows(part);
  assert.deepEqual(rows.map(x => [x.key, x.state]), [['fact/1','approved'],['fact/0','rejected'],
    ['fact/2','pending'],['record/1','approved'],['observation/1','pending']]);
  assert.deepEqual(unverifiedRows(part).map(row => [row.ref.kind, row.ref.index]), [['record', 0], ['observation', 0]]);
  assert.deepEqual(unverifiedRows({...part, proofs: [base, base]}).slice(0, 2).map(row => row.ref.index), [1, 2]);
  assert.equal(rows[0].witness, 'B');
  assert.equal(rows[3].text, '{"id":2}');
  assert.equal(rows[3].witness, rows[3].text);
  assert.equal(rows[4].text, 'blue');
  assert.deepEqual(reviewRows({...part, location: 'A', proofs: [{...base, location: 'B'}]}), []);
  assert.deepEqual(reviewRows({...part, proofs: [base, base]}), []);
  assert.deepEqual(reviewRows({...part, proofs: [{...base, row: 4}]}), []);
});
