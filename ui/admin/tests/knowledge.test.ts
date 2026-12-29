import test from 'node:test';
import assert from 'node:assert/strict';
import { allowed, batchEligible, validCounts, reviewChunks, reviewPreview, validGuide, validReceipt, validStage, type SheetItem, type SheetPage } from '../src/review-sheets.ts';
import { adminApiPrefix, api, knowledgeRoot, readableError, setCsrf } from '../src/api.ts';
import { analysisLevels, gapCount, rangeLabel, reviewable, textGaps, unverifiedRows, unverifiedCount, proofState, reviewRows, approvalLabel, batchCounts, batchIssue, batchOutcome, decisionAccepted, skipNote, skippedLocations, deferredReason, fileIssue, jobControls, jobMessage, matchingOriginal, officialScope,
  collectionCounts, entryState, filterEntries, importNotice, mergeStatus, officialState, targetName, uploadOrder, type Entry, type Upload } from '../src/knowledge.ts';

const t = (_zh: string, en: string) => en;
const item = (name: string, size = 42): Upload => ({ name, file: { size } as File });

test('known job progress follows the UI language and diagnostics remain intact', () => {
  const status = '已有有效理解，等待合并核对';
  assert.equal(jobMessage(status, t), 'Current analysis is valid. Waiting for the final check.');
  assert.equal(jobMessage(status, zh => zh), status);
  assert.match(jobMessage('处理策略或资料已变化，重新核对', t), /Checking again/);
  assert.match(jobMessage('等待理解成功后替换原件', t), /replaced after successful analysis/);
  assert.equal(jobMessage('全部资料未变化', t), 'All materials are unchanged.');
  assert.match(jobMessage('三次未取得有效摘要，等待人工核查', t), /three attempts/);
  assert.match(jobMessage('撤销目标已变化', t), /undo have changed/);
  for (const text of ['原件已暂存 (part 2)', 'error 42', 'constructor', 'ready']) assert.equal(jobMessage(text, t), text);
});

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

test('web import failures and omitted decorations use the selected language without hiding diagnostics', () => {
  for (const [message, expected] of [
    ['文件含二进制内容或不支持的控制字符', /control characters/],
    ['网页正文大小超限或为空', /5 MiB/],
    ['静态网页无法读取', /static HTML/],
    ['网页无可见正文', /visible content/],
    ['无法在时限内从公开网络获取完整网页', /timed out/i],
    ['无法从公开网络获取网页，请检查网址和网络连接', /connection/i],
    ['正文配图下载失败，原资料未更改', /required image/i],
    ['网页正文配图超过 16 张或引用过长', /16/],
    ['有 1 张装饰性配图未保存', /^1 decorative image was not saved\.$/],
    ['有 23 张装饰性配图未保存', /^23 decorative images were not saved\.$/],
  ] as const) {
    assert.equal(importNotice(message, zh => zh), message);
    assert.match(importNotice(message, t), expected);
  }
  for (const raw of ['有 1 张装饰性配图未保存 (detail)', 'constructor', 'unknown error'])
    assert.equal(importNotice(raw, t), raw);
});

test('local web page image errors show the numbered cause in the selected language', async context => {
  const upload = knowledgeRoot + '/upload?id=batch&name=page.html';
  const file = new File(['<p>test</p>'], 'page.html');
  const original = globalThis.fetch;
  context.after(() => { globalThis.fetch = original; });
  const detail = '正文配图 #2 需要处理。';
  for (const [reason, hint] of [
    ['reference', /relative path.*Public web page/], ['missing', /same batch/],
    ['format', /PNG/], ['size', /32 MiB/], ['unknown', /正文配图/],
  ] as const) {
    const body = { error: 'invalid_fields', detail, imageIssue: { position: 2, reason } };
    globalThis.fetch = async () => Response.json(body, { status: 400 });
    await assert.rejects(api(upload, 'POST', file), err => {
      assert.equal(readableError(err, zh => zh), detail);
      const english = readableError(err, t);
      assert.match(english, hint);
      if (reason !== 'unknown') assert.match(english, /^Body image #2/);
      return true;
    });
    await assert.rejects(api(knowledgeRoot + '/commit', 'POST', {}), err => readableError(err, t) === detail);
  }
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

test('an exported edition keeps proof positions without counting private candidate slots', () => {
  const proof = {kind: 'fact', index: 2, stage: 'verify', decision: 'supported', evidence: 1} as const;
  const part = {
    candidates: [null, null, 'retained fact'], observationCandidates: [null, 'retained observation'],
    witnesses: {fact: [null, 'source'], observation: [null, null, 'image']},
    proofs: [proof, {...proof, kind: 'observation' as const, index: 1, evidence: 2}],
  };
  const rows = reviewRows(part);
  assert.deepEqual(rows.map(row => [row.key, row.witness]), [['fact/2', 'source'], ['observation/1', 'image']]);
  assert.equal(unverifiedCount(part), 0);
  assert.equal(unverifiedCount(part, rows.length), 0);
  assert.deepEqual(unverifiedRows(part), []);
  const partial = {...part, proofs: [proof]};
  assert.equal(unverifiedCount(partial), 1);
  assert.deepEqual(unverifiedRows(partial).map(row => row.ref.index), [1]);
  assert.equal(unverifiedCount({candidates: [null, 'legacy'], pending: ['legacy'], observations: ['visual']}), 1);
});

test('source cells retain their exact column after filtering and never bind a different row or text', () => {
  const base = {kind: 'fact', stage: 'verify', index: 0, evidence: 0, decision: 'supported', row: 17} as const;
  const source = {row: 17, text: '板卡乙 —', locator: '原件!B17', placeholder: true};
  const part = {proofs: [{...base, index: 1, withheld: true}, base], candidates: ['板卡甲 240 W', source.text],
    rows: [17, 17], worksheet: [{...source, row: 16}, source]};
  const [second, first] = reviewRows(part);
  assert.equal(second.source?.locator, '原件!B17');
  assert.ok(second.source?.placeholder);
  assert.equal(first.source, undefined);
  assert.equal(reviewRows({...part, candidates: ['板卡甲', '板卡甲']})[0].source, undefined);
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

test('short MP4 and WebM uploads share the 32 MiB file limit', () => {
  for (const name of ['clip.MP4', '示例.weBm']) {
    assert.equal(fileIssue(item(name, 32 * 1024 * 1024), t), '');
    assert.match(fileIssue(item(name, 32 * 1024 * 1024 + 1), t), /32 MiB/);
  }
  assert.match(fileIssue(item('clip.mov'), t), /Unsupported/);
  assert.match(importNotice('动态画面时长超过 5 分钟', t), /5 minutes/);
  assert.match(importNotice('仅支持 GIF、H.264 编码的 MP4 或 VP9 编码的 WebM', t), /H.264 MP4.*VP9 WebM/);
});

test('sheet choices require both document and occurrence permission', () => {
  const sheet = {sheetId: 'one', origin: 'official', title: 'Title', counts: {pending: 1, automatic: 0, restricted: 0, deferred: 0, conflict: 0}} as const;
  const candidate: SheetItem = {itemId: 'x', text: 'value', state: 'pending', queue: 'pending', location: 'P1', original: {},
    choices: ['accept', 'original', 'guide']};
  assert.ok(validCounts(sheet.counts));
  assert.ok(!validCounts({...sheet.counts, deferred: -1}));
  assert.ok(!validCounts(sheet.counts, {...sheet.counts, conflict: 1}));
  assert.ok(batchEligible('pending', sheet, candidate));
  for (const scope of ['deferred', 'restricted', 'conflict', 'all'] as const) {
    assert.equal(batchEligible(scope, sheet, candidate), false);
  }
  for (const queue of ['deferred', 'restricted', 'conflict', 'automatic', null] as const) {
    assert.equal(batchEligible('pending', sheet, {...candidate, queue}), false);
  }
  assert.ok(allowed(sheet, {...candidate, queue: 'deferred'}, 'accept'));
  assert.equal(allowed(sheet, {...candidate, queue: 'conflict'}, 'accept'), false);
  assert.equal(batchEligible('pending', sheet, {...candidate, choices: ['original']}), false);
  assert.ok(allowed(sheet, candidate, 'accept'));
  for (const disabled of [{restricted: true}, {conflict: true}]) {
    for (const choice of candidate.choices) assert.equal(allowed({...sheet, ...disabled}, candidate, choice), false);
  }
  assert.equal(allowed(sheet, {...candidate, choices: []}, 'accept'), false);
  assert.equal(allowed(sheet, {...candidate, state: 'approved'}, 'accept'), false);
  assert.ok(allowed(sheet, {...candidate, state: 'approved'}, 'original'));
  assert.ok(allowed(sheet, {...candidate, state: 'automatic'}, 'guide'));
  assert.equal(allowed(sheet, {...candidate, state: 'restricted'}, 'accept'), false);
  assert.ok(allowed(sheet, {...candidate, state: 'restricted', choices: ['guide']}, 'guide'));
  const conflict = {kind: 'fact', index: 1, evidence: -1, stage: 'verify', decision: 'conflict'} as const;
  assert.equal(allowed(sheet, {...candidate, proof: conflict}, 'accept'), false);
});

test('guide validation follows the ledger on Unicode categories, whitespace and code point length', () => {
  const page = {sheetId: 'sheet', version: 9, revision: 'r', epoch: 3, snapshot: 's'} as SheetPage;
  const chunk = (guide: string) => reviewChunks(page, 'id', [{itemId: 'one', choice: 'guide', guide}]);
  for (const guide of ['句\n子\t𠮷', '𠮷'.repeat(1000), '🌐'.repeat(999) + '\n']) {
    assert.ok(validGuide(guide));
    assert.equal(chunk(guide)[0].items[0].guide, guide.trim());
  }
  for (const guide of [' ', ' \t\n', '𠮷'.repeat(1001), ' ' + '𠮷'.repeat(1000), 'a\rb', '\u0000b',
    'a\u0085b', '\uFEFFb', 'a\u200Bb', 'a\u200Db', 'a\u202Eb', 'a\uD800', '\uDC00b']) {
    assert.equal(validGuide(guide), false, JSON.stringify(guide.slice(0, 10)));
    assert.throws(() => chunk(guide));
  }
});

test('mixed review chunks strip untrusted fields, omit exclusions and fit exact JSON byte and count limits', () => {
  const page = {sheetId: 'sheet', version: 9, revision: 'revision', epoch: 3, snapshot: 'snapshot', title: 'private'} as SheetPage;
  const ordinary = Array.from({length: 101}, (_, i) => ({itemId: 'id-' + i, choice: 'accept' as const, guide: 'unused'}));
  const full = reviewChunks(page, 'id', ordinary);
  assert.deepEqual(full.map(chunk => [chunk.seq, chunk.last, chunk.items.length]), [[0,false,50], [1,false,50], [2,true,1]]);
  const custom = '测🌀"\n'.repeat(250);
  assert.ok(validGuide(custom));
  assert.equal(validGuide(custom + '1'), false);
  assert.equal(validGuide(' \t\n'), false);
  const choices = Array.from({length: 190}, (_, i) => ({itemId: 'fact-' + i, choice: 'guide' as const, guide: custom}));
  const chunks = reviewChunks(page, 'id', [...choices, {itemId: 'skip', choice: 'exclude'}, {itemId: 'v', choice: 'original'}, ...ordinary]);
  assert.ok(chunks.length > 10);
  chunks.forEach((chunk, i) => {
    assert.ok(new TextEncoder().encode(JSON.stringify(chunk)).length <= 32768);
    assert.ok(chunk.items.length > 0 && chunk.items.length <= 50);
    assert.equal(chunk.seq, i);
    assert.equal(chunk.last, i === chunks.length - 1);
    assert.equal('title' in chunk, false);
  });
  const sent = chunks.flatMap(chunk => chunk.items);
  assert.ok(sent.slice(0, choices.length).every(d => d.choice === 'guide' && d.guide === custom.trim()));
  assert.deepEqual(sent.map(d => d.itemId), [...choices, {itemId: 'v'}, ...ordinary].map(d => d.itemId));
  assert.deepEqual(sent.slice(choices.length), [{itemId: 'v', choice: 'original'}, ...ordinary.map(({itemId, choice}) => ({itemId, choice}))]);
  assert.throws(() => reviewChunks(page, 'id', [ordinary[0], ordinary[0]]));
  assert.throws(() => reviewChunks(page, 'id', [{itemId: 'v', choice: 'exclude'}]));
  assert.throws(() => reviewChunks(page, 'id', [{itemId: 'v', choice: 'guide', guide: ' '}]));
  assert.throws(() => reviewChunks(page, 'id', [{itemId: 'x'.repeat(32768), choice: 'accept'}]));
});

test('an interrupted transfer can resume only from the matching stage, sheet and operation', () => {
  const page = {sheetId: 'sheet', version: 4, revision: 'r', epoch: 8, snapshot: 'v'} as SheetPage;
  const chunks = reviewChunks(page, 'id', Array.from({length: 52}, (_, i) => ({itemId: String(i), choice: 'accept'})));
  const first = {operationId: 'id', sheetId: 'sheet', state: 'staging', seq: 0} as const;
  const last = {...first, seq: 1, state: 'staged', digest: 'd'} as const;
  assert.ok(validStage(chunks[0], first));
  assert.ok(validStage(chunks[1], last));
  assert.equal(validStage(chunks[1], {...last, digest: ''}), false);
  assert.ok(validReceipt('id', first, chunks));
  assert.ok(validReceipt('id', last, chunks));
  for (const update of [{seq: -1}, {seq: 0}, {seq: 2}, {sheetId: 'two'}, {operationId: 'other'}]) {
    assert.equal(validReceipt('id', {...last, ...update}, chunks), false);
  }
  assert.ok(validReceipt('id', {...first, state: 'done'}, chunks));
  assert.equal(validReceipt('other', {...first, state: 'done'}, chunks), false);
});

test('sheet previews use the pinned local route only for a previewable occurrence', () => {
  const path = adminApiPrefix + '/materials-sync/review-sheets/local';
  const page = {version: 1, revision: 'r&2', epoch: 3, snapshot: 'a+b'} as SheetPage;
  const item = {itemId: 'one&two', original: {name: 'https://example.invalid/third-party.jpg', visual: true}} as SheetItem;
  assert.equal(reviewPreview(path, page, item), '');
  const preview = reviewPreview(path, page, {...item, original: {...item.original, preview: true}});
  assert.equal(preview, path + '/preview?version=1&revision=r%262&epoch=3&snapshot=a%2Bb&itemId=one%26two');
});
