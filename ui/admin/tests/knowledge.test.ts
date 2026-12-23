import test from 'node:test';
import assert from 'node:assert/strict';
import { adminApiPrefix, api, knowledgeRoot, setCsrf } from '../src/api.ts';
import { approvalLabel, batchIssue, deferredReason, fileIssue, jobControls, matchingOriginal, officialScope,
  officialState, targetName, uploadOrder, type Upload } from '../src/knowledge.ts';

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
