import assert from 'node:assert/strict';
import test from 'node:test';
import { adminServer } from './vite-unit.ts';
import { showMore } from '../src/material-pages.ts';
import { localizeLocation, locationLabel } from '../src/knowledge.ts';

test('worksheet review labels keep both the retained positions and the original row', () => {
  const location = '工作表 试验 行 11–13 原始行 21';
  const english = (_: string, en: string) => en;
  assert.equal(locationLabel({ location }, zh => zh), location + '（分段范围按非空行序号）');
  assert.equal(locationLabel({ location }, english), location + ' (ranges for segments use non-empty row positions)');
  const title = '工作表 实验 行 7–8';
  assert.equal(locationLabel({ location: title, sourceLocation: title }, english), title);
  assert.equal(localizeLocation('工作表 试验 行 18–23', english), '工作表 试验 行 18–23');
  assert.equal(locationLabel({ location: 'CSV 行 11–13 原始行 12' }, english), 'CSV 行 11–13 原始行 12');
});

test('private comparison keeps native positions independent of proof order and renders one record', async context => {
  const vite = await adminServer(context);
  const { render } = await vite.ssrLoadModule('svelte/server');
  const { default: Comparison } = await vite.ssrLoadModule('/src/KnowledgeComparison.svelte');
  const records = Array.from({length: 16}, (_, i) => ({
    metric: 'throughput', median: i, model: 'private-model-' + (i + 1), split: '',
  }));
  records[3] = records[0];
  const fragment = { location: 'P1', visual: true, records, text: '<script>unsafe</script>',
    proofs: [{kind: 'record', index: 15, manual: 'approved'}, {kind: 'record', index: 0, manual: 'rejected'}] };
  const view = (src: string, english: boolean): string => render(Comparison, { props: {
    src, fragment, children: () => {}, t: (zh: string, en: string) => english ? en : zh,
  } }).body;

  const html = view('/private/original?id=file&revision=rev&inline=1', true);
  assert.equal(html.match(/<img /g)?.length, 1);
  assert.match(html, /src="\/private\/original\?id=file&amp;revision=rev&amp;inline=1"/);
  assert.match(html, /Zoom out.*Zoom in.*Actual size \(100%\).*Fit.*scroll with arrow keys/s);
  assert.match(html, /Source records.*16.*Native record 1 · throughput · 0.*Native record 4 · throughput · 0/s);
  assert.match(html, /Native record 16 · throughput · 15.*All records \(JSON\)/s);
  assert.match(html, /private-model-1</);
  assert.doesNotMatch(html, /private-model-2|<pre|<script>|<a /);
  const document = view('', false);
  assert.match(document, /请下载原件.*按原始编号查看记录.*原生记录 16.*完整原文（JSON）/s);
  assert.doesNotMatch(document, /<img |放大|原始像素/);
  fragment.location = '工作表 风扇 行 2–4';
  assert.match(view('', false), /工作表 风扇 行 2–4（分段范围按非空行序号）/);
  assert.match(view('', true), /工作表 风扇 行 2–4 .*non-empty row positions/);
  Object.assign(fragment, { sourceLocation: '工作表 风扇 行 8–14' });
  assert.match(view('', false), /工作表 风扇 行 8–14/);
  assert.equal(fragment.location, '工作表 风扇 行 2–4');
});

test('a dialog follows only its still-visible pagination anchor across a width change', async context => {
  let resize = () => {}, observing = false;
  class Observer {
    constructor(notify: () => void) { resize = notify; }
    observe() { observing = true; }
    disconnect() { observing = false; }
  }
  const doc = {activeElement: new EventTarget()};
  Object.assign(globalThis, {document: doc, ResizeObserver: Observer});
  context.after(() => {
    Reflect.deleteProperty(globalThis, 'document');
    Reflect.deleteProperty(globalThis, 'ResizeObserver');
  });

  for (const end of ['scroll', 'blur', 'hidden', 'close', 'other dialog']) {
    let position = 12_000, rendered = true, focused = 0, scrolled = 0;
    const dialog = Object.assign(new EventTarget(), {
      offsetWidth: 320, open: true, scrollTop: 0,
      getBoundingClientRect: () => ({top: 20, bottom: 380}),
      querySelector: () => ({getBoundingClientRect: () => ({bottom: 206})}),
    });
    const label = Object.assign(new EventTarget(), {
      isConnected: true, closest: () => dialog,
      focus() { focused++; doc.activeElement = this; },
      getClientRects: () => rendered ? [1] : [],
      getBoundingClientRect: () => ({top: position - dialog.scrollTop, bottom: position - dialog.scrollTop + 20}),
      scrollIntoView() { scrolled++; dialog.scrollTop = position - 190; },
    });
    const row = {parentElement: dialog, querySelector: () => label};
    const button = Object.assign(new EventTarget(), {previousElementSibling: {nextElementSibling: row}});
    doc.activeElement = button;
    await showMore(button as unknown as HTMLButtonElement, () => {});
    assert.equal(doc.activeElement, label);
    assert.ok(label.getBoundingClientRect().top >= 206, 'Sticky header covered the initial target');
    position = 2_000;
    resize();
    assert.equal(scrolled, 1, 'Same-width notifications recentered the reader');
    dialog.offsetWidth = 844;
    dialog.dispatchEvent(new Event('scroll'));
    resize();
    assert.equal(scrolled, 2, 'Reflow scroll was mistaken for manual scrolling');
    dialog.offsetWidth = 820;
    resize();
    assert.equal(scrolled, 2, 'Visible target was moved');
    position = 12_000;
    dialog.offsetWidth = 320;
    resize();
    assert.equal(scrolled, 3, 'Reverse rotation missed the label');
    if (end === 'scroll') {
      dialog.scrollTop = 0;
      dialog.dispatchEvent(new Event('scroll'));
    } else if (end === 'blur') label.dispatchEvent(new Event('blur'));
    else if (end === 'hidden') rendered = false;
    else if (end === 'close') dialog.dispatchEvent(new Event('close'));
    else doc.activeElement = new EventTarget();
    dialog.offsetWidth = 844;
    position = 2_000;
    resize();
    assert.equal(observing, false, end);
    assert.equal(scrolled, 3, end);
    assert.equal(focused, 1, end);
  }
});
