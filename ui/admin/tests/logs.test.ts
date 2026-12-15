import assert from 'node:assert/strict';
import test from 'node:test';
import { countLogBreaks, countLogLines, mergeWindow } from '../src/log-window.ts';
import type { LogPage } from '../src/log-window.ts';

function file(chunks: string[]): LogPage[] {
  let offset = 0;
  return chunks.map((text, i) => {
    const before = offset;
    offset += Buffer.byteLength(text);
    return {
      identity: 'file-A', text, before: String(before), after: String(offset),
      hasEarlier: i > 0, hasLater: i + 1 < chunks.length,
    };
  });
}

function verifyWindow(window: LogPage[], original: Buffer) {
  const first = window[0], last = window[window.length - 1];
  const text = window.map(page => page.text).join('');
  const start = Number(first.before), end = Number(last.after);
  assert.equal(text, original.subarray(start, end).toString('utf8'));
  assert.equal(first.hasEarlier, start > 0);
  assert.equal(last.hasLater, end < original.length);
  assert.ok(Buffer.byteLength(text) <= 1024 * 1024);
  const rows = text ? text.split(/\r\n|\r|\n/).length - Number(/[\r\n]$/.test(text)) : 0;
  assert.ok(rows <= 2000);
}

test('raw UTF-8 byte limit retains contiguous, retrievable ranges in both directions', () => {
  // A long unterminated line uses substantially more bytes than UTF-16 code units.
  const pages = file(Array.from({ length: 25 }, (_, i) => i + '中文🚀'.repeat(5000)));
  const all = Buffer.from(pages.map(p => p.text).join(''));
  let window: LogPage[] = [];
  for (const page of pages) {
    window = mergeWindow(window, page, 'after');
    verifyWindow(window, all);
  }
  assert.notEqual(window[0].before, '0');
  assert.equal(window.at(-1)?.after, String(all.length));
  const older = pages.slice(0, pages.findIndex(p => p.before === window[0].before));
  assert.ok(older.length);
  for (const page of older.reverse()) {
    window = mergeWindow(window, page, 'before');
    verifyWindow(window, all);
  }
  assert.equal(window[0].before, '0');
  assert.ok(window.at(-1)?.hasLater);
});

test('2,000 CRLF lines fit exactly and a new incomplete line triggers eviction', () => {
  const chunks = Array.from({ length: 10 }, (_, page) =>
    Array.from({ length: 200 }, (_, line) => `  ${page}:${line} 中文\r\n`).join(''));
  chunks.push('  an unfinished line');
  const pages = file(chunks);
  const all = Buffer.from(chunks.join(''));
  let window = pages.slice(0, 10).reduce<LogPage[]>((w, p) => mergeWindow(w, p, 'after'), []);
  assert.equal(window[0].before, '0');
  verifyWindow(window, all);
  window = mergeWindow(window, pages[10], 'after');
  assert.notEqual(window[0].before, '0');
  verifyWindow(window, all);
});

test('small live appends coalesce and keep split rows and CRLF intact', () => {
  const chunks = Array.from({ length: 750 }, (_, i) => (i % 3 === 0 ? '行' : i % 3 === 1 ? '\r' : '\n'));
  const pages = file(chunks);
  let window = pages.reduce<LogPage[]>((w, p) => mergeWindow(w, p, 'after'), []);
  verifyWindow(window, Buffer.from(chunks.join('')));
  assert.ok(window.length < 12, 'one page object retained per tiny live append');
  const last = window[window.length - 1];
  const idle = { ...last, before: last.after, text: '', hasEarlier: true };
  for (let i = 0; i < 100; i++) assert.strictEqual(mergeWindow(window, idle, 'after'), window);
  const fresh = { ...idle, identity: 'new-file', before: '0', after: '0', hasEarlier: false };
  window = mergeWindow(window, fresh, 'initial');
  assert.deepEqual(window, [fresh]);
  const [first] = file(['  first\n']);
  assert.equal(mergeWindow(window, { ...first, identity: fresh.identity }, 'after')[0].text, first.text);
});

test('gutter and buffer count CR, LF, and CRLF without a trailing phantom line', () => {
  for (const [text, breaks, lines] of [
    ['', 0, 0], ['\r', 1, 1], ['\n', 1, 1], ['\r\n', 1, 1],
    ['a\rb\r\nc\n尾', 3, 4], ['\r\r\n\n', 3, 3],
  ] as const) {
    assert.equal(countLogBreaks(text), breaks);
    assert.equal(countLogLines(text), lines);
  }
  const chunks = [...Array(10).fill('line\r'.repeat(200)), 'one more\r'];
  const pages = file(chunks);
  const window = pages.reduce<LogPage[]>((w, p) => mergeWindow(w, p, 'after'), []);
  verifyWindow(window, Buffer.from(chunks.join('')));
  assert.notEqual(window[0].before, '0');
});

test('a CRLF spanning adjacent responses counts once in both paging directions', () => {
  // The smallest pair coalesces. Padding forces the same split across retained blocks.
  for (const padding of ['', 'x'.repeat(360)]) {
    const chunks = [
      ...Array(9).fill('a\r'.repeat(200)), ('y'.repeat(165) + '\r').repeat(100),
      (padding + 'b\r').repeat(50), '\n' + (padding + 'c\n').repeat(50),
    ];
    const all = Buffer.from(chunks.join('')), pages = file(chunks);
    assert.equal(countLogLines(all.toString()), 2000);
    for (const direction of ['before', 'after'] as const) {
      const ordered = direction === 'after' ? pages : [...pages].reverse();
      const window = ordered.reduce<LogPage[]>((w, p) => mergeWindow(w, p, direction), []);
      verifyWindow(window, all);
      assert.equal(window[0].before, '0');
      assert.equal(window.at(-1)?.after, String(all.length));
    }
  }
});
