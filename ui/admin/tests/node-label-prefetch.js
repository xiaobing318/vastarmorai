import { mount, tick, unmount } from 'svelte';
import { fromStore, writable } from 'svelte/store';
import { ApiError } from '../src/api.ts';
import NodeLabel from '../src/NodeLabel.svelte';

const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
const expect = (condition, message) => { if (!condition) throw Error(message); };

async function until(condition, message) {
  const deadline = performance.now() + 4000;
  while (!condition()) {
    expect(performance.now() < deadline, message);
    await wait(15);
  }
}

export async function checkLongNodePrefetch(host) {
  const container = document.createElement('div');
  container.style.width = '160px';
  host.append(container);
  const nextPage = Promise.withResolvers();
  const requests = [];
  const base = 'Qa'.repeat(2047);
  const segments = [base + '01', base + '02', base + '03', base + '04', base + '05锚', '下一段🚀e\u0301终点'];
  const component = mount(NodeLabel, { target: container, props: {
    node: { id: 'long', role: 'user', parent: null, preview: base.slice(0, 120), labelTruncated: true },
    fallback: '', hovered: true,
    async readLabel(id, cursor) {
      const index = cursor === null ? 0 : Number(cursor);
      expect(id === 'long' && index === requests.length, 'Duplicate or out-of-order label request');
      requests.push(index);
      if (index === 5) await nextPage.promise;
      return { text: segments[index], nextCursor: index === 5 ? null : String(index + 1) };
    },
  } });

  try {
    const label = container.querySelector('.node-label-text');
    const viewport = container.querySelector('.node-label-viewport');
    const animation = () => label.getAnimations()[0];
    const markerRight = mark => {
      const index = label.textContent.lastIndexOf(mark);
      expect(index >= 0, 'Missing visible marker ' + mark);
      const range = document.createRange();
      range.setStart(label.firstChild, index);
      range.setEnd(label.firstChild, index + mark.length);
      return range.getBoundingClientRect().right;
    };
    await until(() => label.textContent.endsWith('05锚') && animation(), 'Long label did not reach its window limit');
    await wait(100);
    expect(requests.length === 5, 'The entire long label was fetched at the start');
    const fullWindow = label.textContent;

    // Advance along the window and trigger a normal ResizeObserver measurement.
    // This tests the timer with a real clock and avoids waiting several minutes for 20k glyphs.
    const previous = animation();
    previous.currentTime = previous.effect.getComputedTiming().duration - 2600;
    container.style.width = '159px';
    await until(() => animation() !== previous, 'Resizing did not remeasure the long label');
    expect(requests.length === 5, 'The distant continuation was fetched too early');
    await until(() => requests.length === 6, 'The sixth page was not prefetched');
    const running = animation();
    const remaining = running.effect.getComputedTiming().duration - Number(running.currentTime);
    expect(remaining > 300 && remaining <= 1800, 'The prefetch did not start before the end of the window');
    expect(label.textContent === fullWindow, 'The pending request trimmed unread text');
    await wait(60);
    nextPage.resolve();
    await wait(40);
    expect(label.textContent === fullWindow && requests.length === 6, 'A prefetched page replaced the moving window early');
    running.finish();
    const oldRight = markerRight('锚');
    await until(() => label.textContent.endsWith(segments[5]) && animation() !== running,
      'The prefetched sixth page did not resume at the end of the window');
    expect(label.textContent.length < fullWindow.length, 'Read text was retained after advancing the window');
    expect(Math.abs(markerRight('锚') - oldRight) < 5, 'The visible text jumped while crossing a prefetched boundary');
    animation().finish();
    await wait(60);
    expect(Math.abs(markerRight('点') - viewport.getBoundingClientRect().right) < 2, 'The final glyph is clipped');
    expect(requests.length === 6, 'Scrolling to the last glyph repeated a page request');
  } finally {
    nextPage.resolve();
    await unmount(component);
    container.remove();
  }
  await checkSegmentRetry(host);
}

async function checkSegmentRetry(host) {
  const container = document.createElement('div');
  container.style.width = '160px';
  host.append(container);
  const hover = writable(true), hovering = fromStore(hover);
  const first = '归档消息'.repeat(30), preview = first.slice(0, 12), suffix = '重新连接后到达🌙';
  const requests = [], failures = [];
  const component = mount(NodeLabel, {target: container, props: {
    node: {id: 'retry', role: 'user', parent: null, preview, labelTruncated: true},
    fallback: '', get hovered() { return hovering.current; },
    async readLabel(_id, cursor) {
      requests.push(cursor);
      if (cursor === null) return {text: first, nextCursor: 'more'};
      if (requests.length === 2) throw new ApiError(503, 'archive_unavailable', 'Temporarily unavailable');
      return {text: suffix, nextCursor: null};
    },
    onLabelError: error => failures.push(error.status),
  }});
  try {
    const label = container.querySelector('.node-label-text');
    await until(() => label.textContent === first + '…' && failures.length, 'Failed continuation lost its truncation marker');
    expect(failures.join() === '503' && label.getAnimations().length, 'Failed continuation lost the loaded scrollable text');
    hover.set(false);
    await tick();
    expect(label.textContent === preview + '…' && !label.getAnimations().length, 'Leaving a failed label did not restore its preview');
    hover.set(true);
    await until(() => label.textContent === first + suffix && label.getAnimations().length, 'Retry did not load the final Unicode segment');
    expect(requests.join('|') === '|more||more', 'Retry did not restart the cursor chain');
    label.getAnimations()[0].finish();
    const glyph = document.createRange();
    glyph.setStart(label.firstChild, label.textContent.length - '🌙'.length);
    glyph.setEnd(label.firstChild, label.textContent.length);
    const clip = label.parentElement.getBoundingClientRect(), end = glyph.getBoundingClientRect();
    expect(end.width > 0 && end.left >= clip.left - 1 && Math.abs(end.right - clip.right) < 2, 'Retried label ended before its true last glyph');
  } finally {
    await unmount(component);
    container.remove();
  }
}
