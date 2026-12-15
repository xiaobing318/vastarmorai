import { tick } from 'svelte';

const wait = ms => new Promise(resolve => setTimeout(resolve, ms));

async function until(check, message) {
  const end = performance.now() + 2500;
  while (!check()) {
    if (performance.now() >= end) throw Error(message);
    await wait(10);
  }
}

function glyphBounds(element) {
  const range = document.createRange();
  range.selectNodeContents(element);
  return range.getBoundingClientRect();
}

export async function checkNodeHover({ treeItem, shortItem, reduced, expect, labelRequests,
  releaseLabel, fullLabel, lastGlyph = '点' }) {
  const viewport = treeItem.querySelector('.node-label-viewport');
  const text = treeItem.querySelector('.node-label-text');
  const shortText = shortItem.querySelector('.node-label-text');
  const pointer = (element, type) => element.dispatchEvent(new PointerEvent(type, { pointerType: 'mouse', pointerId: 1 }));
  const width = parseFloat(getComputedStyle(document.documentElement).fontSize) * 14;
  const hasFixedWidth = item => Math.abs(item.getBoundingClientRect().width - width) <= 1;
  const ellipsis = () => [text, viewport].some(el => getComputedStyle(el).textOverflow === 'ellipsis');
  const animation = () => text.getAnimations()[0];
  const distance = () => viewport.getBoundingClientRect().left - glyphBounds(text).left;
  const initialOffset = distance();
  const preview = text.textContent;
  const baseline = labelRequests.length;
  expect(hasFixedWidth(treeItem) && hasFixedWidth(shortItem), 'Long and short nodes must both be 14rem wide');
  expect(ellipsis(), 'The idle node must ellipsize its label');

  pointer(shortItem, 'pointerenter');
  await wait(350);
  expect(!shortText.getAnimations().length && labelRequests.length === baseline, 'A short node scrolled or fetched its text');
  pointer(shortItem, 'pointerleave');
  pointer(treeItem, 'pointerenter');
  try {
    await wait(100);
    expect(!animation() && labelRequests.length === baseline, 'A node began scrolling or fetching before the hover delay');
    if (reduced) {
      await wait(250);
      expect(!animation() && labelRequests.length === baseline && Math.abs(distance() - initialOffset) <= 1,
        'Reduced motion should leave the node at its static preview');
      return;
    }
    await until(() => labelRequests.length > baseline && text.textContent.length > preview.length && animation(),
      'The first label segment did not start scrolling');
    const first = animation();
    first.pause();
    first.currentTime = 0;
    const start = distance();
    first.currentTime = 500;
    expect(Math.abs(distance() - start - 25) < 2, 'The node did not scroll at 50 CSS pixels per second');
    first.finish();
    await until(() => labelRequests.length >= baseline + 2, 'The next label segment was not requested');
    const beforeContinuation = distance();
    expect(beforeContinuation > 25 && hasFixedWidth(treeItem), 'Scrolling changed width or failed to reach the segment end');
    releaseLabel();
    await until(() => text.textContent === fullLabel || (animation() && animation() !== first),
      'The delayed label continuation never resumed scrolling');
    expect(distance() >= beforeContinuation - 2, 'The label jumped back to its start after a late segment');

    // An implementation may fetch the next segment in advance or on reaching the end.
    // Complete only a mounted segment animation so a pending HTTP response still wins its own race.
    await until(() => {
      if (text.textContent === fullLabel && animation()) return true;
      animation()?.finish();
      return false;
    }, 'Label text failed to reach the exact Unicode ending through the supplied cursors');
    expect(labelRequests.slice(baseline).join('|') === '|second-label|last-label', 'Unexpected node label cursors');
    animation().finish();
    const lastTextNode = text.lastChild;
    const suffix = document.createRange();
    suffix.setStart(lastTextNode, lastTextNode.length - lastGlyph.length);
    suffix.setEnd(lastTextNode, lastTextNode.length);
    expect(suffix.toString() === lastGlyph, 'The final grapheme was unavailable');
    const atEnd = () => {
      const glyph = suffix.getBoundingClientRect();
      const clip = viewport.getBoundingClientRect();
      return glyph.width > 0 && glyph.left >= clip.left - 1 && Math.abs(glyph.right - clip.right) <= 2;
    };
    expect(atEnd(), 'The final grapheme is clipped');
    await wait(120);
    expect(atEnd() && hasFixedWidth(treeItem), 'The node moved or restarted after reaching the final grapheme');
  } finally {
    releaseLabel();
    pointer(treeItem, 'pointerleave');
    await tick();
  }
  expect(!animation() && text.textContent === preview && Math.abs(distance() - initialOffset) <= 1 && ellipsis(),
    'Leaving a node must restore its idle preview');
}
