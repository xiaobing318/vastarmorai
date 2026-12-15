import { tick } from 'svelte';

const wait = ms => new Promise(resolve => setTimeout(resolve, ms));

export async function untilTitle(check, message) {
  const deadline = performance.now() + 2500;
  while (!check()) {
    if (performance.now() >= deadline) throw Error(message);
    await wait(10);
  }
}

// Drive the mounted page's pointer handlers and check its rendered glyph positions.
export async function checkSessionTitle(row, value, { long, reduced, full = value, longPreview = long, expect }) {
  const viewport = row.querySelector('.session-title-viewport');
  const text = viewport?.querySelector('.session-title-text');
  expect(text?.textContent === value, 'The idle title must retain the provided summary');
  const bounds = () => viewport.getBoundingClientRect();
  const textBounds = () => {
    const range = document.createRange();
    range.selectNodeContents(text);
    const rect = range.getBoundingClientRect();
    expect(rect.height <= parseFloat(getComputedStyle(text).fontSize) * 1.65, 'The title must occupy one line');
    return rect;
  };
  const pointer = type => viewport.dispatchEvent(new PointerEvent(type, { pointerType: 'mouse' }));
  const ellipsis = () => [text, viewport].some(element => getComputedStyle(element).textOverflow === 'ellipsis');
  const start = textBounds().left;
  const previewOverflow = textBounds().width - bounds().width;
  expect(bounds().width > 0 && bounds().width <= parseFloat(getComputedStyle(document.documentElement).fontSize) * 24 + 1,
    'The visible title exceeds its 24rem limit');
  expect(longPreview ? previewOverflow > 1 : previewOverflow <= 1, 'The fixture summary does not have the expected overflow');
  if (!longPreview && value.endsWith('…')) {
    const suffix = document.createRange();
    suffix.setStart(text.firstChild, text.firstChild.length - 1);
    suffix.setEnd(text.firstChild, text.firstChild.length);
    const mark = suffix.getBoundingClientRect();
    expect(mark.width > 0 && mark.left >= bounds().left - 1 && mark.right <= bounds().right + 1,
      'The known-truncated summary must visibly indicate its missing suffix');
  }
  expect(ellipsis(), 'The resting title is missing CSS ellipsis');
  const atStart = () => Math.abs(textBounds().left - start) <= 1;

  pointer('pointerenter');
  await wait(100);
  expect(atStart() && ellipsis(), 'The title moved or lost its ellipsis before the hover delay');
  pointer('pointerleave');
  await wait(350);
  expect(atStart() && !text.getAnimations().length, 'Leaving before the delay should cancel the pending hover');

  pointer('pointerenter');
  if (long && !reduced) {
    await untilTitle(() => text.textContent === full && text.getAnimations().length,
      'The unabridged title did not start scrolling');
    const overflow = textBounds().width - bounds().width;
    const animation = text.getAnimations()[0];
    const { duration } = animation.effect.getComputedTiming();
    expect(Math.abs(duration / 1000 * 50 - overflow) <= 2, 'Animation does not move at 50 CSS pixels per second');
    animation.pause();
    animation.currentTime = duration / 2;
    expect(Math.abs(start - textBounds().left - overflow / 2) <= 2, 'The title is not scrolling its full overflow');
    animation.finish();
    await wait(20);
    expect(Math.abs(textBounds().right - bounds().right) <= 2, 'The final title glyph is outside the viewport');
    await wait(100);
    expect(Math.abs(textBounds().right - bounds().right) <= 2, 'The title did not remain at its end');
  } else {
    await wait(350);
    expect(atStart() && !text.getAnimations().length, 'A short title or reduced-motion title should remain still');
  }
  pointer('pointerleave');
  await tick();
  expect(atStart() && ellipsis() && !text.getAnimations().length, 'Leaving should immediately restore the title');
}
