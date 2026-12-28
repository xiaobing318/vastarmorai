import { tick } from 'svelte';

function reveal(start: HTMLElement, row: Element) {
  const dialog = start.closest('dialog');
  const header = dialog?.querySelector(':scope > header');
  function center() {
    start.scrollIntoView({ block: 'center', inline: 'nearest' });
    if (dialog && header) {
      const gap = start.getBoundingClientRect().top - header.getBoundingClientRect().bottom;
      if (gap < 4) dialog.scrollTop += gap - 4;
    }
  }
  center();
  const list = row.parentElement;
  if (!dialog?.open || !list) return;

  let width = dialog.offsetWidth;
  const controller = new AbortController();
  const { signal } = controller;
  const visible = () => {
    const label = start.getBoundingClientRect();
    const box = dialog.getBoundingClientRect();
    const bounds = list.getBoundingClientRect();
    return label.top >= Math.max(box.top, header?.getBoundingClientRect().bottom ?? box.top, bounds.top)
      && label.bottom <= Math.min(box.bottom, bounds.bottom);
  };
  const observer = new ResizeObserver(() => {
    if (signal.aborted || !dialog.open || document.activeElement !== start || !start.getClientRects().length) return stop();
    if (width === dialog.offsetWidth) return;
    width = dialog.offsetWidth;
    if (!visible()) center();
  });
  function stop() {
    observer.disconnect();
    controller.abort();
  }
  observer.observe(dialog, { box: 'border-box' });
  observer.observe(row);
  start.addEventListener('blur', stop, { signal });
  dialog.addEventListener('close', stop, { signal });
  // A width change can clamp scrollTop before the observer runs. Only a
  // scroll at the old width means the reader has moved away from the label.
  dialog.addEventListener('scroll', () => {
    if (width === dialog.offsetWidth && (!start.isConnected || !visible())) stop();
  }, { signal, capture: true });
}

// The button follows the last visible row and disappears on the final page.
export async function showMore(button: HTMLButtonElement, append: () => void) {
  const previous = button.previousElementSibling;
  const focused = document.activeElement === button;
  append();
  if (!focused || !previous) return;
  await tick();
  if (document.activeElement !== button && (button.isConnected || document.activeElement !== document.body)) return;
  // Start at the label so the next Tab reaches this row, even for a long record.
  const row = previous.nextElementSibling;
  const start = row?.querySelector<HTMLElement>('[data-page-start]');
  if (!start?.isConnected) return;
  start.focus({ preventScroll: true });
  if (document.activeElement === start && row) reveal(start, row);
}
