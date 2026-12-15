export interface LogPage {
  identity: string;
  text: string;
  before: string;
  after: string;
  hasEarlier: boolean;
  hasLater: boolean;
}

const maxBytes = 1024 * 1024;
const maxLines = 2000;
const encoder = new TextEncoder();
const sizes = new WeakMap<LogPage, { bytes: number; breaks: number }>();

export function countLogBreaks(text: string): number {
  return text.match(/\r\n|[\r\n]/g)?.length ?? 0;
}

function unterminatedLine(text: string): number {
  return Number(text.length > 0 && !text.endsWith('\n') && !text.endsWith('\r'));
}

export function countLogLines(text: string): number {
  return countLogBreaks(text) + unterminatedLine(text);
}

function splitCRLF(earlier: LogPage, later: LogPage): number {
  return Number(earlier.text.endsWith('\r') && later.text.startsWith('\n'));
}

function measure(page: LogPage) {
  let size = sizes.get(page);
  if (!size) {
    size = { bytes: encoder.encode(page.text).byteLength, breaks: countLogBreaks(page.text) };
    sizes.set(page, size);
  }
  return size;
}

function join(earlier: LogPage, later: LogPage): LogPage {
  const left = measure(earlier), right = measure(later);
  const page = {
    ...earlier, text: earlier.text + later.text, after: later.after, hasLater: later.hasLater,
  };
  sizes.set(page, { bytes: left.bytes + right.bytes, breaks: left.breaks + right.breaks - splitCRLF(earlier, later) });
  return page;
}

// Keep complete cursor-delimited blocks so the other end can always be fetched again.
// The API bounds every individual response to 200 lines and 64 KiB.
export function mergeWindow(
  pages: LogPage[], incoming: LogPage, direction: 'initial' | 'before' | 'after',
): LogPage[] {
  if (direction === 'initial' || !pages.length) return [incoming];
  const prepend = direction === 'before';
  const edgeIndex = prepend ? 0 : pages.length - 1;
  const edge = pages[edgeIndex];
  if (!incoming.text && (prepend
    ? edge.before === incoming.before && edge.hasEarlier === incoming.hasEarlier
    : edge.after === incoming.after && edge.hasLater === incoming.hasLater)) return pages;

  const next = pages.slice();
  // Batch short live appends, including partial lines, without growing one object per poll.
  const left = measure(edge), right = measure(incoming);
  if (!edge.text || !incoming.text || (left.bytes + right.bytes <= 16 * 1024 && left.breaks + right.breaks <= 200)) {
    next[edgeIndex] = prepend ? join(incoming, edge) : join(edge, incoming);
  } else if (prepend) {
    next.unshift(incoming);
  } else {
    next.push(incoming);
  }

  const tail = next.length - 1;
  let bytes = 0, breaks = 0;
  // Retain the longest contiguous set of whole blocks, starting at the requested edge.
  for (let step = 0; step < next.length; step++) {
    const index = prepend ? step : tail - step;
    const page = next[index], size = measure(page);
    bytes += size.bytes;
    breaks += size.breaks;
    if (step) breaks -= prepend ? splitCRLF(next[index - 1], page) : splitCRLF(page, next[index + 1]);
    const lines = breaks + unterminatedLine(prepend ? page.text : next[tail].text);
    if (bytes > maxBytes || lines > maxLines) {
      const kept = prepend ? next.slice(0, index) : next.slice(index + 1);
      const boundary = prepend ? kept.length - 1 : 0;
      kept[boundary] = { ...kept[boundary], ...(prepend ? { hasLater: true } : { hasEarlier: true }) };
      return kept;
    }
  }
  return next;
}
