import { adminApiPrefix, ApiError, knowledgeRoot, whileActive, type api } from './api';
import { readMaterial, writeMaterial, root, type Edition } from './materials';

interface Ticket {
  status: 'pending' | 'failed' | 'ready';
  url?: string;
}

type Picker = (options: {
  suggestedName: string;
  types: { description: string; accept: Record<string, string[]> }[];
  excludeAcceptAllOption: boolean;
}) => Promise<FileSystemFileHandle>;

function picker() {
  return (window as Window & { showSaveFilePicker?: Picker }).showSaveFilePicker;
}

export function saveMode() {
  // The desktop profile delegates downloads to Qt, which can validate the absolute path.
  if (navigator.userAgent.includes('VastarmorAI-Desktop')) return 'desktop';
  return typeof picker() === 'function' ? 'picker' : 'browser';
}

export function exportName(item: Edition, all: boolean) {
  return 'materials-' + (all ? 'all-' : '') + item.versionName + '.sqlite3';
}

const reserved = /^\.?(?:materials(?:-vectors)?|sessions|analytics)(?:\.v[12]-.+|[.-]pre-migration(?:[.-].+)?)?\.sqlite3$/i;

interface Destination {
  handle: FileSystemFileHandle;
  lastModified: number;
}

async function ensureUnchanged({ handle, lastModified }: Destination) {
  const current = await handle.getFile();
  if (current.size !== 0 || current.lastModified !== lastModified) {
    throw new ApiError(409, 'materials_file_changed', '');
  }
}

// Ask during the originating click. Preparing a large database can outlive user activation.
export async function pickDatabase(name: string) {
  const choose = picker();
  if (!choose || saveMode() === 'desktop') return;
  const handle = await choose.call(window, {
    suggestedName: name,
    types: [{ description: 'SQLite', accept: { 'application/octet-stream': ['.sqlite3'] } }],
    excludeAcceptAllOption: true,
  });
  const { size, lastModified } = await handle.getFile();
  if (reserved.test(handle.name) || !/\.sqlite3$/i.test(handle.name)
      || size !== 0 || !Number.isSafeInteger(lastModified)) {
    throw new ApiError(409, 'materials_unsafe_file', '');
  }
  return { handle, lastModified };
}

async function writeDatabase(url: string, file: Destination, signal: AbortSignal) {
  // A file selected before preparing the export may have been written by another application.
  await whileActive(signal, () => ensureUnchanged(file));
  signal.throwIfAborted();
  const response = await whileActive(signal, () => fetch(url, {
    credentials: 'same-origin', cache: 'no-store', redirect: 'error', signal,
  }));
  const length = Number(response.headers.get('Content-Length'));
  if (response.status !== 200 || !response.body || !Number.isSafeInteger(length) || length < 1
      || response.headers.get('Content-Type') !== 'application/octet-stream') {
    await response.body?.cancel();
    throw new ApiError(response.status, response.status === 409 ? 'stale_revision' : 'materials_download_failed', '');
  }
  let output: FileSystemWritableFileStream | undefined;
  try {
    const options = { keepExistingData: false, mode: 'exclusive' } as const;
    output = await file.handle.createWritable(options);
    await ensureUnchanged(file);
    let received = 0;
    const counted = new TransformStream<Uint8Array, Uint8Array>({
      transform(chunk, controller) {
        received += chunk.byteLength;
        controller.enqueue(chunk);
      },
      flush() {
        if (received !== length) throw new ApiError(503, 'materials_download_failed', '');
      },
    });
    // File system writes are staged until close. Check the original again before committing.
    await response.body.pipeThrough(counted).pipeTo(output, { signal, preventClose: true });
    await ensureUnchanged(file);
    signal.throwIfAborted();
    await output.close();
  } catch (e) {
    await output?.abort().catch(() => {});
    await response.body.cancel().catch(() => {});
    throw e;
  }
}

export async function download(
  request: typeof api, signal: AbortSignal,
  selection: { revision: string; version?: number; sha256?: string } | { revision: string; id: string; waitId: string; attachment?: string },
  file?: Destination,
) {
  signal.throwIfAborted();
  // The server may already have started work when the view closes. Let the
  // bounded POST return its ticket so even a late reply can be cancelled.
  const action = 'waitId' in selection ? knowledgeRoot + '/waiting-original' : root + (selection.sha256 ? '/asset' : '/export');
  const issued = writeMaterial<{ taskId: string }>(request, action, selection, new AbortController().signal)
    .then(({ taskId }) => {
      if (typeof taskId !== 'string' || !/^[a-zA-Z0-9_-]+$/.test(taskId)) throw new ApiError(0, 'materials_write_unknown', '');
      return root + '/tickets/' + taskId;
    });
  try {
    const path = await whileActive(signal, () => issued);
    const url = await waitForTicket(request, path, signal);
    signal.throwIfAborted();
    if (file) return await writeDatabase(url, file, signal);
    const link = document.createElement('a');
    link.href = url;
    link.download = '';
    link.click();
  } catch (error) {
    // Do not reuse an aborted signal. A claimed ticket belongs to the stream,
    // and a lost cancellation is covered by the server's ticket expiry.
    void issued.then(path => writeMaterial(request, path, {}, new AbortController().signal, 'DELETE'))
      .catch(() => {});
    throw error;
  }
}

async function waitForTicket(request: typeof api, path: string, signal: AbortSignal) {
  const prefix = adminApiPrefix + root + '/download/';
  const deadline = new AbortController();
  const preparing = AbortSignal.any([signal, deadline.signal]);
  const timer = setTimeout(() => deadline.abort(new ApiError(503, 'materials_download_failed', '')), 300_000);
  try {
    for (;;) {
      const ticket = await readMaterial<Ticket>(request, path, preparing);
      preparing.throwIfAborted();
      if (ticket.status === 'ready' && ticket.url?.startsWith(prefix)
          && /^[0-9a-f]{64}$/.test(ticket.url.slice(prefix.length))) return ticket.url;
      if (ticket.status !== 'pending') throw new ApiError(503, 'materials_download_failed', '');
      let pause: ReturnType<typeof setTimeout>;
      try {
        await whileActive(preparing, () => new Promise<void>(resolve => { pause = setTimeout(resolve, 750); }));
      } finally {
        clearTimeout(pause!);
      }
    }
  } finally {
    clearTimeout(timer);
  }
}
