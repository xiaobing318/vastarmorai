import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import type { TestContext } from 'node:test';
import { createServer } from 'vite';

export async function adminServer(context: TestContext) {
  const cacheDir = await mkdtemp(join(tmpdir(), 'vai-admin-'));
  let vite: Awaited<ReturnType<typeof createServer>> | undefined;
  context.after(async () => {
    try { await vite?.close(); }
    finally { await rm(cacheDir, { recursive: true, force: true }); }
  });
  vite = await createServer({
    root: resolve(import.meta.dirname, '..'), configLoader: 'runner', cacheDir,
    optimizeDeps: { noDiscovery: true }, server: { middlewareMode: true, watch: null, hmr: false }
  });
  return vite;
}
