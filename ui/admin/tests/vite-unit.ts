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
    finally { await rm(cacheDir, { recursive: true, force: true, maxRetries: 8, retryDelay: 200 }); }
  });
  vite = await createServer({
    root: resolve(import.meta.dirname, '..'), configLoader: 'runner', cacheDir,
    // Syntax checks and SSR need no client dependency bundles.
    optimizeDeps: { noDiscovery: true, exclude: ['svelte'] },
    // Middleware mode otherwise opens Vite's own WebSocket server on 24678,
    // even with HMR off. Parallel unit test files have no browser clients.
    server: { middlewareMode: true, watch: null, hmr: false, ws: false },
  });
  return vite;
}
