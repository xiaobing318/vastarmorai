import { existsSync } from 'node:fs';
import { createServer, type Server } from 'node:http';
import path from 'node:path';
import { build } from 'esbuild';
import { chromium, type Browser } from 'playwright';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type Dexie from 'dexie';
import type * as Archive from '$lib/services/session-archive-db';

declare global {
	interface Window {
		archiveTest: typeof Archive;
		testDexie: typeof Dexie;
		db: Dexie;
	}
}

const executable = [
	process.env.CHROME_BIN,
	chromium.executablePath(),
	path.join(process.env.ProgramFiles ?? '', 'Google/Chrome/Application/chrome.exe'),
	path.join(process.env['ProgramFiles(x86)'] ?? '', 'Microsoft/Edge/Application/msedge.exe'),
	'/usr/bin/chromium',
	'/usr/bin/google-chrome',
	'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
].find((candidate): candidate is string => !!candidate && existsSync(candidate));
if (!executable) throw new Error('Chromium is required. Set CHROME_BIN or use --SkipBrowser for local builds.');

describe('archive queue in real IndexedDB', () => {
	let server: Server;
	let browser: Browser;
	let base: string;
	beforeAll(async () => {
		const script = await build({
			stdin: {
				contents: `
				import Dexie from 'dexie';
				import * as archive from './session-archive-db';
				Object.assign(window, { testDexie: Dexie, archiveTest: archive });
			`,
				resolveDir: path.resolve('src/lib/services')
			},
			bundle: true,
			write: false,
			format: 'iife',
			platform: 'browser'
		});
		server = createServer((req, res) => {
			if (req.url === '/fixture.js') {
				res.writeHead(200, { 'Content-Type': 'application/javascript' });
				res.end(script.outputFiles[0].contents);
			} else {
				res.writeHead(200, { 'Content-Type': 'text/html' });
				res.end('<!doctype html><script src="/fixture.js"></script>');
			}
		});
		await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
		const address = server.address();
		if (!address || typeof address === 'string') throw new Error('Missing TCP listener');
		base = 'http://127.0.0.1:' + address.port;
		browser = await chromium.launch({ executablePath: executable, headless: true });
	}, 30000);
	afterAll(async () => {
		try {
			await browser?.close();
		} finally {
			if (server) await new Promise<void>((resolve) => server.close(() => resolve()));
		}
	});

	it('upgrades v1, captures concurrent tabs and retains the final copy of a deleted unsynced node', async () => {
		const context = await browser.newContext();
		try {
			const [a, b] = await Promise.all([context.newPage(), context.newPage()]);
			await Promise.all([a.goto(base), b.goto(base)]);
			await a.evaluate(async () => {
				const legacy = new window.testDexie('archive-test');
				legacy.version(1).stores({ conversations: 'id', messages: 'id,convId' });
				await legacy.table('conversations').put({ id: 'c', name: 'Existing' });
				await legacy
					.table('messages')
					.put({ id: 'old', convId: 'c', content: 'Original', role: 'user' });
				legacy.close();
			});
			for (const page of [a, b]) {
				await page.evaluate(async () => {
					const db = (window.db = new window.testDexie('archive-test'));
					db.version(1).stores({ conversations: 'id', messages: 'id,convId' });
					window.archiveTest.configureArchive(db);
					window.archiveTest.installArchiveCapture(
						db,
						() => {},
						() => {}
					);
					await window.archiveTest.initializeArchiveSessions(db);
				});
			}
			expect(await a.evaluate(() => window.db.table('archiveSessions').get('c'))).toMatchObject({
				revision: 1,
				acked: 0,
				dirty: 1
			});
			await Promise.all(
				[a, b].map((page, index) =>
					page.evaluate(async (n) => {
						await window.db
							.table('messages')
							.add({ id: 'm' + n, convId: 'c', content: 'answer' + n });
					}, index)
				)
			);
			const summary = await a.evaluate(async () => {
				await window.db.transaction('rw', window.db.table('messages'), async () => {
					await window.db.table('messages').update('m0', { content: 'final' });
					await window.db.table('messages').where('convId').equals('c').delete();
				});
				await window.db.table('conversations').delete('c');
				return {
					revision: (await window.db.table('archiveSessions').get('c')).revision,
					rows: await window.db.table('archiveDirty').toArray(),
					remaining: await window.db.table('messages').count()
				};
			});
			expect(summary.revision).toBeGreaterThanOrEqual(6);
			expect(summary.remaining).toBe(0);
			expect(summary.rows).toEqual(
				expect.arrayContaining([
					expect.objectContaining({
						key: 'header',
						saved: expect.objectContaining({ name: 'Existing' })
					}),
					expect.objectContaining({
						key: 'message:m0',
						saved: expect.objectContaining({ content: 'final' })
					}),
					expect.objectContaining({
						key: 'message:m1',
						saved: expect.objectContaining({ content: 'answer1' })
					}),
					expect.objectContaining({
						key: 'message:old',
						saved: expect.objectContaining({ content: 'Original' })
					})
				])
			);
		} finally {
			await context.close();
		}
	}, 20000);

	it('rolls back a failed sidecar transaction, commits the chat once, and propagates chat errors', async () => {
		const context = await browser.newContext();
		try {
			const page = await context.newPage();
			await page.goto(base);
			const result = await page.evaluate(async () => {
				const db = new window.testDexie('quota-test');
				db.version(1).stores({ conversations: 'id', messages: 'id,convId' });
				const archive = window.archiveTest;
				archive.configureArchive(db);
				let failures = 0;
				archive.installArchiveCapture(
					db,
					() => {},
					() => {
						++failures;
					}
				);
				let calls = 0;
				const message = { id: 'm', convId: 'c', content: 'keep' };
				await archive.retryArchiveWrite(() =>
					db.transaction('rw', db.tables, async () => {
						++calls;
						await db.table('messages').add(message);
						if (!archive.archiveWriteDisabled())
							archive.archiveWriteFailed(new Error('injected sidecar failure'));
					})
				);
				let duplicate = '';
				try {
					await archive.retryArchiveWrite(() => db.table('messages').add(message));
				} catch (error) {
					duplicate = (error as Error).name;
				}
				return { calls, failures, duplicate, saved: await db.table('messages').toArray() };
			});
			expect(result).toMatchObject({
				calls: 2,
				failures: 1,
				duplicate: 'ConstraintError',
				saved: [{ content: 'keep' }]
			});
		} finally {
			await context.close();
		}
	}, 20000);

	it('reclaims acknowledged originals on local deletion and pins outstanding originals with their node', async () => {
		const context = await browser.newContext();
		try {
			const page = await context.newPage();
			await page.goto(base);
			const observed = await page.evaluate(async () => {
				const db = new window.testDexie('attachment-test');
				db.version(1).stores({ conversations: 'id', messages: 'id,convId' });
				window.archiveTest.configureArchive(db);
				window.archiveTest.installArchiveCapture(
					db,
					() => {},
					() => {}
				);
				const result: Record<string, number[]> = {};
				for (const id of ['pending', 'confirmed']) {
					await db.table('conversations').add({ id });
					await db.table('messages').add({ convId: id, id, content: 'attached' });
					await db
						.table('archiveOriginals')
						.add({ convId: id, id: 'attachment', messageId: id, blob: new Blob(['body']) });
					if (id === 'confirmed') {
						const state = await db.table('archiveSessions').get(id);
						await db.table('archiveSessions').update(id, { acked: state.revision, dirty: 0 });
						await db.table('archiveDirty').where('convId').equals(id).delete();
					}
					await db.table('messages').delete(id);
					const change = await db.table('archiveDirty').get([id, 'message:' + id]);
					result[id] = [
						await db.table('archiveOriginals').where('convId').equals(id).count(),
						Number(!!change?.saved)
					];
				}
				return result;
			});
			expect(observed).toEqual({ pending: [1, 1], confirmed: [0, 0] });
		} finally {
			await context.close();
		}
	}, 20000);
});
