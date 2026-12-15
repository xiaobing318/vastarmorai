import { existsSync } from 'node:fs';
import path from 'node:path';
import { build } from 'esbuild';
import { chromium, type Browser } from 'playwright';
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';
import type Dexie from 'dexie';
import type { DatabaseService } from '$lib/services/database.service';
import type { archiveStream } from '$lib/services/session-archive-stream';
import type { DatabaseMessage } from '$lib/types/database';

type Notice = { conv?: string; conversations?: string[]; ids?: string[]; inTransaction: boolean };
declare global {
	interface Window {
		nativeDelete: { db: Dexie; service: typeof DatabaseService; notices: Notice[] };
		waitingReply: { row: DatabaseMessage; stream: ReturnType<typeof archiveStream>; open: typeof archiveStream };
	}
}
const executable = [process.env.CHROME_BIN, chromium.executablePath(),
	path.join(process.env.ProgramFiles || '', 'Google/Chrome/Application/chrome.exe'),
	path.join(process.env['ProgramFiles(x86)'] || '', 'Microsoft/Edge/Application/msedge.exe'),
	'/usr/bin/chromium', '/usr/bin/google-chrome', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
].find((candidate): candidate is string => !!candidate && existsSync(candidate));
if (!executable) throw new Error('Chromium is required. Set CHROME_BIN or use --SkipBrowser for local builds.');

describe('native WebUI delete transactions', () => {
	let browser: Browser;
	let script: string;
	let streamScript: string;
	beforeAll(async () => {
		const dir = path.resolve('src/lib');
		// Exercise the pinned DatabaseService and Dexie with a real browser transaction.
		// Substitute only its imports unrelated to deletion and the outbound live notification.
		const modules: Record<string, string> = {
			'$lib/constants': "export * from './constants/database.constants'; export { STORAGE_APP_NAME } from './constants/storage.constants';",
			'$lib/enums': "export const MessageRole = { ASSISTANT: 'assistant' };",
			'$lib/utils': "export { filterByLeafNodeId, findDescendantMessages } from './utils/branching'; export const uuid = () => crypto.randomUUID();",
			'$lib/services/session-live-binding': `import Dexie from 'dexie';
				export const removeLiveConversations = conversations => window.nativeDelete.notices.push({
					conversations, inTransaction: !!Dexie.currentTransaction
				});
				export const removeLiveMessages = (conv, ids) => window.nativeDelete.notices.push({
					conv, ids, inTransaction: !!Dexie.currentTransaction
				});`,
			'$lib/services/archive-hooks': 'export const commitArchiveBinding = () => {}, hasArchiveBinding = () => false, waitForArchiveProbe = () => {};',
			'$lib/services/session-archive': 'export const configureArchive = () => {}, forkOriginals = () => {};',
			'$lib/services/session-archive-db': 'export const retryArchiveWrite = work => work(), archiveWriteDisabled = () => false;'
		};
		const bootstrap = "import { db, DatabaseService } from './services/database.service'; window.nativeDelete = { db, service: DatabaseService, notices: [] };";
		async function bundle(source: string, imports: Record<string, string>) {
			const built = await build({
				stdin: { contents: source, resolveDir: dir }, bundle: true, write: false, format: 'iife', platform: 'browser',
				plugins: [{ name: 'live-delete-fixture', setup(plugin) {
					plugin.onResolve({ filter: /^\$lib\// }, args => args.path in imports ? { path: args.path, namespace: 'fixture' } : undefined);
					plugin.onLoad({ filter: /.*/, namespace: 'fixture' }, args => ({ contents: imports[args.path], resolveDir: dir }));
				} }]
			});
			return built.outputFiles[0].text;
		}
		script = await bundle(bootstrap, modules);
		streamScript = await bundle(bootstrap + `
			import { archiveStream } from './services/session-archive-stream';
			import { installArchiveCapture } from './services/session-archive-db';
			installArchiveCapture(db, () => {}, () => {});
			window.waitingReply = { open: archiveStream };
		`, {
			...modules,
			'$lib/services/session-archive': "export { configureArchive } from './services/session-archive-db'; export const forkOriginals = () => {};",
			'$lib/services/session-archive-db': "export { archiveWriteDisabled, retryArchiveWrite } from './services/session-archive-db';",
			'$lib/services/session-live-binding': "export { removeLiveMessages, removeLiveConversations } from './services/session-live-binding';"
		});
		browser = await chromium.launch({ executablePath: executable, headless: true });
	}, 30_000);
	afterAll(async () => { await browser?.close(); });

	it('an idle writer delivers a deletion after the deleting tab closes offline', async () => {
		const context = await browser.newContext();
		try {
			const writer = await context.newPage();
			const deleting = await context.newPage();
			// Lose the advisory cross-tab notification too. The writer must discover the durable record itself.
			await deleting.addInitScript(() => Object.defineProperty(window, 'BroadcastChannel', { value: undefined }));
			const frames: { op: string; epoch: number; generation: number; messageId: string; content?: string }[] = [];
			let seq = 0, contentLength = 0;
			const endpoint = '**/vastarmorai/archive/live';
			await context.route('http://127.0.0.1/fixture', route => route.fulfill({ body: '<!doctype html>' }));
			await writer.route(endpoint, async route => {
				const packet = route.request().postDataJSON();
				frames.push(packet);
				if (packet.op === 'patch') contentLength += (packet.content || '').length;
				seq = Math.max(seq, packet.seq);
				await route.fulfill({ json: { archiveId: 'archive', run: 'run', seq, contentLength,
					reasoningLength: 0, toolLength: 0, resetRequired: false, superseded: false } });
			});
			await deleting.route(endpoint, route => route.abort('internetdisconnected'));
			await Promise.all([writer, deleting].map(async page => {
				await page.goto('http://127.0.0.1/fixture');
				await page.addScriptTag({ content: streamScript });
			}));
			await writer.evaluate(async () => {
				const { db } = window.nativeDelete;
				const row = { id: 'answer', convId: 'chat', role: 'assistant', content: '', type: 'text',
					timestamp: 1, parent: null, children: [] } as DatabaseMessage;
				await db.table('conversations').put({ id: row.convId, name: 'chat' });
				await db.table('messages').put(row);
				const live = window.waitingReply;
				live.row = row;
				live.stream = live.open(row);
				live.stream.identify('waiting');
				live.stream.update('awaiting tool', '');
			});
			await vi.waitFor(() => expect(frames.find(p => p.op === 'patch')?.content).toBe('awaiting tool'), { timeout: 5000 });
			const initial = frames.find(p => p.op === 'start')!;
			const failedDelivery = deleting.waitForRequest(request => request.url().endsWith('/archive/live') && request.postDataJSON().op === 'remove');
			await deleting.evaluate(() => window.nativeDelete.service.deleteMessageCascading('chat', 'answer'));
			const withdrawn = (await failedDelivery).postDataJSON();
			await deleting.close();
			expect(withdrawn.generation).toBeGreaterThan(initial.generation);
			await vi.waitFor(() => expect(frames.find(p => p.op === 'remove')).toMatchObject({
				messageId: 'answer', generation: withdrawn.generation, epoch: initial.epoch
			}), { timeout: 6000 });
			await writer.waitForFunction(async () => !await window.nativeDelete.db.table('archiveMeta')
				.get('live-owner:' + JSON.stringify(['chat', 'answer'])));
			const after = frames.length;
			await writer.evaluate(() => {
				const live = window.waitingReply;
				live.stream.update('delayed stale bytes', '');
				live.stream.finish();
				const replay = live.open(live.row, true);
				replay.identify('waiting');
				replay.update('delayed stale replay', '');
				replay.finish();
			});
			// Cross another idle heartbeat. A late renderer or reconnect cannot restore the node.
			await new Promise(resolve => setTimeout(resolve, 2750));
			expect(frames).toHaveLength(after);
			expect(await writer.evaluate(() => window.nativeDelete.db.table('messages').get('answer'))).toBeUndefined();
		} finally { await context.close(); }
	}, 18000);

	it.each(['forks', 'bulk', 'branch'] as const)('publishes %s deletions only after the native transaction commits', async kind => {
		const page = await browser.newPage();
		try {
			await page.route('http://127.0.0.1/fixture', route => route.fulfill({ contentType: 'text/html', body: '<!doctype html>' }));
			await page.goto('http://127.0.0.1/fixture');
			await page.addScriptTag({ content: script });
			const result = await page.evaluate(async operation => {
				const { db, service, notices } = window.nativeDelete;
				const conversations = db.table('conversations'), messages = db.table('messages');
				await conversations.bulkAdd([{ id: 'parent' }, { id: 'fork', forkedFromConversationId: 'parent' },
					{ id: 'nested', forkedFromConversationId: 'fork' }, { id: 'keep' }]);
				await messages.bulkAdd([
					{ id: 'a', convId: 'parent', parent: null, children: ['b'] },
					{ id: 'b', convId: 'parent', parent: 'a', children: ['c'] },
					{ id: 'c', convId: 'parent', parent: 'b', children: [] },
					{ id: 'f', convId: 'fork', parent: null, children: [] },
					{ id: 'n', convId: 'nested', parent: null, children: [] },
					{ id: 'k', convId: 'keep', parent: null, children: [] }
				]);
				const execute = () => {
					if (operation === 'forks') return service.deleteConversation('parent', { deleteWithForks: true });
					if (operation === 'bulk') return service.bulkDeleteConversations(['parent', 'fork']);
					return service.deleteMessageCascading('parent', 'b');
				};
				const failDelete = () => { throw new Error('injected native delete fault'); };
				messages.hook('deleting', failDelete);
				let failed = false;
				try { await execute(); } catch { failed = true; }
				messages.hook('deleting').unsubscribe(failDelete);
				const rolledBack = { failed, messages: await messages.count(), conversations: await conversations.count(), notifications: notices.length };
				await execute();
				return { rolledBack, notices, remainingMessages: await messages.toCollection().primaryKeys() };
			}, kind);
			expect(result.rolledBack).toEqual({ failed: true, messages: 6, conversations: 4, notifications: 0 });
			expect(result.notices.every(n => !n.inTransaction)).toBe(true);
			if (kind === 'branch') {
				expect(result.notices).toEqual([{ conv: 'parent', ids: ['b', 'c'], inTransaction: false }]);
				expect(result.remainingMessages).toEqual(['a', 'f', 'k', 'n']);
			} else {
				expect(result.notices).toHaveLength(1);
				expect(result.notices[0].conversations?.slice().sort()).toEqual(kind === 'forks' ? ['fork', 'nested', 'parent'] : ['fork', 'parent']);
				expect(result.remainingMessages).toEqual(kind === 'forks' ? ['k'] : ['k', 'n']);
			}
		} finally { await page.close(); }
	});
});
