/** The actual browser replica and IndexedDB run against an in-memory archive peer. */
import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import path from 'node:path';
import { build } from 'esbuild';
import { chromium, type Browser, type BrowserContext, type Page, type Route } from 'playwright';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type Dexie from 'dexie';
import type * as Archive from '$lib/services/session-archive';
import type { DatabaseMessage } from '$lib/types/database';

declare global {
	interface Window {
		sessionTestApi: typeof Archive;
		sessionTestDexie: typeof Dexie;
		sessionTestDb: Dexie;
		sessionTestActivate: () => Promise<void>;
		sessionTestSeedArchive: (db: Dexie) => Promise<void>;
		sessionTestMessages: string[];
	}
}

const executable = [
	process.env.CHROME_BIN,
	chromium.executablePath(),
	path.join(process.env.ProgramFiles ?? '', 'Google/Chrome/Application/chrome.exe'),
	path.join(process.env['ProgramFiles(x86)'] ?? '', 'Microsoft/Edge/Application/msedge.exe'),
	'/usr/bin/google-chrome',
	'/usr/bin/chromium',
	'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
].find((p): p is string => !!p && existsSync(p));
if (!executable) throw new Error('Chromium is required. Set CHROME_BIN or use --SkipBrowser for local builds.');
const origin = 'http://archive-fixture.test';
const conv = 'session-from-v1';
const digest = (data: Buffer) => createHash('sha256').update(data).digest('hex');

type Item = { key: string; sha256: string; size: number };
type Original = { key: string; messageId: string; index: number; name: string; mime: string };
type Payload = {
	convId: string;
	epoch: number;
	revision: number;
	key: string;
	index: number;
	total: number;
	data: string;
	sha256: string;
	items: Item[];
	originals: Original[];
	baseRevision: number;
	baseline: boolean;
	challenge?: string;
	actionId?: string;
	intentId?: string;
	recoverIntentId?: string;
	observation?: string;
};

class Peer {
	epoch = 1;
	revision = 0;
	deleted = false;
	failChunks = false;
	onChunk?: (p: Payload) => Promise<void>;
	beforeOpenReply?: (p: Payload) => Promise<void>;
	beforeRegister?: (p: Payload) => Promise<void>;
	afterPublish?: () => Promise<void>;
	loseCommitReply = false;
	commits: number[] = [];
	rows = new Map<string, Buffer>();
	originals = new Map<string, Original>();
	chunks = new Map<string, Map<number, Buffer>>();
	activations = 0;
	source?: string;
	readonly tickets = new Map<string, { epoch: number; challenge: string; created: number }>();
	readonly openRequests: Payload[] = [];
	readonly publications: { revision: number; baseline: boolean; keys: string[] }[] = [];
	loseRegistrationReply = false;
	rejectBeforeRegister = false;
	pauseRecovery = false;
	failRedemption = false;
	loseRedemptionReply = false;
	clock = Date.now();
	lastActivated?: string;
	sessionId: string;

	constructor(sessionId = conv) {
		this.sessionId = sessionId;
	}

	remove() {
		this.epoch++;
		this.revision = 0;
		this.deleted = true;
		this.rows.clear();
		this.originals.clear();
		this.chunks.clear();
		this.lastActivated = undefined;
	}

	message(id: string) {
		const row = this.rows.get('message:' + id);
		return row && JSON.parse(row.toString('utf8'));
	}

	async handle(route: Route) {
		const request = route.request();
		const source = request.headers()['x-archive-source'];
		const p = request.postDataJSON() as Payload;
		const reply = (status: number, json: unknown) => route.fulfill({ status, json });
		if (
			!/^[0-9a-f]{64}$/.test(source) ||
			(this.source && source !== this.source) ||
			p.convId !== this.sessionId
		)
			return reply(403, { error: 'invalid_source' });
		this.source = source;
		const operation = new URL(request.url()).pathname.split('/').at(-1);
		if (operation === 'open') {
			this.openRequests.push(p);
			let challenge: string | undefined;
			if (p.intentId) await this.beforeRegister?.(p);
			const observation = 'observed-' + this.epoch;
			if (p.intentId && this.rejectBeforeRegister) return reply(429, { error: 'admission_limit' });
			if (p.intentId && this.deleted && p.observation && p.observation !== observation)
				return reply(200, { epoch: this.epoch, revision: this.revision, deleted: true });
			if (p.recoverIntentId && this.pauseRecovery) return reply(503, { error: 'storage_busy' });
			const issuance = p.intentId || (p.observation === observation ? p.recoverIntentId : undefined);
			if (issuance && this.deleted && !this.tickets.has(issuance)) {
				this.tickets.set(issuance, {
					epoch: this.epoch,
					challenge: `ticket-${this.epoch}-${issuance}`,
					created: this.clock
				});
			}
			if (this.deleted && (p.intentId || p.recoverIntentId)) {
				const ticket = this.tickets.get((p.intentId || p.recoverIntentId)!);
				if (ticket?.epoch === this.epoch) challenge = ticket.challenge;
			}
			if (p.intentId && this.loseRegistrationReply) return route.abort('connectionreset');
			if (p.actionId) {
				if (this.failRedemption) return reply(503, { error: 'storage_busy' });
				if (this.lastActivated !== p.actionId || this.deleted) {
					const issued = this.tickets.get(p.actionId);
					if (!this.deleted || !issued || issued.epoch !== this.epoch || issued.challenge !== p.challenge)
						return reply(410, { error: 'old_challenge' });
					this.deleted = false;
					this.activations++;
					this.lastActivated = p.actionId;
				}
				if (this.loseRedemptionReply) return route.abort('connectionreset');
			}
			const observed = {
				epoch: this.epoch,
				revision: this.revision,
				deleted: this.deleted,
				observation: this.deleted ? observation : undefined,
				challenge
			};
			await this.beforeOpenReply?.(p);
			return reply(200, observed);
		}
		if (p.epoch !== this.epoch || this.deleted) return reply(410, { error: 'deleted_session' });
		if (operation === 'chunk') {
			if (this.failChunks) return reply(503, { error: 'storage_busy' });
			await this.onChunk?.(p);
			const key = `${p.epoch}:${p.revision}:${p.key}:${p.sha256}`;
			const chunks = this.chunks.get(key) ?? new Map<number, Buffer>();
			chunks.set(p.index, Buffer.from(p.data, 'base64'));
			this.chunks.set(key, chunks);
			return reply(200, { ok: true });
		}
		if (
			operation !== 'commit' ||
			p.revision < this.revision ||
			(p.baseRevision !== this.revision && p.revision !== this.revision)
		)
			return reply(409, { error: 'stale_revision' });
		const records = new Map<string, Buffer>();
		for (const item of p.items) {
			const parts = this.chunks.get(`${p.epoch}:${p.revision}:${item.key}:${item.sha256}`);
			if (!parts) return reply(409, { error: 'missing_archive_item' });
			const bytes = Buffer.concat(
				Array.from(parts.entries())
					.sort(([a], [b]) => a - b)
					.map(([, piece]) => piece)
			);
			if (bytes.length !== item.size || digest(bytes) !== item.sha256)
				return reply(400, { error: 'invalid_digest' });
			records.set(item.key, bytes);
		}
		for (const [key, bytes] of records) this.rows.set(key, bytes);
		for (const original of p.originals) this.originals.set(original.key, original);
		this.revision = p.revision;
		this.commits.push(p.revision);
		this.publications.push({ revision: p.revision, baseline: p.baseline, keys: [...records.keys()] });
		await this.afterPublish?.();
		if (this.loseCommitReply) return route.abort('connectionreset');
		return reply(200, { ok: true, revision: p.revision });
	}
}

const tree = [
	['root', 'system', ''],
	['u', 'user', 'root'],
	['a1', 'assistant', 'u'],
	['t1', 'tool', 'a1'],
	['t2', 'tool', 'a1'],
	['a2', 'assistant', 't1'],
	['t3', 'tool', 'a2'],
	['t4', 'tool', 'a2'],
	['a3', 'assistant', 't3'],
	['t5', 'tool', 'a3'],
	['a4', 'assistant', 't5'],
	['t6', 'tool', 'a4'],
	['a5', 'assistant', 't6']
];

async function seed(page: Page) {
	await page.evaluate(
		async ({ tree, conv }) => {
			const db = new window.sessionTestDexie('fixture');
			db.version(1).stores({ conversations: 'id,lastModified', messages: 'id,convId,parent,timestamp' });
			await db.table('conversations').add({ id: conv, name: 'legacy', lastModified: 1, currNode: 'a5' });
			await db.table('messages').bulkAdd(
				tree.map(([id, role, parent], i) => {
					const children = tree.filter((row) => row[2] === id).map((row) => row[0]);
					return {
						id,
						convId: conv,
						role,
						type: id === 'root' ? 'root' : 'text',
						parent: parent || null,
						timestamp: i + 2,
						children,
						content: id === 't4' ? '大工具结果'.repeat(16000) : id,
						...(role === 'assistant'
							? {
									reasoningContent: 'reason-' + id,
									toolCalls: JSON.stringify(
										children
											.filter((child) => child[0] === 't')
											.map((call) => ({ id: call, type: 'function' }))
									)
								}
							: {}),
						...(role === 'tool' ? { toolCallId: id } : {}),
						...(id === 'u' ? { extra: [{ type: 'text', name: 'note.txt', content: 'legacy text' }] } : {})
					};
				})
			);
			db.close();
		},
		{ tree, conv }
	);
}

async function start(page: Page, withScheduler = true) {
	await page.evaluate(async (withScheduler) => {
		const db = new window.sessionTestDexie('fixture');
		db.version(1).stores({ conversations: 'id,lastModified', messages: 'id,convId,parent,timestamp' });
		window.sessionTestApi.configureArchive(db);
		window.sessionTestDb = db;
		if (withScheduler) window.sessionTestApi.startArchive(db);
		await db.open();
	}, withScheduler);
}

describe('WebUI archive replication', () => {
	let browser: Browser;
	let script: string;
	beforeAll(async () => {
		const bundle = await build({
			stdin: {
				contents: `import Dexie from 'dexie'; import * as api from './session-archive';
			import {initializeArchiveSessions} from './session-archive-db';
			Object.assign(window,{sessionTestDexie:Dexie,sessionTestApi:api,sessionTestSeedArchive:initializeArchiveSessions})`,
				resolveDir: path.resolve('src/lib/services')
			},
			bundle: true,
			write: false,
			format: 'iife',
			platform: 'browser'
		});
		script = bundle.outputFiles[0].text;
		browser = await chromium.launch({ executablePath: executable, headless: true });
	}, 30000);
	afterAll(async () => {
		await browser?.close();
	});

	async function fixture(peer: Peer, others: Peer[] = []): Promise<[BrowserContext, Page]> {
		const context = await browser.newContext();
		const byId = new Map([peer, ...others].map((p) => [p.sessionId, p]));
		await context.route(origin + '/**', async (route) => {
			const p = new URL(route.request().url()).pathname;
			if (p.startsWith('/vastarmorai/archive/')) {
				const service = byId.get(route.request().postDataJSON().convId);
				if (!service) return route.fulfill({ status: 404, json: { error: 'unknown_session' } });
				return service.handle(route);
			}
			if (p === '/test.js') return route.fulfill({ contentType: 'text/javascript', body: script });
			return route.fulfill({
				contentType: 'text/html',
				body: '<!doctype html><script src="/test.js"></script>'
			});
		});
		const page = await context.newPage();
		await page.goto(origin);
		return [context, page];
	}

	it('publishes one complete baseline after another tab edits a message during the first upload', async () => {
		const peer = new Peer();
		const [context, page] = await fixture(peer);
		try {
			await seed(page);
			await start(page, false);
			await page.evaluate(() => window.sessionTestSeedArchive(window.sessionTestDb));
			const other = await context.newPage();
			await other.goto(origin);
			await start(other, false);
			const source = '52'.repeat(32);
			const synchronize = () =>
				page.evaluate(
					async ({ conv, source }) =>
						window.sessionTestApi.syncArchiveSession(window.sessionTestDb, source, conv),
					{ conv, source }
				);
			peer.onChunk = async () => {
				peer.onChunk = undefined;
				await other.evaluate(() =>
					window.sessionTestDb.table('messages').update('u', { content: 'edited during baseline' })
				);
			};
			await synchronize();
			expect(peer.commits).toHaveLength(0);
			expect(peer.rows.size).toBe(0);
			await synchronize();
			await synchronize();
			expect(peer.commits).toHaveLength(1);
			expect(peer.rows.size).toBe(14);
			expect(peer.message('u').content).toBe('edited during baseline');
		} finally {
			await context.close();
		}
	}, 30000);

	it('backfills the whole branched tree, recovers from storage failure, preserves original bytes and ignores passive replays after deletion', async () => {
		const peer = new Peer();
		const [context, page] = await fixture(peer);
		try {
			await seed(page);
			peer.failChunks = true;
			await start(page);
			await expect.poll(() => peer.source).toMatch(/^[a-f0-9]{64}$/);
			expect(peer.rows.size).toBe(0);
			const source = peer.source!;
			const synchronize = () =>
				page.evaluate(
					async ({ conv, source }) =>
						window.sessionTestApi.syncArchiveSession(window.sessionTestDb, source, conv),
					{ conv, source }
				);
			await expect(synchronize()).rejects.toThrow();
			peer.failChunks = false;
			await synchronize();
			expect(peer.rows.size).toBe(14);
			expect(peer.message('t4').content.length).toBe(80000);
			expect(peer.message('a1').toolCalls.map((call: { id: string }) => call.id)).toEqual(['t1', 't2']);
			expect(peer.message('t2').toolCallId).toBe('t2');
			expect(peer.message('a5').reasoningContent).toBe('reason-a5');
			expect(peer.message('u').extra[0].content).toBe('legacy text');
			const sourceSize = 262144 + 51;
			await page.evaluate(
				async ({ conv, sourceSize }) => {
					const data = Uint8Array.from({ length: sourceSize }, (_, i) => i & 255);
					data.set([0xef, 0xbb, 0xbf]);
					const file = new File([data], 'note.txt', { type: 'text/plain' });
					await window.sessionTestApi.retainOriginals(conv, 'u', [{ index: 0, file }]);
				},
				{ conv, sourceSize }
			);
			await synchronize();
			const original = Array.from(peer.originals.values())[0];
			expect(original).toMatchObject({ messageId: 'u', index: 0, name: 'note.txt', mime: 'text/plain' });
			const raw = Buffer.from(Uint8Array.from({ length: sourceSize }, (_, i) => i & 255));
			raw.set([0xef, 0xbb, 0xbf]);
			expect(peer.rows.get(original.key)?.equals(raw)).toBe(true);
			// A second tab changes an already-staged baseline/iteration: the first pass must not publish stale bytes.
			const writer = await context.newPage();
			await writer.goto(origin);
			await start(writer, false);
			await writer.evaluate(() => window.sessionTestDb.table('messages').update('a5', { content: 'draft' }));
			peer.onChunk = async (p) => {
				if (p.key !== 'message:a5') return;
				peer.onChunk = undefined;
				await writer.evaluate(() =>
					window.sessionTestDb.table('messages').update('a5', { content: 'final' })
				);
			};
			await synchronize();
			await synchronize();
			expect(peer.message('a5').content).toBe('final');
			await writer.evaluate(() => window.sessionTestDb.table('messages').delete('t2'));
			await synchronize();
			expect(peer.message('t2').content).toBe('t2');
			peer.remove();
			await synchronize();
			expect(peer.rows.size).toBe(0);
			await page.reload();
			await start(page);
			await synchronize();
			expect(peer.activations).toBe(0);
			await page.evaluate(async (conv) => {
				window.sessionTestActivate = await window.sessionTestApi.prepareArchiveIntent(conv, 'old-action');
			}, conv);
			peer.remove(); // An earlier challenge cannot authorize a new epoch.
			await page.evaluate(() => window.sessionTestActivate());
			expect(peer.deleted).toBe(true);
			await synchronize(); // Let the browser observe this latest deletion before the new foreground action.
			await page.evaluate(async (conv) => {
				const activate = await window.sessionTestApi.prepareArchiveIntent(conv, 'real-user-action');
				await window.sessionTestDb.table('messages').add({
					id: 'u2',
					convId: conv,
					role: 'user',
					content: 'more',
					parent: 'a5',
					children: [],
					type: 'text',
					timestamp: 90
				});
				await activate();
			}, conv);
			await synchronize();
			expect(peer.activations).toBe(1);
			expect(peer.message('u2').content).toBe('more');
			expect(peer.message('t2')).toBeUndefined(); // Rebuild consists of the current browser tree.
			expect(peer.message('a5').content).toBe('final');
			expect([...peer.originals.values()].some((ref) => peer.rows.get(ref.key)?.equals(raw))).toBe(true);
		} finally {
			await context.close();
		}
	}, 30000);

	it('recovers the submitted intent after losing registration and redemption responses, closing the tab and coming back later', async () => {
		const peer = new Peer();
		const [context, page] = await fixture(peer);
		try {
			await seed(page);
			await start(page);
			await expect.poll(() => peer.rows.size).toBe(14);
			peer.remove();
			peer.loseRegistrationReply = true;
			peer.failRedemption = true;
			await page.evaluate(async (conv) => {
				const db = window.sessionTestDb;
				await window.sessionTestApi.prepareArchiveIntent(conv, 'submitted');
				await db.transaction('rw', db.tables, async () => {
					await db.table('messages').add({
						id: 'u2',
						convId: conv,
						role: 'user',
						type: 'text',
						content: 'sent while offline',
						parent: 'a5',
						children: [],
						timestamp: 90
					});
					await window.sessionTestApi.markArchiveSubmission(conv, 'submitted');
				});
			}, conv);
			expect(
				await page.evaluate(() => window.sessionTestDb.table('archiveMeta').get('intent:submitted'))
			).toMatchObject({ actionId: 'submitted' });
			await page.close(); // No post-commit callback, only the message transaction and its receipt survived.
			peer.clock += 120000;
			peer.loseRegistrationReply = false;
			peer.failRedemption = false;
			peer.loseRedemptionReply = true;
			const next = await context.newPage();
			await next.goto(origin);
			await next.clock.install({ time: new Date(peer.clock) });
			await start(next);
			await expect.poll(() => peer.activations).toBe(1);
			expect(peer.tickets.get('submitted')!.created).toBeLessThan(peer.clock - 60000);
			expect(peer.openRequests.some((p) => p.recoverIntentId === 'submitted')).toBe(true);
			peer.loseRedemptionReply = false;
			await next.clock.setSystemTime(new Date(peer.clock + 5000));
			await next.reload();
			await start(next);
			await expect.poll(() => peer.message('u2')?.content).toBe('sent while offline');
			await expect
				.poll(() => next.evaluate(() => window.sessionTestDb.table('archiveMeta').get('intent:submitted')))
				.toBeUndefined();
			expect(peer.openRequests.filter((p) => p.intentId === 'submitted')).toHaveLength(1);
			expect(peer.activations).toBe(1);
			expect(peer.message('a5').content).toBe('a5');
		} finally {
			await context.close();
		}
	}, 30000);

	it('rebuilds the whole local tree when the server rolls back below the acknowledged revision', async () => {
		const peer = new Peer();
		const [context, page] = await fixture(peer);
		try {
			await seed(page);
			await start(page, false);
			await page.evaluate(() => window.sessionTestSeedArchive(window.sessionTestDb));
			const source = '36'.repeat(32);
			const sync = () =>
				page.evaluate(
					({ conv, source }) => window.sessionTestApi.syncArchiveSession(window.sessionTestDb, source, conv),
					{ conv, source }
				);
			await sync();
			const first = peer.revision;
			await page.evaluate(() => window.sessionTestDb.table('messages').update('a5', { content: 'edited' }));
			await sync();
			expect(peer.publications.at(-1)).toMatchObject({ baseline: false, keys: ['message:a5'] });
			peer.rows.clear();
			peer.revision = first; // Restore an older positive server waterline; the local outbox is clean.
			await sync();
			expect(peer.publications.at(-1)?.baseline).toBe(true);
			expect(peer.rows.size).toBe(14);
			expect(peer.message('a5').content).toBe('edited');
		} finally {
			await context.close();
		}
	});

	it('acknowledges a restored lower server epoch once and ignores an older ACK arriving after another tab observes deletion', async () => {
		const peer = new Peer();
		const [context, page] = await fixture(peer);
		try {
			await seed(page);
			await start(page, false);
			await page.evaluate(async (conv) => {
				await window.sessionTestSeedArchive(window.sessionTestDb);
				await window.sessionTestDb
					.table('archiveSessions')
					.update(conv, { epoch: 2, revision: 12, acked: 11, dirty: 1 });
			}, conv);
			peer.epoch = 1;
			peer.revision = 4;
			const source = '76'.repeat(32);
			const sync = (tab: Page) =>
				tab.evaluate(
					({ conv, source }) => window.sessionTestApi.syncArchiveSession(window.sessionTestDb, source, conv),
					{ conv, source }
				);
			const state = () =>
				page.evaluate((conv) => window.sessionTestDb.table('archiveSessions').get(conv), conv);
			await sync(page);
			expect(peer.publications.at(-1)).toMatchObject({ revision: 12, baseline: true });
			expect(peer.rows.size).toBe(14);
			expect(await state()).toMatchObject({ epoch: 1, revision: 12, acked: 12, dirty: 0 });
			await sync(page);
			await sync(page);
			expect(peer.commits).toEqual([12]);

			const observer = await context.newPage();
			await observer.goto(origin);
			await start(observer, false);
			await page.evaluate(() =>
				window.sessionTestDb.table('messages').update('a5', { content: 'response delivered late' })
			);
			peer.afterPublish = async () => {
				peer.afterPublish = undefined;
				peer.remove();
				await sync(observer);
				expect(await state()).toMatchObject({ epoch: 2, deleted: true, acked: 0 });
			};
			await sync(page);
			expect(await state()).toMatchObject({ epoch: 2, deleted: true, acked: 0, dirty: 0 });
			expect(peer.rows.size).toBe(0);
		} finally {
			await context.close();
		}
	}, 30000);

	async function restoreSameEpoch(page: Page, peer: Peer) {
		await seed(page);
		await start(page, false);
		const source = '21'.repeat(32);
		await page.evaluate(
			async ({ conv, source }) => {
				const db = window.sessionTestDb;
				await window.sessionTestSeedArchive(db);
				await db.table('archiveMeta').put({ key: 'source', value: source });
				await db
					.table('archiveSessions')
					.update(conv, { epoch: 2, reactivatedEpoch: 2, deleted: false, acked: 11, revision: 12, dirty: 1 });
			},
			{ conv, source }
		);
		peer.remove(); // Restored backup was taken after deletion E2 and before the E2 reactivation.
		return source;
	}

	it('accepts two authoritative same-epoch tombstone reads after backup restore and drains the dirty row', async () => {
		const peer = new Peer();
		const [context, page] = await fixture(peer);
		try {
			await restoreSameEpoch(page, peer);
			await page.clock.install();
			await page.evaluate(() => window.sessionTestApi.startArchive(window.sessionTestDb));
			const state = () =>
				page.evaluate((conv) => window.sessionTestDb.table('archiveSessions').get(conv), conv);
			await expect
				.poll(state, { timeout: 4000 })
				.toMatchObject({ epoch: 2, deleted: true, acked: 0, dirty: 0 });
			expect(peer.openRequests).toHaveLength(2);
			await page.clock.fastForward(2500);
			expect(await state()).toMatchObject({ deleted: true, dirty: 0 });
			expect(peer.openRequests).toHaveLength(2);
			expect(peer.activations).toBe(0);
		} finally {
			await context.close();
		}
	}, 12000);

	it('discards a same-epoch tombstone confirmation delivered after the other tab has reactivated and synchronized', async () => {
		const peer = new Peer();
		const [context, page] = await fixture(peer);
		let release = () => {};
		try {
			const source = await restoreSameEpoch(page, peer);
			const delayed = new Promise<void>((resolve) => {
				release = resolve;
			});
			let paused = false;
			peer.beforeOpenReply = async () => {
				if (peer.openRequests.length !== 2) return;
				peer.beforeOpenReply = undefined;
				paused = true;
				await delayed;
			};
			const sync = (tab: Page) =>
				tab.evaluate(
					({ conv, source }) => window.sessionTestApi.syncArchiveSession(window.sessionTestDb, source, conv),
					{ conv, source }
				);
			const old = sync(page);
			await expect.poll(() => paused, { timeout: 4000 }).toBe(true);
			const writer = await context.newPage();
			await writer.goto(origin);
			await start(writer);
			const state = () =>
				writer.evaluate((conv) => window.sessionTestDb.table('archiveSessions').get(conv), conv);
			await expect.poll(state).toMatchObject({ epoch: 2, deleted: true, dirty: 0 });
			await writer.evaluate(async (conv) => {
				const api = window.sessionTestApi;
				const db = window.sessionTestDb;
				const send = await api.prepareArchiveIntent(conv, 'click-during-confirmation');
				await db.transaction('rw', db.tables, async () => {
					await db.table('messages').add({
						id: 'u2',
						convId: conv,
						role: 'user',
						type: 'text',
						content: 'really active now',
						parent: 'a5',
						children: [],
						timestamp: 99
					});
					await api.markArchiveSubmission(conv, 'click-during-confirmation');
				});
				await send();
			}, conv);
			await sync(writer);
			expect(peer.message('u2').content).toBe('really active now');
			const confirmed = await state();
			expect(confirmed).toMatchObject({
				epoch: 2,
				reactivatedEpoch: 2,
				deleted: false,
				acked: peer.revision,
				dirty: 0
			});
			release();
			await old;
			expect(await state()).toEqual(confirmed);
			expect(peer.activations).toBe(1);
		} finally {
			release();
			await context.close();
		}
	}, 15000);

	it('preserves the observed tombstone on the original foreground request delayed across a second deletion', async () => {
		const peer = new Peer();
		const [context, page] = await fixture(peer);
		try {
			await seed(page);
			await start(page);
			await expect
				.poll(() => page.evaluate((conv) => window.sessionTestDb.table('archiveSessions').get(conv), conv))
				.toMatchObject({ dirty: 0 });
			const source = peer.source!;
			peer.remove();
			await page.evaluate(
				({ conv, source }) => window.sessionTestApi.syncArchiveSession(window.sessionTestDb, source, conv),
				{ conv, source }
			);
			const prior = 'observed-' + peer.epoch;
			peer.beforeRegister = async () => {
				peer.beforeRegister = undefined;
				peer.remove();
			};
			await page.evaluate(async (conv) => {
				const api = window.sessionTestApi,
					db = window.sessionTestDb;
				const complete = await api.prepareArchiveIntent(conv, 'late-click');
				await db.transaction('rw', db.tables, async () => {
					await db.table('messages').add({
						id: 'late',
						convId: conv,
						role: 'user',
						type: 'text',
						content: 'sent after transport stall',
						parent: 'a5',
						children: [],
						timestamp: 99
					});
					await api.markArchiveSubmission(conv, 'late-click');
				});
				await complete();
			}, conv);
			expect(peer.openRequests.find((p) => p.intentId === 'late-click')?.observation).toBe(prior);
			expect(peer.tickets.has('late-click')).toBe(false);
			await page.reload();
			await start(page);
			await page.evaluate(
				({ conv, source }) => window.sessionTestApi.syncArchiveSession(window.sessionTestDb, source, conv),
				{ conv, source }
			);
			expect(peer.deleted).toBe(true);
			expect(peer.activations).toBe(0);
			expect(peer.rows.size).toBe(0);
		} finally {
			await context.close();
		}
	}, 15000);

	it('uploads the very next edit after discovering an active server revision ahead of the local counter', async () => {
		const peer = new Peer();
		const [context, page] = await fixture(peer);
		try {
			await seed(page);
			await start(page, false);
			await page.evaluate(() => window.sessionTestSeedArchive(window.sessionTestDb));
			const source = '42'.repeat(32);
			const sync = () =>
				page.evaluate(
					({ conv, source }) => window.sessionTestApi.syncArchiveSession(window.sessionTestDb, source, conv),
					{ conv, source }
				);
			await sync();
			peer.revision += 30;
			const ahead = peer.revision;
			await sync();
			await page.evaluate(() =>
				window.sessionTestDb.table('messages').update('a5', { content: 'first edit after reconnect' })
			);
			await sync();
			expect(peer.message('a5').content).toBe('first edit after reconnect');
			expect(peer.revision).toBeGreaterThan(ahead);
		} finally {
			await context.close();
		}
	});

	it.each(['current', 'superseded', 'unseen'] as const)(
		'binds recovery after pre-registration rejection to the deletion seen at click time (%s)',
		async (scenario) => {
			const peer = new Peer();
			const [context, page] = await fixture(peer);
			try {
				await seed(page);
				await start(page);
				await expect
					.poll(() => page.evaluate((conv) => window.sessionTestDb.table('archiveSessions').get(conv), conv))
					.toMatchObject({ dirty: 0 });
				const source = peer.source!;
				peer.remove();
				if (scenario !== 'unseen') {
					await page.evaluate(
						({ conv, source }) =>
							window.sessionTestApi.syncArchiveSession(window.sessionTestDb, source, conv),
						{ conv, source }
					);
				}
				const originalEpoch = peer.epoch;
				peer.rejectBeforeRegister = true;
				peer.pauseRecovery = true;
				await page.evaluate(async (conv) => {
					const db = window.sessionTestDb;
					await window.sessionTestApi.prepareArchiveIntent(conv, 'rejected-at-ingress');
					await db.transaction('rw', db.tables, async () => {
						await db.table('messages').add({
							id: 'fresh',
							convId: conv,
							role: 'user',
							type: 'text',
							content: 'a real submission',
							parent: 'a5',
							children: [],
							timestamp: 99
						});
						await window.sessionTestApi.markArchiveSubmission(conv, 'rejected-at-ingress');
					});
				}, conv);
				expect(peer.tickets.has('rejected-at-ingress')).toBe(false);
				await page.close(); // Only the receipt from the committed message and any prior observation survive.
				if (scenario === 'superseded') peer.remove();
				peer.pauseRecovery = false;
				const next = await context.newPage();
				const notices: string[] = [];
				await next.exposeFunction('reportArchiveFixtureMessage', (message: string) => {
					notices.push(message);
				});
				await next.goto(origin);
				await next.evaluate(() => {
					window.addEventListener('vastarmor-archive-status', (event) => {
						const detail = (event as CustomEvent<{ message?: string }>).detail;
						if (detail.message)
							void (
								window as unknown as { reportArchiveFixtureMessage: (s: string) => Promise<void> }
							).reportArchiveFixtureMessage(detail.message);
					});
				});
				await start(next);
				await expect
					.poll(() => peer.openRequests.some((p) => p.recoverIntentId === 'rejected-at-ingress'))
					.toBe(true);
				const recover = peer.openRequests.filter((p) => p.recoverIntentId === 'rejected-at-ingress').at(-1)!;
				if (scenario === 'unseen') expect(recover.observation).toBeUndefined();
				else expect(recover.observation).toBe('observed-' + originalEpoch);
				if (scenario === 'current') {
					await expect.poll(() => peer.message('fresh')?.content).toBe('a real submission');
					expect(peer.activations).toBe(1);
					expect(peer.rows.size).toBe(15);
				} else {
					if (scenario === 'unseen') await expect.poll(() => notices).toContain('archive_resend_required');
					expect(peer.deleted).toBe(true);
					expect(peer.activations).toBe(0);
					expect(peer.rows.size).toBe(0);
				}
				expect(peer.openRequests.filter((p) => p.intentId === 'rejected-at-ingress')).toHaveLength(1);
			} finally {
				await context.close();
			}
		},
		30000
	);

	it('repairs a second session without trying to rebuild an acknowledged, locally deleted first session', async () => {
		const peer = new Peer();
		const second = new Peer('second');
		const [context, page] = await fixture(peer, [second]);
		try {
			await seed(page);
			await start(page);
			await expect.poll(() => peer.rows.size).toBe(14);
			await expect
				.poll(() => page.evaluate((conv) => window.sessionTestDb.table('archiveSessions').get(conv), conv))
				.toMatchObject({ dirty: 0 });
			const stable = peer.revision;
			await page.evaluate(async (conv) => {
				const db = window.sessionTestDb;
				await db.transaction('rw', db.tables, async () => {
					await db.table('messages').where('convId').equals(conv).delete();
					await db.table('conversations').delete(conv);
					await db
						.table('conversations')
						.add({ id: 'second', name: 'recover me', currNode: 'second-user', lastModified: 22 });
					await db.table('messages').add({
						id: 'second-user',
						convId: 'second',
						role: 'user',
						type: 'text',
						content: 'recover me',
						parent: null,
						children: [],
						timestamp: 22
					});
				});
				window.dispatchEvent(new Event('vastarmor-archive-error'));
				window.dispatchEvent(new Event('vastarmor-archive-wake'));
			}, conv);
			await expect
				.poll(() => {
					const h = second.rows.get('header');
					return h && JSON.parse(h.toString()).vastarmorArchiveCoverage;
				})
				.toBe('available-records');
			expect(
				await page.evaluate((conv) => window.sessionTestDb.table('archiveSessions').get(conv), conv)
			).toMatchObject({ dirty: 0, acked: stable, revision: stable });
			expect(peer.revision).toBe(stable);
			expect(peer.rows.size).toBe(14);
		} finally {
			await context.close();
		}
	}, 30000);

	it.each([false, true])(
		'reclaims an acknowledged, locally deleted original across a concurrent unrelated revision (lost ACK %s)',
		async (lost) => {
			const peer = new Peer();
			const [context, page] = await fixture(peer);
			try {
				await seed(page);
				await start(page);
				await expect.poll(() => peer.rows.size).toBe(14);
				await expect
					.poll(() => page.evaluate((conv) => window.sessionTestDb.table('archiveSessions').get(conv), conv))
					.toMatchObject({ dirty: 0 });
				peer.failChunks = true;
				await page.evaluate(async (conv) => {
					await window.sessionTestApi.retainOriginals(conv, 'u', [
						{ index: 0, file: new File(['source bytes'], 'raw.txt', { type: 'text/plain' }) }
					]);
					await window.sessionTestDb.table('messages').delete('u');
				}, conv);
				expect(await page.evaluate(() => window.sessionTestDb.table('archiveOriginals').count())).toBe(1);
				await page.reload();
				await start(page, false);
				const source = peer.source!;
				peer.failChunks = false;
				peer.loseCommitReply = lost;
				peer.afterPublish = async () => {
					peer.afterPublish = undefined;
					await page.evaluate(() =>
						window.sessionTestDb.table('messages').update('a5', { content: 'later edit' })
					);
				};
				const sync = () =>
					page.evaluate(
						({ conv, source }) =>
							window.sessionTestApi.syncArchiveSession(window.sessionTestDb, source, conv),
						{ conv, source }
					);
				if (lost) {
					await expect(sync()).rejects.toThrow();
					peer.loseCommitReply = false;
				} else {
					await sync();
					expect(await page.evaluate(() => window.sessionTestDb.table('archiveOriginals').count())).toBe(0);
				}
				expect(peer.message('a5').content).toBe('a5');
				expect(
					await page.evaluate(
						(conv) => window.sessionTestDb.table('archiveDirty').get([conv, 'message:a5']),
						conv
					)
				).toBeTruthy();
				await sync();
				await sync();
				expect(peer.message('a5').content).toBe('later edit');
				expect(
					[...peer.originals.values()].some((ref) => peer.rows.get(ref.key)?.toString() === 'source bytes')
				).toBe(true);
				expect(await page.evaluate(() => window.sessionTestDb.table('archiveOriginals').count())).toBe(0);
			} finally {
				await context.close();
			}
		},
		30000
	);

	it('keeps a known deletion on an empty replacement server until a new foreground send commits', async () => {
		const peer = new Peer();
		const [context, page] = await fixture(peer);
		try {
			await seed(page);
			await start(page);
			await expect
				.poll(() => page.evaluate((conv) => window.sessionTestDb.table('archiveSessions').get(conv), conv))
				.toMatchObject({ dirty: 0 });
			const source = peer.source!;
			const sync = () =>
				page.evaluate(
					({ conv, source }) => window.sessionTestApi.syncArchiveSession(window.sessionTestDb, source, conv),
					{ conv, source }
				);
			peer.remove();
			await sync();
			expect(
				await page.evaluate((conv) => window.sessionTestDb.table('archiveSessions').get(conv), conv)
			).toMatchObject({ epoch: 2, deleted: true });
			peer.epoch = 1;
			peer.revision = 0;
			peer.deleted = false;
			await page.reload();
			await start(page);
			await sync();
			expect(peer.rows.size).toBe(0);
			expect(
				await page.evaluate((conv) => window.sessionTestDb.table('archiveSessions').get(conv), conv)
			).toMatchObject({ epoch: 2, deleted: true, dirty: 0 });
			await page.evaluate(async (conv) => {
				window.sessionTestActivate = await window.sessionTestApi.prepareArchiveIntent(
					conv,
					'actual-empty-remote-click'
				);
			}, conv);
			await sync();
			expect(peer.rows.size).toBe(0);
			await page.evaluate(async (conv) => {
				const db = window.sessionTestDb,
					api = window.sessionTestApi;
				await db.transaction('rw', db.tables, async () => {
					await db.table('messages').add({
						id: 'u2',
						convId: conv,
						role: 'user',
						type: 'text',
						content: 'new after replacement',
						parent: 'a5',
						children: [],
						timestamp: 100
					});
					await api.markArchiveSubmission(conv, 'actual-empty-remote-click');
				});
				await window.sessionTestActivate();
			}, conv);
			await sync();
			expect(peer.rows.size).toBe(15);
			expect(peer.message('u2').content).toBe('new after replacement');
			expect(
				await page.evaluate((conv) => window.sessionTestDb.table('archiveSessions').get(conv), conv)
			).toMatchObject({ epoch: 1, deleted: false, dirty: 0 });
		} finally {
			await context.close();
		}
	}, 15000);

	it('keeps a known deletion and the resend notice after a rejected click on an empty replacement until a fresh submitted click succeeds', async () => {
		const peer = new Peer();
		const [context, page] = await fixture(peer);
		try {
			await page.addInitScript(() => {
				window.sessionTestMessages = [];
				window.addEventListener('vastarmor-archive-status', (event) => {
					const code = (event as CustomEvent<{ message?: string }>).detail.message;
					if (code) window.sessionTestMessages.push(code);
				});
			});
			await page.reload();
			await seed(page);
			await start(page);
			const state = () =>
				page.evaluate((conv) => window.sessionTestDb.table('archiveSessions').get(conv), conv);
			await expect.poll(state).toMatchObject({ dirty: 0 });
			const source = peer.source!;
			const sync = () =>
				page.evaluate(
					({ source, conv }) => window.sessionTestApi.syncArchiveSession(window.sessionTestDb, source, conv),
					{ source, conv }
				);
			const send = (id: string) =>
				page.evaluate(
					async ({ id, conv }) => {
						const db = window.sessionTestDb;
						const api = window.sessionTestApi;
						const done = await api.prepareArchiveIntent(conv, id);
						await db.transaction('rw', db.tables, async () => {
							await db
								.table('messages')
								.add({
									id,
									convId: conv,
									role: 'user',
									type: 'text',
									content: id,
									parent: 'a5',
									children: [],
									timestamp: 100
								});
							await api.markArchiveSubmission(conv, id);
						});
						await done();
					},
					{ id, conv }
				);
			peer.remove();
			await sync();
			expect(await state()).toMatchObject({ epoch: 2, deleted: true, observation: 'observed-2' });
			peer.epoch = 1;
			peer.revision = 0;
			peer.deleted = false;
			peer.rejectBeforeRegister = true;
			await send('rejected-on-empty');
			expect(
				peer.openRequests.some(
					(p) => p.recoverIntentId === 'rejected-on-empty' && p.observation === 'observed-2'
				)
			).toBe(true);
			expect(await state()).toMatchObject({ epoch: 2, deleted: true, needsResend: true });
			await expect
				.poll(() => page.evaluate(() => window.sessionTestMessages))
				.toContain('archive_resend_required');
			peer.rejectBeforeRegister = false;
			await page.reload();
			await start(page);
			await sync();
			await expect
				.poll(() => page.evaluate(() => window.sessionTestMessages))
				.toContain('archive_resend_required');
			expect(await state()).toMatchObject({ deleted: true, needsResend: true });
			expect(peer.rows.size).toBe(0);
			await send('fresh-on-empty');
			await sync();
			expect(peer.rows.size).toBe(16);
			expect(peer.message('fresh-on-empty').content).toBe('fresh-on-empty');
			expect(peer.message('rejected-on-empty').content).toBe('rejected-on-empty');
			expect(await state()).toMatchObject({ epoch: 1, deleted: false, dirty: 0, needsResend: false });
		} finally {
			await context.close();
		}
	}, 15000);

	it('preserves opaque legacy fields and non-JSON older tool data', async () => {
		const [context, page] = await fixture(new Peer());
		try {
			const projected = await page.evaluate(() =>
				window.sessionTestApi.exportedMessage({
					id: 'x',
					toolCalls: 'old-value',
					content: '字',
					unknownField: 42
				} as unknown as DatabaseMessage)
			);
			expect(projected).toEqual({ id: 'x', toolCalls: 'old-value', content: '字', unknownField: 42 });
		} finally {
			await context.close();
		}
	});
});
