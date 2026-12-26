/** Bind ephemeral projections to committed local rows and a single source incarnation. */
import type Dexie from 'dexie';
import type { DatabaseMessage } from '$lib/types';
import { archiveDatabase, type ArchiveSession } from './session-archive-db';
import { archiveDigest, archiveSource, exportedMessage, jsonBlob } from './session-archive-wire';
import { liveWriter, removeLiveNode } from './session-live';
import { forgetTask } from './vastarmor-task';

type Fields = { content: string; reasoningContent?: string; toolCalls?: string };
type Progress = Fields & { generation: string; completionId?: string };
type Lease = { key: string; generation: number; epoch: number; owner?: string; withdrawn?: boolean };
type Binding = {
	db: Dexie; convId: string; id: string; lease: Lease;
	wire: ReturnType<typeof liveWriter>; final?: Fields; sha?: string;
	renderer?: symbol; detached?: boolean; waiting?: boolean; unlock?: () => void;
};
const bindings = new Map<string, Binding>();
const receipts = new Map<string, Promise<void>>();
const withdrawals = new Set<string>();
let withdrawalRetry: ReturnType<typeof setTimeout> | undefined;
let coordination: BroadcastChannel | undefined;
const leaseKey = (convId: string, id: string) => 'live-owner:' + JSON.stringify([convId, id]);
const leasePrefix = (convId: string) => 'live-owner:' + JSON.stringify([convId]).slice(0, -1) + ',';
const quiet = () => {};
const fields = (row: Fields): Fields => ({
	content: row.content, reasoningContent: row.reasoningContent || '', toolCalls: row.toolCalls || ''
});
const equal = (a: Fields, b: Fields) => a.content === b.content &&
	(a.reasoningContent || '') === (b.reasoningContent || '') && (a.toolCalls || '') === (b.toolCalls || '');
const digest = (row: DatabaseMessage) => archiveDigest(jsonBlob(exportedMessage(row)));

async function allocate(db: Dexie, key: string, epoch: number, owner?: string): Promise<Lease | undefined> {
	const meta = db.table('archiveMeta');
	const generation = ((await meta.get('live-generation'))?.value ?? 0) + 1;
	if (!Number.isSafeInteger(generation)) return;
	await meta.put({ key: 'live-generation', value: generation });
	const lease = { key, generation, epoch, owner };
	await meta.put(lease);
	return lease;
}

/** Called within the transaction that creates the original renderer's progress row. */
export async function reserveLiveAuthor(db: Dexie, row: DatabaseMessage, owner: string) {
	const session = await db.table<ArchiveSession>('archiveSessions').get(row.convId);
	if (session && (!session.deleted || receipts.has(row.convId))) {
		await allocate(db, leaseKey(row.convId, row.id), session.epoch ?? 1, owner);
	}
}

function sameNative(witness: DatabaseMessage, current: DatabaseMessage) {
	// Descendants may already have attached. They change the final SHA, which
	// finishNative reads from the current row, but do not edit this answer.
	const { content, reasoningContent, toolCalls, children: _before, ...meta } = witness;
	const { content: body, reasoningContent: thought, toolCalls: tools, children: _after, ...actual } = current;
	return content === body && reasoningContent === thought && toolCalls === tools &&
		JSON.stringify(meta) === JSON.stringify(actual);
}

async function claim(db: Dexie, row: DatabaseMessage, owner?: string, replay = false,
	expectedGeneration?: number, completion?: string, finalWitness?: () => DatabaseMessage | undefined
): Promise<Lease | undefined> {
	await receipts.get(row.convId);
	const meta = db.table('archiveMeta');
	const messages = db.table<DatabaseMessage>('messages');
	const sessions = db.table<ArchiveSession>('archiveSessions');
	const progress = db.table<Progress>('vastarmorStreamProgress');
	const key = leaseKey(row.convId, row.id);
	return db.transaction('rw', [meta, messages, sessions, progress], async () => {
		const native = await messages.get(row.id);
		const session = await sessions.get(row.convId);
		if (native?.convId !== row.convId || !session || session.deleted) return;
		const prior: Lease | undefined = await meta.get(key);
		const epoch = session.epoch ?? 1;
		if (expectedGeneration !== undefined && (prior?.generation !== expectedGeneration || prior.withdrawn)) return;
		if (owner) {
			if (prior?.owner !== owner || prior.epoch !== epoch) return;
			const current = await progress.get(row.id);
			if (current) {
				if (current.generation !== owner || replay &&
					(!completion || completion !== (current.completionId || native.completionId))) return;
			} else {
				// The author may have finished and retired its progress while the real
				// submission receipt was in flight. A replay never receives this authority.
				const witness = !replay && finalWitness?.();
				if (!witness || !sameNative(witness, native)) return;
			}
			return prior;
		} else if (!equal(native, row)) return;
		return allocate(db, key, epoch);
	});
}

async function nativeRow(binding: Binding) {
	const { db, id, convId, lease } = binding;
	const messages = db.table<DatabaseMessage>('messages');
	const meta = db.table<Lease>('archiveMeta');
	return db.transaction('r', [messages, meta], async () => {
		if ((await meta.get(lease.key))?.generation !== lease.generation) return;
		const native = await messages.get(id);
		return native?.convId === convId ? native : undefined;
	});
}

async function parentCall(db: Dexie, convId: string, parent: string, callId: string) {
	const caller = await db.table<DatabaseMessage>('messages').get(parent);
	if (caller?.convId !== convId || caller.role !== 'assistant' || !caller.toolCalls) return {};
	try {
		const calls: unknown = JSON.parse(caller.toolCalls);
		if (!Array.isArray(calls)) return {};
		const matches = calls.flatMap((call, index) => call?.id === callId ? [index] : []);
		if (!matches.length) return {};
		return { toolOwner: parent, toolCallIndex: matches.length === 1 ? matches[0] : undefined };
	} catch { return {}; }
}

function install(db: Dexie, row: DatabaseMessage, lease: Lease, current: boolean, replay: boolean) {
	const previous = bindings.get(lease.key);
	if (previous && previous.lease.generation >= lease.generation) return;
	previous?.wire.stop();
	// Limit abandoned page-side publishers independently of the server's byte budget.
	if (bindings.size >= 128) {
		const candidates = [...bindings.values()];
		(candidates.find(b => b.final) ?? candidates[0]).wire.stop();
	}
	let source: Promise<string> | undefined;
	const title = row.role === 'user' ? row.content.slice(0, 120) : undefined;
	const messageId = row.id, convId = row.convId;
	const link = row.role === 'tool' && row.parent && row.toolCallId
		? parentCall(db, convId, row.parent, row.toolCallId).catch(() => ({})) : {};
	const stillOwner = async () => {
		const [state, latest] = await db.transaction('r', ['archiveMeta', 'archiveSessions'], () => Promise.all([
			db.table<ArchiveSession>('archiveSessions').get(convId), db.table<Lease>('archiveMeta').get(lease.key)
		]));
		if (latest?.withdrawn && latest.epoch === lease.epoch && latest.generation > lease.generation) {
			deliverWithdrawal(db, latest.key, latest.generation);
		}
		return !!state && !state.deleted && (state.epoch ?? 1) === lease.epoch &&
			latest?.generation === lease.generation && latest.epoch === lease.epoch && !latest.withdrawn;
	};
	const context = async () => {
		source ??= archiveSource(db).catch(error => { source = undefined; throw error; });
		return { source: await source, epoch: lease.epoch, title, stillOwner, ...await link };
	};
	let binding: Binding;
	const wire = liveWriter(row, lease.generation, context, current, replay, (confirmed?: boolean) => {
		if (bindings.get(lease.key) === binding) bindings.delete(lease.key);
		binding?.unlock?.();
		if (confirmed && binding) {
			const meta = db.table<Lease>('archiveMeta');
			void db.transaction('rw', meta, async () => {
				if ((await meta.get(lease.key))?.generation === lease.generation) await meta.delete(lease.key);
			}).catch(quiet);
		}
	}, (sha, epoch) => acceptLiveCommit(convId, epoch, [{ key: 'message:' + messageId, sha256: sha }]));
	binding = { db, convId, id: messageId, lease, wire };
	bindings.set(lease.key, binding);
	coordinationChannel();
	return binding;
}

function coordinationChannel() {
	if (typeof window === 'undefined' || typeof BroadcastChannel === 'undefined') return;
	if (!coordination) {
		try { coordination = new BroadcastChannel('vastarmor-session-live-renderer'); } catch { return; }
		coordination.onmessage = event => {
			const { key, generation, withdrawn } = event.data || {};
			const held = bindings.get(key);
			if (withdrawn) {
				if (held && Number.isSafeInteger(generation) && generation > held.lease.generation) {
					deliverWithdrawal(held.db, key, generation);
				}
				return;
			}
			if (!held || held.lease.generation !== generation || held.final) return;
			held.waiting = true;
			if (held.detached) held.wire.interrupt(() => { if (held.detached) held.wire.stop(); });
		};
	}
	return coordination;
}

async function finishNative(binding: Binding) {
	const row = await nativeRow(binding);
	if (!row || bindings.get(binding.lease.key) !== binding) return;
	const final = fields(row);
	binding.wire.update(row.content, row.reasoningContent || '', row.toolCalls || '');
	binding.final = final;
	const sha = await digest(row);
	if (bindings.get(binding.lease.key) !== binding || binding.final !== final) return;
	binding.sha = sha;
	binding.wire.finish(sha);
}

async function publishStatic(db: Dexie, row: DatabaseMessage, current: boolean, expectedGeneration?: number) {
	const lease = await claim(db, row, undefined, false, expectedGeneration);
	if (!lease) return;
	const binding = install(db, row, lease, current, false);
	if (binding) await finishNative(binding);
}

export function publishLiveMessage(row: DatabaseMessage, firstSend = false, receipt?: Promise<void>) {
	const db = archiveDatabase();
	if (!db) return;
	if (firstSend && receipt) {
		const pending = receipt.catch(quiet);
		receipts.set(row.convId, pending);
		void pending.then(() => { if (receipts.get(row.convId) === pending) receipts.delete(row.convId); });
	}
	void publishStatic(db, row, true).catch(quiet);
	if (firstSend) void (async () => {
		if ((await db.table<ArchiveSession>('archiveSessions').get(row.convId))?.acked) return;
		// A fresh upstream conversation has root → optional system/cwd → user.
		let parent = row.parent;
		const ancestors: DatabaseMessage[] = [];
		while (parent && ancestors.length < 3) {
			const node = await db.table<DatabaseMessage>('messages').get(parent);
			if (!node || node.convId !== row.convId || (node.role !== 'system' && !node.isSynthetic)) break;
			ancestors.push(node);
			parent = node.parent;
		}
		for (const node of ancestors.reverse()) await publishStatic(db, node, false);
	})().catch(quiet);
}

/** Project a single renderer; replay cannot claim an arbitrary assistant row. */
export function openLiveStream(row: DatabaseMessage, nativeOwner: string, replay = false) {
	const db = archiveDatabase();
	let completion: string | undefined;
	let binding: Binding | undefined;
	let opening = false, finished = false, detached = false, retryFinished = false;
	let latest: Fields | undefined;
	let observed: DatabaseMessage | undefined;
	let nextAttempt = 0;
	const renderer = Symbol();
	const owns = () => binding?.renderer === renderer;
	const detach = () => {
		if (!binding || !owns()) return;
		const held = binding;
		held.detached = true;
		held.wire.interrupt(() => { if (held.waiting && held.detached) held.wire.stop(); });
	};
	const drain = () => {
		if (!binding || !owns()) return;
		if (latest) binding.wire.update(latest.content, latest.reasoningContent || '', latest.toolCalls);
		if (finished) void finishNative(binding).catch(quiet);
		else if (detached) detach();
	};
	const use = (held: Binding) => {
		binding = held;
		observed = undefined;
		held.renderer = renderer;
		held.detached = false;
		drain();
	};
	const open = (finalEvent = false) => {
		if (!db || !nativeOwner || binding || (replay && !completion)) return;
		if (opening) {
			if (finalEvent) retryFinished = true;
			return;
		}
		if (!finalEvent && Date.now() < nextAttempt) return;
		opening = true;
		const finalWitness = () => finished && observed && equal(observed, latest ?? row) &&
			(!completion || !observed.completionId || completion === observed.completionId) ? observed : undefined;
		void claim(db, row, nativeOwner, replay, undefined, completion, finalWitness).then(async lease => {
			if (!lease) return;
			const previous = bindings.get(lease.key);
			if (previous?.lease.generation === lease.generation) {
				if (replay && previous.detached && !previous.final) {
					previous.wire.resumeReplay();
					use(previous);
				}
				return;
			}
			const channel = coordinationChannel();
			if (!channel || !navigator.locks) {
				const held = install(db, row, lease, true, replay);
				if (held) use(held);
				return;
			}
			if (replay) channel.postMessage({ key: lease.key, generation: lease.generation });
			await navigator.locks.request(lease.key + ':' + lease.generation, async () => {
				if (replay && (detached && !finished ||
					!await claim(db, row, nativeOwner, true, undefined, completion))) return;
				const held = install(db, row, lease, true, replay);
				if (!held) return;
				const released = new Promise<void>(resolve => { held.unlock = resolve; });
				use(held);
				await released;
			});
		}).catch(quiet).finally(() => {
			opening = false;
			nextAttempt = Date.now() + 250;
			if (retryFinished) { retryFinished = false; open(true); }
		});
	};
	open();
	return {
		observeNative(saved: DatabaseMessage) { if (!binding && !replay) observed = saved; },
		identify(id: string) { completion = id; open(); },
		update(content: string, reasoningContent: string, toolCalls?: string) {
			if (finished) return;
			detached = false;
			latest = { content, reasoningContent, toolCalls };
			if (binding && owns()) {
				binding.detached = false;
				binding.wire.update(content, reasoningContent, toolCalls);
			} else if (!binding) open();
		},
		finish() { if (!finished) { finished = true; if (binding) drain(); else open(true); } },
		interrupt() { detached = true; if (!finished) detach(); }
	};
}

/** A later commit may contain the same completed message with newly attached children or metadata. */
export function acceptLiveCommit(convId: string, epoch: number, items: { key: string; sha256: string }[]) {
	for (const item of items) {
		if (!item.key.startsWith('message:')) continue;
		const binding = bindings.get(leaseKey(convId, item.key.slice(8)));
		if (!binding?.final || binding.lease.epoch !== epoch || binding.sha === item.sha256) continue;
		void (async () => {
			const row = await nativeRow(binding);
			if (!row || !equal(row, binding.final!) || await digest(row) !== item.sha256) return;
			await publishStatic(binding.db, row, false, binding.lease.generation);
		})().catch(quiet);
	}
	const db = archiveDatabase();
	if (db) void reconcileOtherTab(db, convId, epoch, items).catch(quiet);
}

async function reconcileOtherTab(db: Dexie, convId: string, epoch: number, items: { key: string; sha256: string }[]) {
	// A different tab can ACK the outbox after the original tab closed. Look up just
	// this conversation's preview owners, never read a large baseline of historical rows.
	const prefix = leasePrefix(convId);
	const releases = await db.table<Lease>('archiveMeta').where('key').between(prefix, prefix + '\uffff').toArray();
	const eligible = new Map(releases.filter(lease => !lease.withdrawn && lease.epoch === epoch && !bindings.has(lease.key))
		.map(lease => [lease.key, lease]));
	if (!eligible.size) return;
	for (const item of items) {
		if (!item.key.startsWith('message:')) continue;
		const id = item.key.slice(8);
		const lease = eligible.get(leaseKey(convId, id));
		if (!lease) continue;
		const rows = db.table<DatabaseMessage>('messages');
		const progress = db.table('vastarmorStreamProgress');
		const row = await db.transaction('r', [rows, progress], async () => {
			if (await progress.get(id)) return;
			return rows.get(id);
		});
		if (row?.convId === convId && await digest(row) === item.sha256) {
			await publishStatic(db, row, false, lease.generation);
		}
	}
}

function retryWithdrawals(db: Dexie) {
	if (typeof window === 'undefined' || withdrawalRetry !== undefined) return;
	withdrawalRetry = setTimeout(() => {
		withdrawalRetry = undefined;
		resumeLiveWithdrawals(db);
	}, 30_000);
}

/** Any tab may finish a withdrawal. The shared mark survives closing the deleting tab. */
function deliverWithdrawal(db: Dexie, key: string, generation: number) {
	const token = key + ':' + generation;
	if (withdrawals.has(token)) return;
	withdrawals.add(token);
	void (async () => {
		const meta = db.table<Lease>('archiveMeta');
		const lease = await meta.get(key);
		if (!lease?.withdrawn || lease.generation !== generation) return;
		const [convId, id] = JSON.parse(key.slice('live-owner:'.length)) as [string, string];
		const local = bindings.get(key);
		if (local && local.lease.epoch === lease.epoch && local.lease.generation < generation) local.wire.stop();
		if (!await removeLiveNode(convId, id, generation, async () => ({
			source: await archiveSource(db), epoch: lease.epoch
		}))) { retryWithdrawals(db); return; }
		await db.transaction('rw', meta, async () => {
			const current = await meta.get(key);
			if (current?.withdrawn && current.generation === generation && current.epoch === lease.epoch) {
				await meta.delete(key);
			}
		});
	})().catch(() => retryWithdrawals(db)).finally(() => withdrawals.delete(token));
}

export function resumeLiveWithdrawals(db: Dexie) {
	const prefix = 'live-owner:';
	void db.table<Lease>('archiveMeta').where('key').between(prefix, prefix + '\uffff').toArray().then(leases => {
		for (const lease of leases) {
			if (lease.withdrawn) deliverWithdrawal(db, lease.key, lease.generation);
		}
	}).catch(quiet);
}

function withdraw(conversations: Set<string>, messages?: Set<string>) {
	const db = archiveDatabase();
	if (!db || !conversations.size || messages?.size === 0) return;
	void (async () => {
		const meta = db.table('archiveMeta');
		const sessions = db.table<ArchiveSession>('archiveSessions');
		const rows = db.table('messages');
		const prefix = conversations.size === 1 ? leasePrefix([...conversations][0]) : 'live-owner:';
		const removed = await db.transaction('rw', [meta, sessions, rows], async () => {
			// Native range deletes may cover many years of history. Only outstanding
			// publishers need a fence, including writers in another tab awaiting start.
			const leases: Lease[] = await meta.where('key').between(prefix, prefix + '\uffff').toArray();
			const candidates = new Map(leases.map(lease => [lease.key, lease]));
			for (const binding of bindings.values()) {
				if (conversations.has(binding.convId) && !candidates.has(binding.lease.key)) {
					candidates.set(binding.lease.key, binding.lease);
				}
			}
			const result: Lease[] = [];
			const epochs = new Map<string, number | undefined>();
			const previous = (await meta.get('live-generation'))?.value ?? 0;
			let next = previous;
			for (const lease of candidates.values()) {
				const [convId, id] = JSON.parse(lease.key.slice('live-owner:'.length)) as [string, string];
				if (!conversations.has(convId) || (messages && !messages.has(id))) continue;
				if (lease.withdrawn) { result.push(lease); continue; }
				if (!epochs.has(convId)) {
					const session = await sessions.get(convId);
					epochs.set(convId, session && !session.deleted ? session.epoch ?? 1 : undefined);
				}
				if (epochs.get(convId) !== lease.epoch || await rows.get(id)) continue;
				next = Math.max(next, lease.generation) + 1;
				if (!Number.isSafeInteger(next)) throw new Error('Live generation exhausted');
				const mark = { key: lease.key, generation: next, epoch: lease.epoch, withdrawn: true };
				await meta.put(mark);
				result.push(mark);
			}
			if (next !== previous) await meta.put({ key: 'live-generation', value: next });
			return result;
		});
		for (const lease of removed) {
			deliverWithdrawal(db, lease.key, lease.generation);
			try {
				coordinationChannel()?.postMessage({ key: lease.key, generation: lease.generation, withdrawn: true });
			} catch { /* Other tabs also notice the persistent mark on their next heartbeat. */ }
		}
	})().catch(quiet);
}

export function removeLiveMessages(convId: string, ids?: string[]) {
	forgetTask(convId, ids);
	withdraw(new Set([convId]), ids && new Set(ids));
}

export function removeLiveConversations(convIds: string[]) {
	for (const id of convIds) forgetTask(id);
	withdraw(new Set(convIds));
}
