import Dexie, { type DBCoreKeyRange, type DBCoreMutateRequest, type DBCoreTable } from 'dexie';
import { projectStreamRecord, type StreamProgress } from './session-archive-stream';

/** Tables live in the chat database so that a chat write and its small dirty key commit together. */
const schema = {
	archiveMeta: 'key',
	archiveSessions: 'convId,dirty',
	archiveDirty: '[convId+key],convId,[convId+revision]',
	archiveOriginals: '[convId+id],convId,[convId+messageId]',
	vastarmorStreamProgress: 'id,convId'
};

export interface ArchiveSession {
	convId: string;
	revision: number;
	acked: number;
	dirty: number;
	epoch?: number;
	deleted?: boolean;
}

export interface ArchiveChange {
	key: string;
	saved?: Record<string, unknown>;
}

export interface ArchiveDirty extends ArchiveChange {
	convId: string;
	revision: number;
}

export interface ArchiveOriginal {
	convId: string;
	id: string;
	messageId: string;
	index: number;
	name: string;
	mime: string;
	blob: Blob;
}

let activeDatabase: Dexie | undefined;
let wake = () => {};
let reportFailure = () => {};
const installed = new WeakSet<Dexie>();
const fallbackTransactions = new WeakSet<IDBTransaction>();
const sourceTable = (name: string) => name === 'conversations' || name === 'messages';

export function archiveDatabase() {
	return activeDatabase;
}

function flagRepair() {
	try {
		localStorage.setItem('vastarmorai.archive.repair', '1');
	} catch {
		// A private browser can disable localStorage. Retry in this page anyway.
	}
	reportFailure();
}

function initialSession(convId: string): ArchiveSession {
	return { convId, revision: 0, acked: 0, dirty: 1 };
}

function advancedSession(convId: string, current?: ArchiveSession): ArchiveSession {
	const previous = current ?? initialSession(convId);
	return { ...previous, dirty: 1, revision: previous.revision + 1 };
}

/** Used by original attachment and streaming writers inside their own atomically scoped transactions. */
export async function markArchiveChanges(
	db: Dexie,
	convId: string,
	changes: ArchiveChange[]
): Promise<number> {
	const sessions = db.table<ArchiveSession>('archiveSessions');
	const dirty = db.table<ArchiveDirty>('archiveDirty');
	return db.transaction('rw', sessions, dirty, async () => {
		const next = advancedSession(convId, await sessions.get(convId));
		await sessions.put(next);
		await dirty.bulkPut(changes.map((change) => ({ ...change, convId, revision: next.revision })));
		return next.revision;
	});
}

export async function touchArchiveMessage(
	db: Dexie,
	convId: string,
	messageId: string
): Promise<void> {
	await markArchiveChanges(db, convId, [{ key: 'message:' + messageId }]);
	wake();
}

/** Seed a v1 database by primary key. Only a compact session marker is needed for a full baseline. */
export async function initializeArchiveSessions(db: Dexie): Promise<void> {
	const sessions = db.table<ArchiveSession>('archiveSessions');
	const conversations = db.table('conversations');
	let after = '';
	for (;;) {
		const page: string[] = await db.transaction('rw', sessions, conversations, async () => {
			const ids = (await conversations
				.where(':id')
				.above(after)
				.limit(64)
				.primaryKeys()) as string[];
			const existing = await sessions.bulkGet(ids);
			const changed: ArchiveSession[] = [];
			for (let i = 0; i < ids.length; ++i) {
				const old = existing[i];
				if (!old) changed.push(advancedSession(ids[i]));
			}
			if (changed.length) await sessions.bulkPut(changed);
			return ids;
		});
		if (page.length < 64) break;
		after = page[page.length - 1];
	}
}

// Archive-only IDB request failures must not implicitly abort a successful chat write.
function request<T>(operation: IDBRequest<T>): Promise<T> {
	return new Promise((resolve, reject) => {
		operation.onsuccess = () => resolve(operation.result);
		operation.onerror = (event) => {
			event.preventDefault();
			event.stopPropagation();
			reject(operation.error);
		};
	});
}

type SourceRow = Record<string, unknown> & { id: string; convId?: string };

async function noteRows(
	transaction: IDBTransaction,
	table: string,
	rows: (SourceRow | undefined)[],
	deleting: boolean
) {
	const groups = new Map<string, SourceRow[]>();
	for (const row of rows) {
		if (!row || typeof row.id !== 'string') continue;
		const convId = table === 'messages' ? row.convId : row.id;
		if (!convId) continue;
		const group = groups.get(convId) ?? [];
		group.push(row);
		groups.set(convId, group);
	}
	const dirty = transaction.objectStore('archiveDirty');
	const sessions = transaction.objectStore('archiveSessions');
	for (const [convId, group] of groups) {
		const state: ArchiveSession | undefined = await request(sessions.get(convId));
		const next = advancedSession(convId, state);
		let touched = false;
		for (const row of group) {
			const key = table === 'messages' ? 'message:' + row.id : 'header';
			let saved = deleting ? row : undefined;
			let progress: StreamProgress | undefined;
			let pendingOriginals = false;
			if (deleting && table === 'messages') {
				progress = await request(transaction.objectStore('vastarmorStreamProgress').get(row.id));
				if (progress)
					saved = projectStreamRecord(
						row as SourceRow & { convId: string; content: string },
						progress
					);
				const originals = transaction.objectStore('archiveOriginals');
				const ids = await request(
					originals.index('[convId+messageId]').getAllKeys([convId, row.id])
				);
				// The browser keeps originals while their source message exists. At local
				// deletion a clean remote ACK makes it safe to reclaim these local blobs.
				if (state && (state.deleted || (!state.dirty && state.acked >= state.revision))) {
					for (const id of ids) await request(originals.delete(id));
				} else {
					pendingOriginals = ids.length > 0;
				}
			}
			const needed =
				!deleting ||
				!state?.acked ||
				!!progress ||
				pendingOriginals ||
				(await request(dirty.getKey([convId, key])));
			if (needed) {
				// Ordinary writes only queue the key. Pin the final value when a local delete
				// would otherwise remove the only unacknowledged copy before the upload.
				const change: ArchiveDirty = { convId, key, revision: next.revision };
				if (saved) change.saved = saved;
				await request(dirty.put(change));
				touched = true;
			}
			if (progress)
				await request(transaction.objectStore('vastarmorStreamProgress').delete(row.id));
		}
		if (touched) await request(sessions.put(next));
	}
}

function nativeRange(range: DBCoreKeyRange): IDBKeyRange | undefined {
	if (range.lower === undefined)
		return range.upper === undefined
			? undefined
			: IDBKeyRange.upperBound(range.upper, range.upperOpen);
	if (range.upper === undefined) return IDBKeyRange.lowerBound(range.lower, range.lowerOpen);
	return IDBKeyRange.bound(range.lower, range.upper, range.lowerOpen, range.upperOpen);
}

async function captureDeletes(
	transaction: IDBTransaction,
	table: string,
	operation: DBCoreMutateRequest
) {
	const source = transaction.objectStore(table);
	if (operation.type === 'delete') {
		for (let i = 0; i < operation.keys.length; i += 8) {
			const rows = await Promise.all(
				operation.keys.slice(i, i + 8).map((key) => request(source.get(key)))
			);
			await noteRows(transaction, table, rows, true);
		}
	} else if (operation.type === 'deleteRange' && operation.range.type !== 4) {
		let range = nativeRange(operation.range);
		for (;;) {
			const rows: SourceRow[] = await request(source.getAll(range, 8));
			if (rows.length) await noteRows(transaction, table, rows, true);
			if (rows.length < 8) break;
			const last = rows[rows.length - 1].id;
			const { upper, upperOpen } = operation.range;
			if (upper !== undefined && indexedDB.cmp(last, upper) >= 0) break;
			range =
				upper === undefined
					? IDBKeyRange.lowerBound(last, true)
					: IDBKeyRange.bound(last, upper, true, upperOpen);
		}
	}
}

function attachCapture(db: Dexie) {
	if (installed.has(db)) return;
	installed.add(db);
	const tails = new WeakMap<IDBTransaction, Promise<unknown>>();
	db.use({
		stack: 'dbcore',
		name: 'vastarmor-session-archive',
		// Operate immediately above native IDB, below the Dexie hook middleware. The
		// latter uses its own transaction scope, which a native IDB request does not carry.
		level: -10,
		create(core) {
			return {
				...core,
				transaction(stores, mode, options) {
					if (mode !== 'readwrite' || !stores.some(sourceTable)) {
						return core.transaction(stores, mode, options);
					}
					const scope = [
						...new Set([
							...stores,
							'archiveSessions',
							'archiveDirty',
							'archiveOriginals',
							'vastarmorStreamProgress'
						])
					];
					const tx = core.transaction(scope, mode, options) as IDBTransaction;
					tx.addEventListener('complete', () => wake(), { once: true });
					return tx;
				},
				table(name): DBCoreTable {
					const table = core.table(name);
					if (!sourceTable(name)) return table;
					return {
						...table,
						mutate(operation) {
							const tx = operation.trans as IDBTransaction;
							if (!tx.objectStoreNames.contains('archiveDirty') || fallbackTransactions.has(tx))
								return table.mutate(operation);
							const apply = async () => {
								const deleting = operation.type === 'delete' || operation.type === 'deleteRange';
								if (deleting) {
									try {
										await captureDeletes(tx, name, operation);
									} catch {
										flagRepair();
									}
								}
								const result = await table.mutate(operation);
								if (operation.type === 'put' || operation.type === 'add') {
									const rows = operation.values.filter((_, i) => !(i in result.failures));
									try {
										await noteRows(tx, name, rows, false);
									} catch {
										flagRepair();
									}
								}
								return result;
							};
							// Concurrent mutations in one IndexedDB transaction share a queue. Without
							// this serialization two simultaneous writes could allocate the same revision.
							const previous = tails.get(tx);
							const next = previous ? previous.then(apply, apply) : apply();
							tails.set(tx, next);
							return next;
						}
					};
				}
			};
		}
	});
}

export function configureArchive(db: Dexie) {
	db.version(2).stores(schema);
	attachCapture(db);
}

export function installArchiveCapture(db: Dexie, onWake: () => void, onFailure: () => void) {
	activeDatabase = db;
	wake = onWake;
	reportFailure = onFailure;
	attachCapture(db);
}

class ArchiveWriteError extends Error {}

/** Mark errors from sidecar writes; ordinary chat errors propagate to the upstream UI. */
export function archiveWriteFailed(error: unknown): never {
	throw new ArchiveWriteError('Could not retain the archive change', { cause: error });
}

export function archiveWriteDisabled() {
	const transaction = Dexie.currentTransaction;
	return !!transaction && fallbackTransactions.has(transaction.idbtrans);
}

/** Retry one atomic business operation after its entire native transaction has rolled back. */
export async function retryArchiveWrite<T>(operation: () => Promise<T>): Promise<T> {
	if (Dexie.currentTransaction) return operation();
	try {
		return await operation();
	} catch (error) {
		const db = activeDatabase;
		if (
			!db ||
			(!(error instanceof ArchiveWriteError) &&
				(error as { name?: string })?.name !== 'QuotaExceededError')
		)
			throw error;
		flagRepair();
		return db.transaction('rw', db.tables, (transaction) => {
			fallbackTransactions.add(transaction.idbtrans);
			return operation();
		});
	}
}
