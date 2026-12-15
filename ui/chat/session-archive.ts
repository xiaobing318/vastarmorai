/** Durable browser-side replication of the gateway WebUI's conversation and message trees. */
import Dexie from 'dexie';
import type { DatabaseMessage } from '$lib/types/database';
import {
	archiveWriteDisabled,
	archiveWriteFailed,
	configureArchive,
	initializeArchiveSessions,
	installArchiveCapture,
	markArchiveChanges,
	type ArchiveSession,
	type ArchiveOriginal,
	type ArchiveDirty
} from './session-archive-db';
import { projectStreamMessage } from './session-archive-stream';
import { acceptLiveCommit, resumeLiveWithdrawals } from './session-live-binding';
import {
	ArchiveHttpError,
	archiveRequest,
	archiveSource as sourceId,
	exportedMessage,
	jsonBlob,
	randomSource,
	stageArchiveItem,
	type ArchiveItem
} from './session-archive-wire';

export { configureArchive };
export { exportedMessage };

type OpenResult = {
	epoch: number;
	revision: number;
	deleted: boolean;
	challenge?: string;
	observation?: string;
};
interface IntentReceipt {
	key: string;
	actionId: string;
	convId: string;
	challenge?: string;
	observation?: string;
	retryAt?: number;
	retryDelay?: number;
	emptyRemote?: boolean;
	localEpoch?: number;
}
interface OriginalRef {
	key: string;
	messageId: string;
	index: number;
	name: string;
	mime: string;
}
type WorkState = ArchiveSession & {
	rebuild?: boolean;
	reactivatedEpoch?: number;
	coverageLimited?: boolean;
	observation?: string;
	needsResend?: boolean;
};
type Inherit = { messageId: string; slots: { from: number; index: number }[] };

const STATES = 'archiveSessions';
const DIRTY = 'archiveDirty';
const ORIGINALS = 'archiveOriginals';
const META = 'archiveMeta';
const REPAIR_KEY = 'vastarmorai.archive.repair';
const snapshotTables = [
	STATES,
	DIRTY,
	ORIGINALS,
	'messages',
	'conversations',
	'vastarmorStreamProgress'
];
const noAction = async () => {};
let database: Dexie | undefined;
let busy = false;
let scheduled: ReturnType<typeof setTimeout> | undefined;
let seenCursor: string | undefined;
let scanFinished = false;
let rescanNeeded = false;
let storageFailure = false;
let lastStatus = '';
const retry = new Map<string, { due: number; delay: number }>();
const blocked = new Map<string, string>();
const needsResend = new Set<string>();
// The queued UI action owns its uncommitted receipt. Discarding a draft must not
// keep its capability alive for the rest of a long-lived browser tab.
const submitted = new Map<string, WeakRef<IntentReceipt>>();
const abandoned = new FinalizationRegistry<string>((id) => submitted.delete(id));

function report(state: 'pending' | 'synced' | 'failed', message?: string) {
	if (!message && needsResend.size) {
		state = 'failed';
		message = 'archive_resend_required';
	}
	const status = state + (message ?? '');
	if (status === lastStatus) return;
	lastStatus = status;
	window.dispatchEvent(new CustomEvent('vastarmor-archive-status', { detail: { state, message } }));
}

function repairLater() {
	storageFailure = true;
	rescanNeeded = true;
	try {
		localStorage.setItem(REPAIR_KEY, '1');
	} catch {
		/* Storage can be disabled or full. */
	}
	report('failed');
	schedule(5000);
}

function schedule(delay = 300) {
	if (scheduled || !database) return;
	scheduled = setTimeout(() => {
		scheduled = undefined;
		void drain();
	}, delay);
}

/** Fix the key set and revision in one read transaction. Bodies are read individually.
 * A later write advances the revision and defers publication of this staged snapshot. */
async function planUpload(db: Dexie, convId: string, remote: OpenResult) {
	return db.transaction('r', snapshotTables, async () => {
		const session: WorkState | undefined = await db.table(STATES).get(convId);
		if (!session) return;
		// An acknowledgement may have been lost, or another tab may already have
		// published this exact browser revision before recording the local ACK.
		if (remote.revision > 0 && remote.revision >= session.revision) return;
		const needsTree =
			remote.revision === 0 ||
			remote.revision < session.acked ||
			session.deleted === true ||
			session.rebuild === true ||
			remote.epoch !== session.epoch;
		const dirtyKeys = await db.table(DIRTY).where('convId').equals(convId).primaryKeys();
		const keys = new Set<string>(dirtyKeys.map((k) => (k as [string, string])[1]));
		// A previously archived chat can be gone from the browser when an
		// administrator restores the server. Reuse its committed server header
		// for any remaining local deltas rather than requiring a missing copy.
		const baseline =
			needsTree &&
			(!!(await db.table('conversations').where(':id').equals(convId).count()) ||
				!!(await db.table(DIRTY).get([convId, 'header']))?.saved);
		if (baseline) {
			keys.add('header');
			const messageIds = await db.table('messages').where('convId').equals(convId).primaryKeys();
			for (const id of messageIds) keys.add('message:' + id);
		}
		const messages: string[] = [];
		for (const key of keys) if (key.startsWith('message:')) messages.push(key.slice(8));
		return {
			revision: session.revision,
			baseline,
			clock: session,
			header: keys.has('header'),
			coverageLimited: session.coverageLimited,
			messages,
			dirtyKeys: keys
		};
	});
}

async function readHeader(db: Dexie, convId: string) {
	return db.transaction('r', ['conversations', DIRTY], async () => {
		const row =
			(await db.table('conversations').get(convId)) ??
			(await db.table(DIRTY).get([convId, 'header']))?.saved;
		return row ? { harness: 'llama.app', type: 'session', ...row } : undefined;
	});
}

async function readMessage(db: Dexie, convId: string, id: string) {
	return db.transaction('r', ['messages', DIRTY, 'vastarmorStreamProgress'], async () => {
		const row = await db.table<DatabaseMessage>('messages').get(id);
		if (row?.convId === convId) return exportedMessage(await projectStreamMessage(db, row));
		const old: ArchiveDirty | undefined = await db.table(DIRTY).get([convId, 'message:' + id]);
		return old?.saved ? exportedMessage(old.saved as unknown as DatabaseMessage) : undefined;
	});
}

// Epochs are monotone within one server history, but restoring a backup can
// rewind the epoch or restore the tombstone that preceded a same-epoch revival.
function needsConfirmation(local: WorkState, remote: OpenResult) {
	if (local.epoch === undefined) return false;
	if (local.epoch !== remote.epoch) return local.epoch > remote.epoch;
	if (remote.deleted !== !!local.deleted) return true;
	return remote.deleted && !!local.observation && local.observation !== remote.observation;
}

function sameWatermark(row: WorkState, before?: WorkState) {
	return (
		!!before &&
		row.epoch === before.epoch &&
		row.revision === before.revision &&
		row.acked === before.acked &&
		row.deleted === before.deleted &&
		row.reactivatedEpoch === before.reactivatedEpoch &&
		row.observation === before.observation
	);
}

function initialRemote(remote: OpenResult) {
	return remote.epoch === 1 && remote.revision === 0 && !remote.deleted;
}

async function acknowledge(
	db: Dexie,
	convId: string,
	remote: OpenResult,
	originalRows?: OriginalRef[],
	rollbackFrom?: WorkState,
	noLocalData = false
) {
	await db.transaction('rw', [STATES, DIRTY, ORIGINALS, 'messages'], async () => {
		const row: WorkState | undefined = await db.table(STATES).get(convId);
		if (!row) return;
		const rollback = needsConfirmation(row, remote);
		if (rollback && !sameWatermark(row, rollbackFrom)) return;
		if (noLocalData && !sameWatermark(row, rollbackFrom)) return;
		if (row.needsResend) needsResend.add(convId);
		else needsResend.delete(convId);
		const pending = db.table(DIRTY);
		if (row.deleted && initialRemote(remote)) {
			// An empty replacement server cannot know about this administrative
			// deletion. Keep the local tombstone until a real new submission.
			await db.table(STATES).update(convId, { dirty: 0 });
			await pending.where('convId').equals(convId).delete();
			return;
		}
		const staleAck =
			!rollback && !noLocalData && row.epoch === remote.epoch && row.acked > remote.revision;
		if (!staleAck) {
			const dirty = noLocalData || remote.deleted || row.revision <= remote.revision ? 0 : 1;
			await db.table(STATES).update(convId, {
				epoch: remote.epoch,
				deleted: remote.deleted,
				acked: remote.revision,
				observation: remote.deleted ? remote.observation : undefined,
				reactivatedEpoch: rollback ? undefined : row.reactivatedEpoch,
				dirty,
				rebuild: false
			});
			if (remote.deleted) await pending.where('convId').equals(convId).delete();
			else
				await pending
					.where('[convId+revision]')
					.between([convId, 0], [convId, remote.revision], true, true)
					.delete();
		}
		const candidates: Pick<OriginalRef, 'key' | 'messageId'>[] = originalRows ?? [];
		if (!originalRows && (remote.revision > row.acked || (remote.deleted && !row.deleted))) {
			// A commit can reach the server before this browser receives its ACK.
			// Recover orphan candidates by index keys without reading attachment bodies.
			await db
				.table(ORIGINALS)
				.where('[convId+messageId]')
				.between([convId, Dexie.minKey], [convId, Dexie.maxKey], true, true)
				.eachKey((key, cursor) => {
					candidates.push({
						messageId: (key as string[])[1],
						key: 'original:' + (cursor.primaryKey as string[])[1]
					});
				});
		}
		for (const ref of candidates) {
			// An unrelated message may already have a newer pending revision. Keep only
			// blobs still used by this source message or by a pending change to this item.
			if (await db.table('messages').where(':id').equals(ref.messageId).count()) continue;
			if (
				await pending
					.where(':id')
					.anyOf([
						[convId, 'message:' + ref.messageId],
						[convId, ref.key]
					])
					.count()
			)
				continue;
			await db.table(ORIGINALS).delete([convId, ref.key.slice(9)]);
		}
	});
}

export async function syncArchiveSession(db: Dexie, source: string, convId: string) {
	let initial = await db.table<WorkState>(STATES).get(convId);
	if (!initial) return;
	const remote = await archiveRequest<OpenResult>(source, 'open', { convId });
	// An administrator can restore an older backup of the server. Only adopt a
	// lower epoch after a fresh second read, and only while the local watermark
	// is still exactly the one with which this network attempt started.
	const confirmed = async (candidate: OpenResult) => {
		const current = await archiveRequest<OpenResult>(source, 'open', { convId });
		return (
			current.epoch === candidate.epoch &&
			current.revision === candidate.revision &&
			current.deleted === candidate.deleted &&
			current.observation === candidate.observation
		);
	};
	const accept = async (candidate: OpenResult, refs?: OriginalRef[]) => {
		const bound = initial!;
		if (!needsConfirmation(bound, candidate)) {
			await acknowledge(db, convId, candidate, refs);
		} else if (await confirmed(candidate)) {
			await acknowledge(db, convId, candidate, refs, bound);
		}
	};
	if (remote.deleted || (initial.deleted && initialRemote(remote))) {
		await accept(remote);
		return;
	}
	// A server backup can also be ahead of a restored browser. Allocate pending
	// local edits above the remote clock; otherwise the next edit would be ACKed
	// without ever being transmitted.
	if (
		remote.revision > initial.revision ||
		(remote.revision > 0 &&
			remote.revision === initial.revision &&
			initial.epoch !== undefined &&
			remote.epoch !== initial.epoch)
	) {
		if (!(await confirmed(remote))) return;
		const before = initial;
		initial = await db.transaction('rw', [STATES, DIRTY], async () => {
			const row: WorkState | undefined = await db.table(STATES).get(convId);
			if (!row || !sameWatermark(row, before)) return;
			const changes = await db.table(DIRTY).where('convId').equals(convId).count();
			const revision = remote.revision + (changes || row.rebuild ? 1 : 0);
			await db.table(STATES).update(convId, { revision });
			return { ...row, revision };
		});
		if (!initial) return;
	}
	const plan = await planUpload(db, convId, remote);
	if (!plan) {
		await accept(remote);
		return;
	}
	if (!plan.header && !plan.messages.length && !plan.dirtyKeys.size) {
		if (await confirmed(remote)) await acknowledge(db, convId, remote, undefined, plan.clock, true);
		return;
	}
	if (remote.revision === 0 && !plan.baseline && !plan.header) {
		throw new ArchiveHttpError(422, 'archive_source_missing');
	}
	const context = { convId, epoch: remote.epoch, revision: plan.revision };
	const items: ArchiveItem[] = [];
	const originals: OriginalRef[] = [];
	const reused: ArchiveOriginal[] = [];
	if (plan.header) {
		const header = await readHeader(db, convId);
		if (!header && plan.baseline) throw new Error('Missing archive conversation header');
		if (header)
			items.push(
				await stageArchiveItem(
					source,
					context,
					'header',
					jsonBlob(
						plan.coverageLimited
							? { ...header, vastarmorArchiveCoverage: 'available-records' }
							: header
					)
				)
			);
	}
	for (const id of plan.messages) {
		const message = await readMessage(db, convId, id);
		if (!message) continue;
		items.push(await stageArchiveItem(source, context, 'message:' + id, jsonBlob(message)));
		const ids = await db
			.table(ORIGINALS)
			.where('[convId+messageId]')
			.equals([convId, id])
			.primaryKeys();
		for (const pk of ids) {
			const row: ArchiveOriginal | undefined = await db.table(ORIGINALS).get(pk);
			if (!row) continue;
			const key = 'original:' + row.id;
			originals.push({ key, messageId: id, index: row.index, name: row.name, mime: row.mime });
			if (plan.baseline || plan.dirtyKeys.has(key))
				items.push(await stageArchiveItem(source, context, key, row.blob));
			else reused.push(row);
		}
	}
	if ((await db.table(STATES).get(convId))?.revision !== plan.revision) return;
	const publish = async () => {
		const envelope = { ...context, baseline: plan.baseline, baseRevision: remote.revision };
		const manifest = { items, originals };
		const packed = jsonBlob(manifest);
		if (items.length > 12000 || packed.size > 1024 * 1024) {
			const { sha256, size } = await stageArchiveItem(source, context, 'manifest', packed);
			await archiveRequest(source, 'commit', { ...envelope, manifest: { sha256, size } });
		} else await archiveRequest(source, 'commit', { ...envelope, ...manifest });
	};
	try {
		await publish();
	} catch (error) {
		if (
			!(error instanceof ArchiveHttpError) ||
			error.code !== 'missing_archive_item' ||
			!reused.length
		)
			throw error;
		for (const row of reused)
			items.push(await stageArchiveItem(source, context, 'original:' + row.id, row.blob));
		await publish();
	}
	await accept({ ...remote, revision: plan.revision }, originals);
	// The live projection can retire only against this commit's exact message records.
	void Promise.resolve().then(() => acceptLiveCommit(convId, remote.epoch, items)).catch(() => {});
}

async function rebuildAfterStorageFailure(db: Dexie) {
	await initializeArchiveSessions(db);
	let cursor: string | undefined;
	const states = db.table<WorkState, string>(STATES);
	for (;;) {
		const rows = await (
			cursor === undefined ? states.orderBy(':id') : states.where(':id').above(cursor)
		)
			.limit(32)
			.primaryKeys();
		if (!rows.length) break;
		await db.transaction('rw', [states, db.table('conversations'), db.table(DIRTY)], async () => {
			for (const key of rows) {
				const s = await states.get(key);
				const hasHeader =
					(await db.table('conversations').where(':id').equals(key).count()) ||
					(await db.table(DIRTY).get([key, 'header']))?.saved;
				if (s && !s.deleted && hasHeader)
					await states.update(key, {
						revision: s.revision + 1,
						dirty: 1,
						rebuild: true,
						coverageLimited: true
					});
			}
		});
		cursor = rows[rows.length - 1];
	}
	try {
		localStorage.removeItem(REPAIR_KEY);
	} catch {
		/* unavailable */
	}
	storageFailure = false;
}

async function drain() {
	if (busy || !database) return;
	const db = database;
	busy = true;
	let next = 30000;
	try {
		if (rescanNeeded) {
			rescanNeeded = false;
			try {
				await rebuildAfterStorageFailure(db);
			} catch (e) {
				rescanNeeded = true;
				throw e;
			}
		}
		const source = await sourceId(db);
		let nextIntent = Infinity;
		const waiting = await db
			.table<IntentReceipt>(META)
			.where(':id')
			.startsWith('intent:')
			.filter((receipt) => {
				if (!receipt.retryAt || receipt.retryAt <= Date.now()) return true;
				nextIntent = Math.min(nextIntent, receipt.retryAt);
				return false;
			})
			.limit(8)
			.toArray();
		for (const receipt of waiting) {
			try {
				await redeemIntent(db, source, receipt);
			} catch {
				const delay = Math.min(60000, (receipt.retryDelay ?? 1000) * 2);
				const retryAt = Date.now() + delay;
				nextIntent = Math.min(nextIntent, retryAt);
				await db.table(META).update(receipt.key, { retryDelay: delay, retryAt });
			}
		}
		const states = db.table<WorkState, string>(STATES);
		const work = new Set<string>();
		if (!scanFinished) {
			const page = await (
				seenCursor === undefined ? states.orderBy(':id') : states.where(':id').above(seenCursor)
			)
				.limit(8)
				.primaryKeys();
			for (const key of page) work.add(key);
			seenCursor = page.at(-1);
			scanFinished = page.length < 8;
		}
		const now = Date.now();
		// Skip a broken session without hiding unrelated work later in the index.
		const pending = await states
			.where('dirty')
			.equals(1)
			.filter((s) => (retry.get(s.convId)?.due ?? 0) <= now)
			.limit(8)
			.primaryKeys();
		for (const key of pending) work.add(key);
		for (const [key, failure] of retry) if (failure.due <= now && work.size < 8) work.add(key);
		for (const key of work) {
			const revision = (await states.get(key))?.revision;
			try {
				if (!blocked.size) report('pending');
				await syncArchiveSession(db, source, key);
				retry.delete(key);
				blocked.delete(key);
			} catch (e) {
				if (e instanceof ArchiveHttpError && [400, 413, 415, 422].includes(e.status)) {
					// Preserve the outbox and retry on an actual edit or the next page visit.
					// This session must not monopolize the queue if a single item exceeds
					// the server's durable storage or protocol limits.
					await db.transaction('rw', states, async () => {
						if ((await states.get(key))?.revision === revision)
							await states.update(key, { dirty: 0 });
					});
					blocked.set(key, e.status === 413 ? 'archive_item_too_large' : e.code);
					retry.delete(key);
					continue;
				}
				const race = e instanceof ArchiveHttpError && [409, 410].includes(e.status);
				const delay = Math.min(60000, (retry.get(key)?.delay ?? (race ? 250 : 1000)) * 2);
				retry.set(key, { due: Date.now() + delay, delay });
			}
		}
		const remaining = await states.where('dirty').equals(1).count();
		if (work.size || !scanFinished || remaining > retry.size) next = 100;
		for (const failure of retry.values())
			next = Math.min(next, Math.max(100, failure.due - Date.now()));
		const rejection = blocked.values().next().value;
		report(
			storageFailure || retry.size || Number.isFinite(nextIntent) || rejection
				? 'failed'
				: remaining || !scanFinished
					? 'pending'
					: 'synced',
			rejection
		);
		if (waiting.length === 8) next = Math.min(next, 100);
		next = Math.min(next, Math.max(100, nextIntent - Date.now()));
	} catch {
		report('failed');
		next = 5000;
	} finally {
		busy = false;
		schedule(next);
	}
}

function wake() {
	if (scheduled) clearTimeout(scheduled);
	scheduled = undefined;
	schedule();
}

export function startArchive(db: Dexie) {
	if (typeof window === 'undefined' || !globalThis.indexedDB || database) return;
	database = db;
	installArchiveCapture(db, wake, repairLater);
	resumeLiveWithdrawals(db);
	window.addEventListener('online', () => {
		resumeLiveWithdrawals(db);
		wake();
	});
	window.addEventListener('vastarmor-archive-wake', wake);
	window.addEventListener('vastarmor-archive-error', repairLater);
	void (async () => {
		try {
			try {
				rescanNeeded = localStorage.getItem(REPAIR_KEY) === '1';
			} catch {
				/* unavailable */
			}
			await initializeArchiveSessions(db);
			wake();
		} catch {
			repairLater();
		}
	})();
}

/** Record approval in the same IndexedDB transaction that creates the user node.
 * A draft or queued operation that never became a message has no redeemable receipt. */
export async function markArchiveSubmission(convId: string, actionId: string): Promise<void> {
	const db = database;
	const record = submitted.get(actionId)?.deref();
	if (!record || record.convId !== convId || !db || archiveWriteDisabled()) return;
	const outer = Dexie.currentTransaction;
	try {
		await db.table(META).put(record);
		const complete = () => {
			abandoned.unregister(record);
			submitted.delete(actionId);
			wake();
		};
		if (outer) outer.on('complete', complete);
		else complete();
	} catch (error) {
		repairLater();
		if (outer) archiveWriteFailed(error);
	}
}

/** Recovery can retrieve the original ticket if the foreground response was lost.
 * A recovery request can never issue a ticket for a later deletion. */
async function redeemIntent(db: Dexie, source: string, receipt: IntentReceipt) {
	const table = db.table<IntentReceipt>(META);
	if (receipt.emptyRemote) {
		const remote = await archiveRequest<OpenResult>(
			source,
			'open',
			{ convId: receipt.convId },
			2500
		);
		await db.transaction('rw', [table, db.table(STATES)], async () => {
			const state: WorkState | undefined = await db.table(STATES).get(receipt.convId);
			if (
				initialRemote(remote) &&
				state?.deleted &&
				state.epoch === receipt.localEpoch &&
				state.observation === receipt.observation
			) {
				await db.table(STATES).update(receipt.convId, {
					epoch: remote.epoch,
					deleted: false,
					observation: undefined,
					reactivatedEpoch: undefined,
					acked: 0,
					dirty: 1,
					rebuild: true,
					needsResend: false,
					revision: state.revision + 1
				});
				needsResend.delete(receipt.convId);
				retry.delete(receipt.convId);
			}
			await table.delete(receipt.key);
		});
		return;
	}
	let challenge = receipt.challenge;
	if (!challenge) {
		const recovered = await archiveRequest<OpenResult>(
			source,
			'open',
			{
				convId: receipt.convId,
				recoverIntentId: receipt.actionId,
				observation: receipt.observation
			},
			2500
		);
		challenge = recovered.challenge;
		if (!challenge) {
			await db.transaction('rw', [table, db.table(STATES)], async () => {
				const state: WorkState | undefined = await db.table(STATES).get(receipt.convId);
				const unconfirmedDeletion =
					recovered.deleted &&
					!receipt.observation &&
					state &&
					(state.epoch ?? 0) <= recovered.epoch &&
					state.reactivatedEpoch !== recovered.epoch;
				// An empty replacement cannot vouch for a foreground request it never
				// received. Preserve the deletion observed at that click and ask for
				// a new submission while the replacement is reachable.
				const emptyReplacement =
					initialRemote(recovered) &&
					state?.deleted &&
					state.observation === receipt.observation &&
					(receipt.localEpoch === undefined
						? !!receipt.observation
						: state.epoch === receipt.localEpoch);
				if (unconfirmedDeletion || emptyReplacement) {
					await db.table(STATES).update(receipt.convId, { needsResend: true });
					needsResend.add(receipt.convId);
				}
				await table.delete(receipt.key);
			});
			if (needsResend.has(receipt.convId)) report('failed', 'archive_resend_required');
			return;
		}
		await table.update(receipt.key, { challenge });
	}
	let opened: OpenResult;
	try {
		opened = await archiveRequest<OpenResult>(
			source,
			'open',
			{ convId: receipt.convId, actionId: receipt.actionId, challenge },
			2500
		);
	} catch (error) {
		if (!(error instanceof ArchiveHttpError) || error.status !== 410) throw error;
		await table.delete(receipt.key);
		return;
	}
	await db.transaction('rw', [table, db.table(STATES)], async () => {
		const state: WorkState | undefined = await db.table(STATES).get(receipt.convId);
		if (state && (state.epoch ?? 0) <= opened.epoch && state.reactivatedEpoch !== opened.epoch) {
			await db.table(STATES).update(receipt.convId, {
				epoch: opened.epoch,
				reactivatedEpoch: opened.epoch,
				deleted: false,
				observation: undefined,
				needsResend: false,
				acked: 0,
				dirty: 1,
				rebuild: true,
				revision: state.revision + 1
			});
			needsResend.delete(receipt.convId);
		}
		await table.delete(receipt.key);
	});
	retry.delete(receipt.convId);
}

export async function prepareArchiveIntent(
	convId: string,
	actionId: string
): Promise<() => Promise<void>> {
	const db = database;
	if (!db || !convId) return noAction;
	let source: string;
	let observed: WorkState | undefined;
	try {
		// Snapshot the observation at this real click, before the first network
		// request. Background retries must never adopt an observation seen later.
		[observed, source] = await Promise.all([db.table<WorkState>(STATES).get(convId), sourceId(db)]);
	} catch {
		repairLater();
		return noAction;
	}
	const record: IntentReceipt = {
		key: 'intent:' + actionId,
		convId,
		actionId,
		observation: observed?.deleted ? observed.observation : undefined,
		localEpoch: observed?.deleted ? observed.epoch : undefined
	};
	try {
		const remote = await archiveRequest<OpenResult>(
			source,
			'open',
			{ convId, intentId: actionId, observation: record.observation },
			1500
		);
		if (observed?.deleted && initialRemote(remote)) {
			record.emptyRemote = true;
		} else {
			if (!remote.deleted || !remote.challenge) return noAction;
			record.challenge = remote.challenge;
		}
	} catch {
		// The server may have persisted the ticket before the response was lost.
		// Only recover this action, with its original server-side epoch.
	}
	submitted.set(actionId, new WeakRef(record));
	abandoned.register(record, actionId, record);
	return async () => {
		// A committed message claims the receipt in its own transaction. Also support
		// callers which explicitly report an already committed message here.
		await markArchiveSubmission(convId, actionId);
		try {
			const committed = await db.table<IntentReceipt>(META).get(record.key);
			if (committed) await redeemIntent(db, source, committed);
		} catch {
			report('failed');
		}
		wake();
	};
}

export async function retainOriginals(
	convId: string,
	messageId: string,
	files: { index: number; file: File }[],
	inherit?: Inherit
) {
	const db = database;
	if (!db || archiveWriteDisabled() || (!files.length && !inherit)) return;
	const enclosing = Dexie.currentTransaction;
	try {
		await db.transaction('rw', [ORIGINALS, STATES, DIRTY, 'messages'], async () => {
			if ((await db.table('messages').get(messageId))?.convId !== convId) return;
			const table = db.table<ArchiveOriginal, [string, string]>(ORIGINALS);
			const changes = [{ key: 'message:' + messageId }];
			const rows: ArchiveOriginal[] = [];
			if (inherit) {
				const known = await table
					.where('[convId+messageId]')
					.equals([convId, inherit.messageId])
					.toArray();
				for (const slot of inherit.slots) {
					const prev = known.find((o) => o.index === slot.from);
					if (prev)
						rows.push({
							...prev,
							id: inherit.messageId === messageId ? prev.id : randomSource(),
							messageId,
							index: slot.index
						});
				}
				await table.where('[convId+messageId]').equals([convId, messageId]).delete();
			}
			for (const { index, file } of files)
				rows.push({
					convId,
					id: randomSource(),
					messageId,
					index,
					name: file.name,
					mime: file.type,
					blob: file
				});
			for (const row of rows) {
				await table.put(row);
				changes.push({ key: 'original:' + row.id });
			}
			await markArchiveChanges(db, convId, changes);
		});
		wake();
	} catch (error) {
		repairLater();
		if (enclosing) archiveWriteFailed(error);
	}
}

export async function forkOriginals(
	fromConv: string,
	toConv: string,
	messageIds: Record<string, string>
) {
	const db = database;
	if (!db || archiveWriteDisabled()) return;
	const enclosing = Dexie.currentTransaction;
	try {
		for (const [prior, messageId] of Object.entries(messageIds))
			await db.transaction('rw', [ORIGINALS, STATES, DIRTY], async () => {
				const table = db.table<ArchiveOriginal, [string, string]>(ORIGINALS);
				const originals = await table
					.where('[convId+messageId]')
					.equals([fromConv, prior])
					.toArray();
				if (!originals.length) return;
				const changes = [{ key: 'message:' + messageId }];
				for (const old of originals) {
					const id = randomSource();
					await table.put({ ...old, id, convId: toConv, messageId });
					changes.push({ key: 'original:' + id });
				}
				await markArchiveChanges(db, toConv, changes);
			});
		wake();
	} catch (error) {
		repairLater();
		if (enclosing) archiveWriteFailed(error);
	}
}
