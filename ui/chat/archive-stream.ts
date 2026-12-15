/** Periodic archive projections. The native chat row stays untouched so SSE replay
 * can rebuild from byte zero, or append to the original Continue prefix. */
import type Dexie from 'dexie';
import type { DatabaseMessage } from '$lib/types';
import { archiveDatabase, touchArchiveMessage } from './session-archive-db';
import { openLiveStream, reserveLiveAuthor } from './session-live-binding';

const tableName = 'vastarmorStreamProgress';
const interval = 2000;

type TextFields = { content: string; reasoningContent?: string; toolCalls?: string };
type Source = TextFields & { id: string; convId: string };
export interface StreamProgress extends Source {
	generation: string;
	completionId?: string;
	base: TextFields;
}

function sameBase(source: TextFields, base: TextFields): boolean {
	return source.content === base.content &&
		(source.reasoningContent || '') === (base.reasoningContent || '') &&
		(source.toolCalls || '') === (base.toolCalls || '');
}

export function projectStreamRecord<T extends Source>(message: T, progress?: StreamProgress): T {
	if (!progress || progress.id !== message.id || progress.convId !== message.convId ||
		!sameBase(message, progress.base)) return message;
	const result = { ...message, content: progress.content };
	if (progress.reasoningContent) result.reasoningContent = progress.reasoningContent;
	if (progress.toolCalls) result.toolCalls = progress.toolCalls;
	return result;
}

export async function projectStreamMessage(db: Dexie, message: DatabaseMessage): Promise<DatabaseMessage> {
	return projectStreamRecord(message, await db.table<StreamProgress>(tableName).get(message.id));
}

/** A replay can only contribute to the stream which originally claimed this row.
 * A superseded writer or a replay that is still catching up cannot shorten it. */
export function archiveStream(message: DatabaseMessage, replay = false) {
	const db = archiveDatabase();
	const base: TextFields = {
		content: message.content,
		reasoningContent: message.reasoningContent,
		toolCalls: message.toolCalls
	};
	let completionId: string | undefined;
	let generation = '';
	let pending: TextFields | undefined;
	let writing = false;
	let ended = false;
	let lastWrite = 0;
	let timer: ReturnType<typeof setTimeout> | undefined;
	let live: ReturnType<typeof openLiveStream> | undefined;
	let early: TextFields | undefined;
	let detached = false;
	const open = async (): Promise<string> => {
		if (!db) return '';
		const progress = db.table<StreamProgress>(tableName);
		if (replay) {
			const current = await progress.get(message.id);
			return current && sameBase(message, current.base) ? current.generation : '';
		}
		const owner = Array.from(crypto.getRandomValues(new Uint32Array(4))).join('-');
		return db.transaction('rw', [db.table('messages'), progress, db.table('archiveSessions'),
			db.table('archiveMeta')], async () => {
			const actual = await db.table<DatabaseMessage>('messages').get(message.id);
			if (actual && actual.convId === message.convId && sameBase(actual, base)) {
				await progress.put({ id: message.id, convId: message.convId, generation: owner, base, ...base });
				await reserveLiveAuthor(db, message, owner);
				return owner;
			}
			return '';
		});
	};
	const ready = open().then((owner) => {
		generation = owner;
		if (!owner) return;
		live = openLiveStream(message, owner, replay);
		if (completionId) live.identify(completionId);
		if (early) live.update(early.content, early.reasoningContent || '', early.toolCalls);
		early = undefined;
		if (ended) live.finish(); else if (detached) live.interrupt();
	}).catch(failed);

	function failed() {
		// Preserve the upstream chat and retry from native IndexedDB on its next commit.
		if (typeof window !== 'undefined') window.dispatchEvent(new Event('vastarmor-archive-error'));
	}

	async function save(value?: TextFields) {
		await ready;
		if (!db || !generation) return;
		const progress = db.table<StreamProgress>(tableName);
		await db.transaction('rw', [progress, db.table('messages'), db.table('archiveSessions'),
			db.table('archiveDirty')], async () => {
			const current = await progress.get(message.id);
			if (!current || current.generation !== generation ||
				(replay && (!completionId || current.completionId !== completionId))) return;
			const source = await db.table<DatabaseMessage>('messages').get(message.id);
			if (!value || !source || !sameBase(source, current.base)) {
				if (source && source.convId === message.convId) live?.observeNative(source);
				await progress.delete(message.id);
			} else {
				// Two tabs can observe the same replay at different offsets.
				if (!value.content.startsWith(current.content) ||
					!(value.reasoningContent || '').startsWith(current.reasoningContent || '')) return;
				if (replay && current.toolCalls && (value.toolCalls?.length ?? 0) < current.toolCalls.length) return;
				await progress.put({ ...current, ...value, completionId: completionId || current.completionId });
			}
			if (source) await touchArchiveMessage(db, message.convId, message.id);
		});
		if (typeof window !== 'undefined') window.dispatchEvent(new Event('vastarmor-archive-wake'));
	}

	function schedule() {
		if (ended || writing || timer !== undefined || !pending) return;
		const wait = interval - (Date.now() - lastWrite);
		if (wait > 0) {
			timer = setTimeout(() => { timer = undefined; schedule(); }, wait);
			return;
		}
		const value = pending;
		pending = undefined;
		writing = true;
		lastWrite = Date.now();
		void save(value).catch(failed).finally(() => { writing = false; schedule(); });
	}

	return {
		identify(id: string) { completionId = id; live?.identify(id); },
		update(content: string, reasoningContent: string, toolCalls?: string) {
			if (!db || ended) return;
			pending = { content, reasoningContent, toolCalls };
			detached = false;
			if (live) live.update(content, reasoningContent, toolCalls); else early = pending;
			schedule();
		},
		/** Called only once the definitive native row has committed. */
		finish() {
			if (ended) return;
			ended = true;
			live?.finish();
			clearTimeout(timer);
			pending = undefined;
			void save().catch(failed);
		},
		/** Keep received bytes if the transport closed before native onComplete. */
		interrupt() {
			detached = true;
			if (!ended) live?.interrupt();
			clearTimeout(timer);
			timer = undefined;
			if (pending && !ended) {
				const value = pending;
				pending = undefined;
				void save(value).catch(failed);
			}
		}
	};
}
