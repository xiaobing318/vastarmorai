import type { DatabaseMessageExtra } from '$lib/types';
import { markArchiveSubmission, prepareArchiveIntent, retainOriginals } from '$lib/services/session-archive';

// A draft's source File travels with its converted extra, but is deliberately
// absent from JSON, IndexedDB's structured clone and the model request.
const upload = Symbol('original uploaded file');
type DraftExtra = DatabaseMessageExtra & { [upload]?: File };
type Slots = { messageId: string; slots: { from: number; index: number }[] };
type Intent = { id: string; convId: string; ready: Promise<() => Promise<void>> };
const submissions = new WeakMap<DatabaseMessageExtra[], Intent>();
const inherited = new WeakMap<DatabaseMessageExtra[], Slots>();

export function rememberUploadedFile(extra: DatabaseMessageExtra, file: File): void {
	Object.defineProperty(extra, upload, { value: file, configurable: true });
}

/** Preserve the browser-only bindings when the pending-message editor snapshots a draft. */
export function copyDraftBindings(
	source: DatabaseMessageExtra[], copy: DatabaseMessageExtra[]
): void {
	source.forEach((extra: DraftExtra, index) => {
		if (extra[upload] && copy[index]) rememberUploadedFile(copy[index], extra[upload]);
	});
}

export function copySubmission(source: DatabaseMessageExtra[], copy: DatabaseMessageExtra[]): void {
	const intent = submissions.get(source);
	if (intent) {
		submissions.delete(source);
		submissions.set(copy, intent);
	}
}

export function beginArchiveSubmission(convId: string | undefined): (extras: DatabaseMessageExtra[]) => void {
	if (!convId) return () => {};
	const bytes = crypto.getRandomValues(new Uint8Array(16));
	const id = Array.from(bytes, byte => byte.toString(16).padStart(2, '0')).join('');
	const intent = { id, convId, ready: prepareArchiveIntent(convId, id) };
	return extras => { submissions.set(extras, intent); };
}

/** Editing may drop/reorder old extras and add two uploads with identical names. */
export function rememberEditedSlots(
	result: DatabaseMessageExtra[], messageId: string, previous: DatabaseMessageExtra[],
	retained: DatabaseMessageExtra[]
): void {
	const slots: Slots['slots'] = [];
	const positions = new Map(previous.map((extra, index) => [extra, index]));
	retained.forEach((extra, index) => {
		const from = positions.get(extra);
		if (from !== undefined) slots.push({ from, index });
	});
	inherited.set(result, { messageId, slots });
}

export type OriginalBinding = {
	extras?: DatabaseMessageExtra[];
	previous?: { id: string; extra?: DatabaseMessageExtra[] };
};

function submitted(extras: DatabaseMessageExtra[] | undefined, convId: string) {
	const intent = extras && submissions.get(extras);
	return intent?.convId === convId ? intent : undefined;
}

export async function waitForArchiveProbe(extras: DatabaseMessageExtra[] | undefined, convId: string) {
	await submitted(extras, convId)?.ready;
}

export function hasArchiveBinding({ extras, previous }: OriginalBinding, convId: string): boolean {
	if (submitted(extras, convId) || (extras && inherited.has(extras))) return true;
	if (!extras && previous?.extra?.length) return true;
	return !!extras?.some((extra: DraftExtra) => extra[upload]);
}

export async function commitArchiveBinding(
	convId: string, messageId: string, extras: DatabaseMessageExtra[] | undefined,
	previous?: { id: string; extra?: DatabaseMessageExtra[] }
): Promise<void> {
	const source = extras ?? previous?.extra ?? [];
	const intent = submitted(extras, convId);
	if (intent) await markArchiveSubmission(convId, intent.id);
	const files: { index: number; file: File }[] = [];
	source.forEach((extra: DraftExtra, index) => {
		const file = extra[upload];
		if (file) files.push({ index, file });
	});
	const slots = inherited.get(source) ?? (previous && extras === undefined ? {
		messageId: previous.id,
		slots: source.map((_, index) => ({ from: index, index }))
	} : undefined);
	if (files.length || slots) await retainOriginals(convId, messageId, files, slots);
}

/** Only a UI send can redeem its probe; queues/replays cannot open a new challenge. */
export async function completeArchiveSubmission(extras: DatabaseMessageExtra[] | undefined, convId: string): Promise<void> {
	const intent = submitted(extras, convId);
	if (!extras || !intent) return;
	submissions.delete(extras);
	await (await intent.ready)();
}
