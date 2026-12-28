/** Opaque handles are deliberately outside the conversation, attachment and archive schemas. */
import Dexie, { liveQuery } from 'dexie';
import type { DatabaseMessage } from '$lib/types/database';
import type { PreviewItem } from './material-previews';
import { archiveDigest, jsonBlob, randomSource } from './session-archive-wire';

type ToolBinding = { id: string; call: string; items: PreviewItem[] };
type Binding = {
	answer: string;
	convId: string;
	members: string[];
	calls: ToolBinding[];
	digest: string;
	generation: string;
};

const history = new Dexie('VastarmorAI.materials');
history.version(1).stores({ bindings: 'answer,convId,*members' });
const bindings = history.table<Binding, string>('bindings');

// Cross-database writes cannot share a transaction. Compare the unique publication
// generation inside the delete transaction so a newer binding always survives.
async function discard(stale: Binding[]) {
	if (!stale.length) return;
	const versions = new Map(stale.map(row => [row.answer, row.generation]));
	await bindings.where('answer').anyOf([...versions.keys()])
		.filter(row => versions.get(row.answer) === row.generation).delete();
}

/** Repair missed deletion notifications without loading attachments or blocking startup. */
export async function pruneMaterials(db: Dexie) {
	const batchSize = 32;
	const last = (await bindings.orderBy('answer').last())?.answer;
	if (!last) return;
	let cursor = '';
	while (cursor < last) {
		const page = await bindings.where('answer').between(cursor, last, false, true).limit(batchSize).toArray();
		if (!page.length) return;
		cursor = page[page.length - 1].answer;
		const conversations = db.table('conversations');
		const messages = db.table('messages');
		const stale = await db.transaction('r', conversations, messages, async () => {
			const owners = new Set(await conversations.where('id').anyOf(page.map(row => row.convId)).primaryKeys());
			const members = new Set(await messages.where('id').anyOf(page.flatMap(row => row.members)).primaryKeys());
			return page.filter(row => !owners.has(row.convId) || row.members.some(id => !members.has(id)));
		});
		await discard(stale);
		await new Promise(resolve => setTimeout(resolve, 0));
	}
}

// Check committed rows, including sibling tools that may be absent from the displayed
// leaf path. Edits to a question, tool result or answer invalidate the association.
// Later replies change children and timings, neither is part of the evidence.
async function witness(db: Dexie, entry: Binding, content: string) {
	const rows = await db.table<DatabaseMessage>('messages').bulkGet(entry.members);
	if (rows.some(row => !row || row.convId !== entry.convId)) return;
	const answer = rows.at(-1);
	if (answer?.id !== entry.answer || answer?.role !== 'assistant' || answer.content !== content ||
		rows[1]?.role !== 'assistant' || rows[1].parent !== rows[0]?.id) return;
	let parent = rows[1].id;
	let last = parent;
	let index = 0;
	for (const row of rows.slice(2, -1)) {
		if (row?.role === 'assistant') {
			if (last === parent || row.parent !== last) return;
			parent = row.id;
		} else {
			const tool = entry.calls[index++];
			if (!row || row.role !== 'tool' || row.parent !== parent ||
				tool?.id !== row.id || tool.call !== row.toolCallId) return;
		}
		last = row.id;
	}
	if (index !== entry.calls.length || last === parent || answer.parent !== last) return;
	return archiveDigest(jsonBlob([entry.convId, entry.calls, rows.map(row => [
		row?.id, row?.parent, row?.role, row?.timestamp, row?.content, row?.reasoningContent, row?.toolCalls, row?.toolCallId
	])]));
}

export class PreviewTurn {
	private calls: ToolBinding[] = [];
	private path: string[] = [];
	private restricted = false;

	assistant(id: string) {
		this.path.push(id);
	}

	add(id: string, call: string, items?: PreviewItem[] | null) {
		if (items === null) this.restricted = true;
		if (id && call) {
			this.path.push(id);
			this.calls.push({ id, call, items: (items ?? []).map(({ server, ref }) => ({ server, ref })) });
		}
	}

	async publish(db: Dexie, first: DatabaseMessage, answer: string, content: string) {
		if (this.restricted || !this.calls.some(c => c.items.length) || !content.trim() || !first.parent) return;
		const entry: Binding = {
			answer, convId: first.convId, calls: this.calls, digest: '', generation: randomSource(),
			members: [first.parent, first.id, ...this.path]
		};
		if (entry.members.at(-1) !== answer) entry.members.push(answer);
		const digest = await witness(db, entry, content);
		if (!digest) return;
		entry.digest = digest;
		await bindings.put(entry);
		// A deletion can commit between the check above and the independent write.
		if (await witness(db, entry, content) !== digest) await discard([entry]);
	}
}

export function observeMaterials(db: Dexie,
	first: Pick<DatabaseMessage, 'id' | 'parent' | 'convId'>,
	final: Pick<DatabaseMessage, 'id' | 'convId' | 'content'>,
	display: (items: PreviewItem[]) => void) {
	const { convId, id: answer, content } = final;
	const subscription = liveQuery(async () => {
		const entry = await bindings.get(answer);
		if (!entry || entry.convId !== convId || entry.members[1] !== first.id ||
			entry.members[0] !== first.parent || first.convId !== convId ||
			!entry.digest || await witness(db, entry, content) !== entry.digest) return [];
		const items = new Map<string, PreviewItem>();
		for (const { items: candidates } of entry.calls) {
			for (const { server, ref } of candidates) items.set(server + ':' + ref, { server, ref });
		}
		return [...items.values()];
	}).subscribe({ next: display, error: () => display([]) });
	return () => subscription.unsubscribe();
}

export async function removeMaterials(index: 'convId' | 'members', ids: string[]) {
	if (ids.length) await bindings.where(index).anyOf(ids).delete();
}
