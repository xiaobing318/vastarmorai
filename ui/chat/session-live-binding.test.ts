import { createHash } from 'node:crypto';
import { beforeEach, expect, it, vi } from 'vitest';
import type { DatabaseMessage } from '$lib/types/database';
import type { LiveContext } from '$lib/services/session-live';
import { exportedMessage } from '$lib/services/session-archive-wire';

const live = vi.hoisted(() => ({
	writer: vi.fn((_row: DatabaseMessage, _generation: number, _context: () => Promise<LiveContext>,
		_current?: boolean, _replay?: boolean, _onClose?: (confirmed?: boolean) => void, _published?: (sha: string, epoch: number) => void) => ({
		update: vi.fn((_content: string, _reasoning: string, _tools?: string) => {}),
		finish: vi.fn((_sha: string) => {}), interrupt: vi.fn(), stop: vi.fn(), resumeReplay: vi.fn()
	})),
	remove: vi.fn(async (_convId: string, _messageId: string, _generation: number, _scope: () => Promise<unknown>) => true)
}));
vi.mock('$lib/services/session-live', () => ({ liveWriter: live.writer, removeLiveNode: live.remove }));

const storage = vi.hoisted(() => {
	const stores = new Map<string, Map<string, Record<string, unknown>>>();
	let tail = Promise.resolve<unknown>(undefined);
	const db = {
		table(name: string) {
			let store = stores.get(name);
			if (!store) stores.set(name, store = new Map());
			const rows = store;
			function put(row: Record<string, unknown>) {
				const key = row.key ?? row.id ?? row.convId;
				if (typeof key !== 'string') throw Error('Missing key for ' + name);
				rows.set(key, structuredClone(row));
				return Promise.resolve(key);
			}
			return {
				get: (id: string) => Promise.resolve(structuredClone(rows.get(id))),
				put, add: put,
				delete: (id: string) => Promise.resolve(rows.delete(id)),
				where(key: string) {
					if (name !== 'archiveMeta' || key !== 'key') throw Error('Unexpected index ' + name + '.' + key);
					return {
						between(lower: string, upper: string, includeLower = true, includeUpper = false) {
							return { toArray: async () => [...rows.entries()]
								.filter(([id]) => (id > lower || (includeLower && id === lower)) &&
									(id < upper || (includeUpper && id === upper)))
								.map(([, row]) => structuredClone(row)) };
						}
					};
				}
			};
		},
		transaction<T>(...args: unknown[]) {
			const action = args.at(-1) as () => Promise<T>;
			const next = tail.then(action);
			tail = next.catch(() => {});
			return next;
		}
	};
	return { db, stores };
});
vi.mock('$lib/services/session-archive-db', () => ({
	archiveDatabase: () => storage.db,
	touchArchiveMessage: async () => {}
}));

function message(id: string, content: string, role = 'assistant'): DatabaseMessage {
	return {
		id, content, role, type: 'text', timestamp: 100, convId: 'chat', parent: null,
		children: [], toolCalls: ''
	} as DatabaseMessage;
}

function exactSHA(row: DatabaseMessage) {
	return createHash('sha256').update(JSON.stringify(exportedMessage(row))).digest('hex');
}

function persist(row: DatabaseMessage) {
	return storage.db.table('messages').put({ ...row });
}

async function reserveAuthor(row: DatabaseMessage, progress: { generation: string; completionId: string; content: string }) {
	const { reserveLiveAuthor } = await import('$lib/services/session-live-binding');
	const db = storage.db;
	await db.transaction('rw', ['archiveMeta', 'archiveSessions', 'messages', 'vastarmorStreamProgress'], async () => {
		await db.table('vastarmorStreamProgress').put({
			id: row.id, convId: row.convId, base: { content: row.content }, ...progress
		});
		await reserveLiveAuthor(db as unknown as Parameters<typeof reserveLiveAuthor>[0], row, progress.generation);
	});
}

beforeEach(async () => {
	vi.resetModules();
	vi.clearAllMocks();
	storage.stores.clear();
	await storage.db.table('archiveMeta').put({ key: 'source', value: 'ad'.repeat(32) });
	await storage.db.table('archiveSessions').put({ convId: 'chat', epoch: 1, revision: 5, acked: 4 });
	await storage.db.table('conversations').put({ id: 'chat', name: 'Conversation' });
});

it('publishes the saved row and hands off only the exact archived JSON bytes', async () => {
	const binding = await import('$lib/services/session-live-binding');
	const row = message('tool-result', 'saved 🌱e\u0301', 'tool');
	await persist(row);
	binding.publishLiveMessage(row);
	await vi.waitFor(() => expect(live.writer).toHaveBeenCalledTimes(1));
	const sender = live.writer.mock.results[0].value;
	await vi.waitFor(() => expect(sender.finish).toHaveBeenCalledWith(exactSHA(row)));
	// Creating the next assistant node changes the parent's actual archive JSON.
	const linked = { ...row, children: ['next'] };
	await persist(linked);
	const updatedSha = exactSHA(linked);
	binding.acceptLiveCommit(row.convId, 1, [{ key: 'message:' + row.id, sha256: updatedSha }]);
	await vi.waitFor(() => expect(live.writer.mock.results.at(-1)!.value.finish).toHaveBeenCalledWith(updatedSha));
	expect(live.writer.mock.calls.at(-1)![1]).toBeGreaterThan(live.writer.mock.calls[0][1]);
});

it('uses the committed digest from a later heartbeat when the original commit response was lost', async () => {
	const binding = await import('$lib/services/session-live-binding');
	const row = message('tool', 'stable result', 'tool');
	await persist(row);
	binding.publishLiveMessage(row);
	await vi.waitFor(() => expect(live.writer.mock.results[0]?.value.finish).toHaveBeenCalledWith(exactSHA(row)));
	const notify = live.writer.mock.calls[0][6]!;
	const linked = { ...row, children: ['later'] };
	await persist(linked);
	notify(exactSHA(linked), 2);
	await new Promise(resolve => setTimeout(resolve, 0));
	expect(live.writer).toHaveBeenCalledOnce();
	notify(exactSHA(linked), 1);
	await vi.waitFor(() => expect(live.writer.mock.results.at(-1)!.value.finish).toHaveBeenCalledWith(exactSHA(linked)));
	expect(live.writer.mock.calls.at(-1)![1]).toBeGreaterThan(live.writer.mock.calls[0][1]);
});

it('recovers only the exact leased final after the committing tab loses all in-memory bindings', async () => {
	const firstTab = await import('$lib/services/session-live-binding');
	const done = message('finished-in-old-tab', 'published final');
	const active = message('active', 'native prefix');
	const mismatch = message('different-digest', 'third answer');
	const history = message('no-live-lease', 'ordinary historical message');
	for (const row of [done, active, mismatch, history]) await persist(row);
	firstTab.publishLiveMessage(done);
	firstTab.publishLiveMessage(mismatch);
	await reserveAuthor(active, { generation: 'still-generating', completionId: 'active-pipe', content: active.content });
	const renderer = firstTab.openLiveStream(active, 'still-generating');
	renderer.identify('active-pipe');
	renderer.update(active.content, '');
	await vi.waitFor(() => expect(live.writer).toHaveBeenCalledTimes(3));
	const previousGeneration = live.writer.mock.calls.find(([row]) => row.id === done.id)![1];

	// The new tab has the same IndexedDB and no access to the old tab's senders.
	vi.resetModules();
	live.writer.mockClear();
	const secondTab = await import('$lib/services/session-live-binding');
	const linked = { ...done, children: ['next'] };
	await persist(linked);
	secondTab.acceptLiveCommit(done.convId, 1, [
		{ key: 'message:' + done.id, sha256: exactSHA(linked) },
		{ key: 'message:' + active.id, sha256: exactSHA(active) },
		{ key: 'message:' + mismatch.id, sha256: exactSHA(done) },
		{ key: 'message:' + history.id, sha256: exactSHA(history) }
	]);
	await vi.waitFor(() => expect(live.writer.mock.results[0]?.value.finish).toHaveBeenCalledWith(exactSHA(linked)));
	expect(live.writer.mock.calls.map(([row]) => row.id)).toEqual([done.id]);
	expect(live.writer.mock.calls[0][1]).toBeGreaterThan(previousGeneration);
});

it('links parallel live results to their own parent call even when a sibling reuses the call ID', async () => {
	const binding = await import('$lib/services/session-live-binding');
	const calls = (...ids: string[]) => JSON.stringify(ids.map(id => ({ id, type: 'function' })));
	const first = { ...message('answer-one', ''), toolCalls: calls('shared', 'other') };
	const second = { ...message('answer-two', ''), toolCalls: calls('other', 'shared') };
	await persist(first);
	await persist(second);
	const rows = [
		{ ...message('one-result', 'a', 'tool'), parent: first.id, toolCallId: 'shared' },
		{ ...message('parallel-result', 'b', 'tool'), parent: first.id, toolCallId: 'other' },
		{ ...message('two-result', 'c', 'tool'), parent: second.id, toolCallId: 'shared' }
	];
	for (const row of rows) {
		await persist(row);
		binding.publishLiveMessage(row);
	}
	await vi.waitFor(() => expect(live.writer).toHaveBeenCalledTimes(rows.length));
	for (const [row, , context] of live.writer.mock.calls) {
		expect(await context()).toMatchObject({
			toolOwner: row.parent, toolCallIndex: row.id === 'one-result' ? 0 : 1
		});
	}
});

it('leaves the call ordinal unspecified if two calls in the same parent have the same ID', async () => {
	const binding = await import('$lib/services/session-live-binding');
	const parent = { ...message('ambiguous', ''), toolCalls: JSON.stringify([{ id: 'dup' }, { id: 'dup' }]) };
	const result = { ...message('ambiguous-result', 'tool text', 'tool'), parent: parent.id, toolCallId: 'dup' };
	await persist(parent);
	await persist(result);
	binding.publishLiveMessage(result);
	await vi.waitFor(() => expect(live.writer).toHaveBeenCalledOnce());
	const context = await live.writer.mock.calls[0][2]() as { toolOwner?: string; toolCallIndex?: number | null };
	expect(context.toolOwner).toBe(parent.id);
	expect(context.toolCallIndex ?? null).toBeNull();
});

it('does not start a producer for an unsaved message or a deleted archive', async () => {
	const binding = await import('$lib/services/session-live-binding');
	const question = message('question', 'send', 'user');
	binding.publishLiveMessage(question, true);
	await new Promise(resolve => setTimeout(resolve, 0));
	expect(live.writer).not.toHaveBeenCalled();
	await persist(question);
	await storage.db.table('archiveSessions').put({ convId: 'chat', epoch: 2, deleted: true });
	binding.publishLiveMessage(question, true);
	await new Promise(resolve => setTimeout(resolve, 0));
	expect(live.writer).not.toHaveBeenCalled();
});

it('fences the old generation when an unpublished final answer is edited in place', async () => {
	const binding = await import('$lib/services/session-live-binding');
	const answerA = message('answer', 'unpublished A');
	const answerB = { ...answerA, content: 'edited B' };
	await persist(answerA);
	binding.publishLiveMessage(answerA);
	await vi.waitFor(() => expect(live.writer).toHaveBeenCalledTimes(1));
	const old = live.writer.mock.results[0].value;
	await vi.waitFor(() => expect(old.finish).toHaveBeenCalledWith(exactSHA(answerA)));
	await persist(answerB);
	binding.publishLiveMessage(answerB);
	await vi.waitFor(() => expect(live.writer).toHaveBeenCalledTimes(2));
	const current = live.writer.mock.results[1].value;
	expect(live.writer.mock.calls[1][1]).toBeGreaterThan(live.writer.mock.calls[0][1]);
	expect(old.stop).toHaveBeenCalled();
	await vi.waitFor(() => expect(current.finish).toHaveBeenCalledWith(exactSHA(answerB)));
	binding.acceptLiveCommit('chat', 1, [{ key: 'message:answer', sha256: exactSHA(answerA) }]);
	await new Promise(resolve => setTimeout(resolve, 0));
	expect(current.finish).not.toHaveBeenCalledWith(exactSHA(answerA));
});

it('rechecks cached producer ownership after a gateway restart, same-ID edit and archive deletion', async () => {
	const binding = await import('$lib/services/session-live-binding');
	const a = message('stable-id', 'A');
	await persist(a);
	binding.publishLiveMessage(a);
	await vi.waitFor(() => expect(live.writer).toHaveBeenCalledTimes(1));
	const original = await live.writer.mock.calls[0][2]();
	expect(await original.stillOwner!()).toBe(true);

	const b = { ...a, content: 'B' };
	await persist(b);
	binding.publishLiveMessage(b);
	await vi.waitFor(() => expect(live.writer).toHaveBeenCalledTimes(2));
	const current = await live.writer.mock.calls[1][2]();
	expect(await original.stillOwner!()).toBe(false);
	expect(await current.stillOwner!()).toBe(true);

	// Deleting the archive keeps the WebUI's message and source in the browser.
	await storage.db.table('archiveSessions').put({ convId: 'chat', epoch: 2, deleted: true });
	expect(await storage.db.table('messages').get(b.id)).toEqual(b);
	expect(await current.stillOwner!()).toBe(false);
	expect(await original.stillOwner!()).toBe(false);
});

it('a replay from another completion cannot publish its bytes or finish the selected reply', async () => {
	const binding = await import('$lib/services/session-live-binding');
	const row = message('resume', 'continued prefix');
	await persist(row);
	await reserveAuthor(row, { generation: 'owner', completionId: 'correct', content: 'continued prefix known' });
	const owner = binding.openLiveStream(row, 'owner');
	owner.identify('correct');
	owner.update('continued prefix known', '');
	await vi.waitFor(() => expect(live.writer.mock.results[0]?.value.update)
		.toHaveBeenCalledWith('continued prefix known', '', undefined));
	const wrong = binding.openLiveStream(row, 'owner', true);
	wrong.identify('other');
	wrong.update('continued prefix WRONG', 'foreign reasoning');
	wrong.finish();
	await new Promise(resolve => setTimeout(resolve, 0));
	for (const { value } of live.writer.mock.results) {
		expect(value.update).not.toHaveBeenCalledWith('continued prefix WRONG', 'foreign reasoning', undefined);
		expect(value.finish).not.toHaveBeenCalled();
	}
});

it('continues a detached renderer on the same page when replay proves the completion', async () => {
	const binding = await import('$lib/services/session-live-binding');
	const row = message('reconnect', 'original prefix');
	await persist(row);
	await reserveAuthor(row, { generation: 'owner', completionId: 'same', content: 'original prefix known' });
	const owner = binding.openLiveStream(row, 'owner');
	owner.identify('same');
	owner.update('original prefix known', '');
	await vi.waitFor(() => expect(live.writer.mock.results[0]?.value.update).toHaveBeenCalled());
	owner.interrupt();
	const replay = binding.openLiveStream(row, 'owner', true);
	replay.identify('same');
	replay.update('original prefix known + new', 'replayed');
	await vi.waitFor(() => expect(live.writer.mock.results.at(-1)?.value.update)
		.toHaveBeenCalledWith('original prefix known + new', 'replayed', undefined));
	const reused = live.writer.mock.results[0].value;
	expect(reused.resumeReplay).toHaveBeenCalledOnce();
	expect(reused.resumeReplay.mock.invocationCallOrder[0]).toBeLessThan(reused.update.mock.invocationCallOrder.at(-1)!);
	expect(live.writer.mock.results.filter(({ value }) => !value.stop.mock.calls.length)).toHaveLength(1);
});

it('removes only confirmed missing live nodes using a newer generation and the original epoch', async () => {
	const binding = await import('$lib/services/session-live-binding');
	const row = message('transient', 'remove after the local delete commits');
	await persist(row);
	binding.publishLiveMessage(row);
	await vi.waitFor(() => expect(live.writer).toHaveBeenCalledOnce());
	const generation = live.writer.mock.calls[0][1];
	binding.removeLiveMessages('chat', ['transient']);
	await new Promise(resolve => setTimeout(resolve, 0));
	expect(live.remove).not.toHaveBeenCalled();
	await storage.db.table('messages').delete(row.id);
	binding.removeLiveMessages('missing-session', ['unknown']);
	binding.removeLiveMessages('chat', ['transient']);
	await vi.waitFor(() => expect(live.remove).toHaveBeenCalledOnce());
	const [convId, messageId, removeGeneration, context] = live.remove.mock.calls[0];
	expect([convId, messageId]).toEqual(['chat', 'transient']);
	expect(removeGeneration).toBeGreaterThan(generation);
	expect(await context()).toMatchObject({ source: 'ad'.repeat(32), epoch: 1 });
});

it('deleting a thousand historical messages without live leases allocates no generations or notifications', async () => {
	const binding = await import('$lib/services/session-live-binding');
	const ids = Array.from({ length: 1000 }, (_, i) => 'history-' + i);
	for (const id of ids) await persist(message(id, 'saved before upgrading'));
	for (const id of ids) await storage.db.table('messages').delete(id);
	const metaBefore = [...storage.stores.get('archiveMeta')!.entries()];
	binding.removeLiveMessages('chat', ids);
	await new Promise(resolve => setTimeout(resolve, 0));
	expect(live.remove).not.toHaveBeenCalled();
	expect([...storage.stores.get('archiveMeta')!.entries()]).toEqual(metaBefore);
});

it.each(['withdrawn', 'recreated'] as const)('another tab can acknowledge a durable withdrawal (%s)', async result => {
	const owner = await import('$lib/services/session-live-binding');
	const row = message('waiting-at-tool', 'known reply');
	await persist(row);
	owner.publishLiveMessage(row);
	await vi.waitFor(() => expect(live.writer).toHaveBeenCalledOnce());
	const [, oldGeneration, context] = live.writer.mock.calls[0];
	const scope = await context();
	const key = 'live-owner:' + JSON.stringify([row.convId, row.id]);
	const meta = storage.db.table('archiveMeta');
	vi.resetModules();
	const deleting = await import('$lib/services/session-live-binding');
	await storage.db.table('messages').delete(row.id);
	live.remove.mockResolvedValueOnce(false);
	deleting.removeLiveMessages(row.convId, [row.id]);
	await vi.waitFor(() => expect(live.remove).toHaveBeenCalledOnce());
	const generation = live.remove.mock.calls[0][2];
	expect(generation).toBeGreaterThan(oldGeneration);
	expect(await meta.get(key)).toMatchObject({ withdrawn: true, generation, epoch: 1 });

	// The deleting tab is gone. The surviving publisher must deliver the exact same
	// withdrawal on its next owner check, even when waiting for tools without new text.
	let acknowledge!: (delivered: boolean) => void;
	live.remove.mockImplementationOnce(() => new Promise(resolve => { acknowledge = resolve; }));
	const stillOwner = scope.stillOwner!();
	await vi.waitFor(() => expect(live.remove).toHaveBeenCalledTimes(2));
	const [convId, id, resent, recoveredScope] = live.remove.mock.calls[1];
	expect([convId, id, resent]).toEqual([row.convId, row.id, generation]);
	expect(await recoveredScope()).toMatchObject({ epoch: 1, source: 'ad'.repeat(32) });

	if (result === 'recreated') {
		await storage.db.table('archiveSessions').put({ convId: row.convId, epoch: 2, acked: 0 });
		const fresh = { ...row, content: 'new authorized submission' };
		await persist(fresh);
		deleting.publishLiveMessage(fresh);
		await vi.waitFor(() => expect(live.writer).toHaveBeenCalledTimes(2));
	}
	acknowledge(true);
	expect(await stillOwner).toBe(false);
	if (result === 'withdrawn') {
		await vi.waitFor(async () => expect(await meta.get(key)).toBeUndefined());
	} else {
		const [, next, freshContext] = live.writer.mock.calls[1];
		expect(next).toBeGreaterThan(generation);
		expect(await (await freshContext()).stillOwner!()).toBe(true);
		expect(await meta.get(key)).toMatchObject({ generation: next, epoch: 2 });
	}
	expect(await scope.stillOwner!()).toBe(false);
	expect(live.remove).toHaveBeenCalledTimes(2);
});

it('a fresh page with no writers recovers only outstanding withdrawals once', async () => {
	const original = await import('$lib/services/session-live-binding');
	const gone = message('unfinished-removal', 'former live row');
	const kept = message('unchanged', 'still being published');
	for (const row of [gone, kept]) {
		await persist(row);
		original.publishLiveMessage(row);
	}
	await vi.waitFor(() => expect(live.writer).toHaveBeenCalledTimes(2));
	await storage.db.table('messages').delete(gone.id);
	live.remove.mockResolvedValueOnce(false);
	original.removeLiveMessages(gone.convId, [gone.id]);
	await vi.waitFor(() => expect(live.remove).toHaveBeenCalledOnce());
	const [, , generation] = live.remove.mock.calls[0];
	const meta = storage.db.table('archiveMeta');
	const key = (id: string) => 'live-owner:' + JSON.stringify([gone.convId, id]);
	const ordinary = await meta.get(key(kept.id));
	expect(ordinary?.withdrawn).not.toBe(true);
	vi.resetModules();
	const fresh = await import('$lib/services/session-live-binding');
	const db = storage.db as unknown as Parameters<typeof fresh.resumeLiveWithdrawals>[0];
	fresh.resumeLiveWithdrawals(db);
	await vi.waitFor(async () => expect(await meta.get(key(gone.id))).toBeUndefined());
	fresh.resumeLiveWithdrawals(db);
	await new Promise(resolve => setTimeout(resolve, 0));
	expect(live.remove.mock.calls.map(([conv, id, gen]) => [conv, id, gen])).toEqual([
		[gone.convId, gone.id, generation], [gone.convId, gone.id, generation]
	]);
	expect(await meta.get(key(kept.id))).toEqual(ordinary);
	expect(live.writer).toHaveBeenCalledTimes(2);
});

it('whole-chat removal finds shared leases, retaining other conversations and surviving local rows', async () => {
	const oldTab = await import('$lib/services/session-live-binding');
	const rows = [message('gone', 'deleted'), message('keep', 'still in IndexedDB'),
		{ ...message('other-node', 'other chat'), convId: 'another-chat' }];
	await storage.db.table('archiveSessions').put({ convId: 'another-chat', epoch: 3, acked: 4 });
	for (const row of rows) {
		await persist(row);
		oldTab.publishLiveMessage(row);
	}
	await vi.waitFor(() => expect(live.writer).toHaveBeenCalledTimes(3));
	await storage.db.table('messages').delete('gone');
	// Another conversation can be deleting its own row concurrently.
	await storage.db.table('messages').delete('other-node');
	vi.resetModules();
	const deletingTab = await import('$lib/services/session-live-binding');
	deletingTab.removeLiveConversations(['chat']);
	await vi.waitFor(() => expect(live.remove.mock.calls.map(([conv, id]) => [conv, id])).toEqual([['chat', 'gone']]));
	deletingTab.removeLiveConversations(['another-chat']);
	await vi.waitFor(() => expect(live.remove.mock.calls.map(([conv, id]) => [conv, id])).toEqual([
		['chat', 'gone'], ['another-chat', 'other-node']
	]));
});

it('waits for the real submission receipt before allocating a newly reopened archive', async () => {
	const binding = await import('$lib/services/session-live-binding');
	const row = message('new-question', 'a real fresh send', 'user');
	await persist(row);
	await storage.db.table('archiveSessions').put({ convId: 'chat', epoch: 2, deleted: true });
	let release!: () => void;
	const receipt = new Promise<void>(resolve => { release = resolve; });
	binding.publishLiveMessage(row, true, receipt);
	await new Promise(resolve => setTimeout(resolve, 0));
	expect(live.writer).not.toHaveBeenCalled();
	await storage.db.table('archiveSessions').put({ convId: 'chat', epoch: 2, acked: 0 });
	release();
	await vi.waitFor(() => expect(live.writer).toHaveBeenCalledOnce());
	expect(await live.writer.mock.calls[0][2]()).toMatchObject({ source: 'ad'.repeat(32), epoch: 2 });
});

it.each(['original', 'continue', 'regenerate', 'edited', 'child-linked', 'metadata-edited', 'removed', 'unredeemed'] as const)(
	'fences a fast native completion while awaiting a submission receipt (%s)', async outcome => {
		const binding = await import('$lib/services/session-live-binding');
		const { archiveStream } = await import('$lib/services/session-archive-stream');
		const sessions = storage.db.table('archiveSessions');
		const progress = storage.db.table('vastarmorStreamProgress');
		await sessions.put({ convId: 'chat', epoch: 2, deleted: true });
		const user = message('question', 'a fresh submitted question', 'user');
		await persist(user);
		let release!: () => void;
		const receipt = new Promise<void>(resolve => { release = resolve; });
		binding.publishLiveMessage(user, true, receipt);

		const initial = { ...message('answer', ''), parent: user.id };
		await persist(initial);
		async function complete(base: DatabaseMessage, content: string, completionId: string,
			reasoning = (base.reasoningContent ?? '') + 'reason ' + completionId) {
			const renderer = archiveStream(base);
			renderer.identify(completionId);
			renderer.update(content, reasoning);
			await vi.waitFor(async () => expect(await progress.get(base.id)).toMatchObject({ completionId, content }));
			const native = { ...base, content, reasoningContent: reasoning,
				completionId, timestamp: base.timestamp + 1 };
			await persist(native);
			renderer.finish();
			await vi.waitFor(async () => expect(await progress.get(base.id)).toBeUndefined());
			return native;
		}
		const original = await complete(initial, 'response A', 'first');
		let expected: DatabaseMessage | undefined;
		if (outcome === 'original') expected = original;
		if (outcome === 'continue') expected = await complete(original, 'response A continued 🌲', 'second');
		if (outcome === 'regenerate') {
			await persist(initial);
			// The visible text can be identical even though only the newest renderer owns the row.
			expected = await complete(initial, original.content, 'second', original.reasoningContent);
		}
		if (outcome === 'edited') {
			expected = { ...original, content: 'edited B', reasoningContent: '', timestamp: original.timestamp + 1 };
			await persist(expected);
			binding.publishLiveMessage(expected);
		}
		if (outcome === 'child-linked') {
			const result = { ...message('tool-result', 'output', 'tool'), parent: original.id };
			await persist(result);
			expected = { ...original, children: [result.id] };
			await persist(expected);
		}
		if (outcome === 'metadata-edited') await persist({ ...original, timestamp: original.timestamp + 10 });
		if (outcome === 'removed') await storage.db.table('messages').delete(initial.id);
		expect(live.writer).not.toHaveBeenCalled();
		if (outcome !== 'unredeemed') await sessions.put({ convId: 'chat', epoch: 2, acked: 0 });
		release();

		const senders = (): ReturnType<typeof live.writer>[] => live.writer.mock.calls.flatMap(([row], index) =>
			row.id === initial.id ? [live.writer.mock.results[index].value] : []);
		if (expected) {
			const final = expected;
			await vi.waitFor(() => expect(senders().some(sender =>
				sender.finish.mock.calls.some(([sha]) => sha === exactSHA(final)))).toBe(true));
			expect(senders()).toHaveLength(1);
			expect(senders()[0].update).toHaveBeenCalledWith(final.content, final.reasoningContent || '', final.toolCalls || '');
			if (outcome !== 'original') {
				if (final.content !== original.content)
					expect(senders()[0].update.mock.calls.map(([content]) => content)).not.toContain(original.content);
				expect(senders()[0].finish).not.toHaveBeenCalledWith(exactSHA(original));
			}
		} else {
			if (outcome !== 'unredeemed') await vi.waitFor(() => expect(live.writer).toHaveBeenCalled());
			await new Promise(resolve => setTimeout(resolve, 10));
			expect(senders()).toEqual([]);
			if (outcome === 'unredeemed') expect(live.writer).not.toHaveBeenCalled();
		}
	}
);

it('keeps removing remaining nodes if the first transient removal fails offline', async () => {
	const binding = await import('$lib/services/session-live-binding');
	const rows = [message('one', 'first'), message('two', 'second')];
	for (const row of rows) {
		await persist(row);
		binding.publishLiveMessage(row);
	}
	await vi.waitFor(() => expect(live.writer).toHaveBeenCalledTimes(2));
	for (const row of rows) await storage.db.table('messages').delete(row.id);
	live.remove.mockRejectedValueOnce(new Error('offline'));
	binding.removeLiveMessages('chat', rows.map(row => row.id));
	await vi.waitFor(() => expect(live.remove.mock.calls.map(([, id]) => id)).toEqual(['one', 'two']));
});
