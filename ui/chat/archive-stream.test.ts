import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { DatabaseMessage } from '$lib/types';
import { archiveStream, projectStreamMessage } from '$lib/services/session-archive-stream';

const fixture = vi.hoisted(() => {
	const tables = new Map<string, Map<string, { id: string }>>();
	let tail = Promise.resolve<unknown>(undefined);
	const db = {
		table(name: string) {
			if (!tables.has(name)) tables.set(name, new Map());
			const rows = tables.get(name)!;
			return {
				get: async (id: string) => rows.get(id),
				put: async (row: { id: string }) => rows.set(row.id, { ...row }),
				delete: async (id: string) => rows.delete(id)
			};
		},
		transaction(_: string, _stores: unknown[], body: () => Promise<void>) {
			tail = tail.then(body);
			return tail;
		}
	};
	return { tables, db, touch: vi.fn(), settle: async () => {
		await new Promise<void>((resolve) => setTimeout(resolve, 0));
		await tail;
	} };
});
const live = vi.hoisted(() => ({
	identify: vi.fn(), update: vi.fn(), finish: vi.fn(), interrupt: vi.fn(), observeNative: vi.fn()
}));
vi.mock('$lib/services/session-live-binding', () => ({ openLiveStream: () => live, reserveLiveAuthor: async () => {} }));
vi.mock('$lib/services/session-archive-db', () => ({
	archiveDatabase: () => fixture.db,
	touchArchiveMessage: fixture.touch
}));

function message(content = ''): DatabaseMessage {
	return { id: 'assistant', convId: 'conversation', content, role: 'assistant', type: 'text',
		timestamp: 1, parent: 'user', children: [] } as DatabaseMessage;
}
async function view(row = message()) {
	return projectStreamMessage(fixture.db as unknown as Parameters<typeof projectStreamMessage>[0], row);
}

describe('archive stream checkpoints', () => {
	beforeEach(async () => {
		fixture.tables.clear();
		vi.clearAllMocks();
		await fixture.db.table('messages').put(message());
	});

	it('forwards each WebUI update while its next archive checkpoint is still waiting', async () => {
		const stream = archiveStream(message());
		stream.identify('completion');
		stream.update('one', 'reason');
		await fixture.settle();
		stream.update('one two', 'reason', '[{"id":"call"}]');
		stream.update('one two three', 'reason', '[{"id":"call"}]');
		await fixture.settle();
		expect(live.update.mock.calls.map(([content]) => content)).toEqual([
			'one', 'one two', 'one two three'
		]);
		expect((await view()).content).toBe('one');
		stream.interrupt();
		await fixture.settle();
		expect(live.interrupt).toHaveBeenCalledOnce();
		expect((await view()).content).toBe('one two three');
		stream.finish();
		await fixture.settle();
		expect(live.finish).toHaveBeenCalledOnce();
	});

	it('archives partial reasoning without mutating the chat row; final commits supersede it', async () => {
		const stream = archiveStream(message());
		stream.identify('completion');
		stream.update('', 'draft reasoning');
		await fixture.settle();
		expect((await view()).reasoningContent).toBe('draft reasoning');
		expect(await fixture.db.table('messages').get('assistant')).toEqual(message());
		const final = message('answer');
		await fixture.db.table('messages').put(final);
		stream.finish();
		stream.update('stale', 'old');
		await fixture.settle();
		expect(await view(final)).toEqual(final);
		expect(await fixture.db.table('vastarmorStreamProgress').get('assistant')).toBeUndefined();
	});

	it('coalesces tokens and flushes the last partial contents when interrupted', async () => {
		const stream = archiveStream(message());
		stream.update('a', '');
		await fixture.settle();
		stream.update('ab', '');
		stream.update('abc', '');
		await fixture.settle();
		expect(fixture.touch).toHaveBeenCalledTimes(1);
		stream.interrupt();
		await fixture.settle();
		expect((await view()).content).toBe('abc');
		expect(fixture.touch).toHaveBeenCalledTimes(2);
		stream.finish();
		await fixture.settle();
	});

	it('rejects stale writers and short replay prefixes, and permits the current continuation', async () => {
		const prefix = message('first');
		await fixture.db.table('messages').put(prefix);
		const old = archiveStream(prefix);
		old.identify('old');
		old.update('first old', '');
		await fixture.settle();
		const current = archiveStream(prefix);
		current.identify('current');
		current.update('first new', 'thought');
		await fixture.settle();
		old.update('first obsolete', '');
		old.interrupt();
		const replay = archiveStream(prefix, true);
		replay.identify('current');
		replay.update('first n', '');
		await fixture.settle();
		expect((await view(prefix)).content).toBe('first new');
		replay.update('first newer', 'thought');
		replay.interrupt();
		await fixture.settle();
		expect((await view(prefix)).content).toBe('first newer');
		const foreign = archiveStream(prefix, true);
		foreign.identify('other');
		foreign.update('first newer unrelated', 'thought');
		foreign.finish();
		await fixture.settle();
		expect((await view(prefix)).content).toBe('first newer');
		current.finish();
		await fixture.settle();
	});
});
