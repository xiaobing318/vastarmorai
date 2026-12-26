import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { DatabaseMessage } from '$lib/types/database';
import { liveWriter, removeLiveNode } from '$lib/services/session-live';
import { ArchiveHttpError } from '$lib/services/session-archive-wire';

const post = vi.hoisted(() => vi.fn());
vi.mock('$lib/services/session-archive-wire', async (original) => ({
	...await original<typeof import('$lib/services/session-archive-wire')>(), archiveRequest: post
}));
const context = async () => ({ source: 'test-writer', epoch: 1, title: 'live' });
const row = { id: 'assistant', convId: 'chat', role: 'assistant', type: 'text', parent: 'question',
	timestamp: 22, content: '', children: [] } as DatabaseMessage;
const advance = (ms: number) => vi.advanceTimersByTimeAsync(ms);
const frames = () => post.mock.calls.map((args) => args[2]);

function peer() {
	const state = { archiveId: 'archive', run: 'run-1', seq: 0, resetRequired: false, superseded: false,
		contentLength: 0, reasoningLength: 0, toolLength: 0, archived: false };
	let c = 0, r = 0;
	post.mockImplementation(async (_source, _op, frame) => {
		if (frame.op === 'reset') {
			if (frame.resetStart) c = r = 0;
			c += (frame.content || '').length;
			r += (frame.reasoningContent || '').length;
			if (frame.resetEnd) {
				state.contentLength = c;
				state.reasoningLength = r;
				state.resetRequired = false;
			}
		} else if (frame.op === 'patch' && frame.seq > state.seq) {
			if (frame.content) expect(frame.contentOffset).toBe(state.contentLength);
			if (frame.reasoningContent) expect(frame.reasoningOffset).toBe(state.reasoningLength);
			state.contentLength += (frame.content || '').length;
			state.reasoningLength += (frame.reasoningContent || '').length;
		}
		if (frame.toolCalls !== undefined) state.toolLength = frame.toolCalls.length;
		if (frame.op !== 'start') state.seq = Math.max(state.seq, frame.seq);
		return { ...state, resetRequired: frame.op === 'reset' && !frame.resetEnd ? false : state.resetRequired };
	});
	return state;
}

describe('live writer', () => {
	beforeEach(() => { vi.useFakeTimers(); post.mockReset(); });
	afterEach(() => { vi.clearAllTimers(); vi.useRealTimers(); });

	it('starts before output, sends only suffixes, and finishes against the exact archive digest', async () => {
		const server = peer();
		const closed = vi.fn();
		const w = liveWriter(row, 3, context, true, false, closed);
		await advance(1);
		expect(frames()[0]).toMatchObject({ op: 'start', seq: 0, node: { id: 'assistant', parent: 'question' } });
		w.update('\ud83c', '思'); await advance(1);
		w.update('🌿', '思考', '[1]'); w.update('🌿完', '思考', '[2]');
		await advance(55);
		expect(frames().filter((f) => f.op === 'patch')).toMatchObject([
			{ contentOffset: 0, content: '\ud83c', reasoningOffset: 0, reasoningContent: '思' },
			{ contentOffset: 1, content: '\udf3f完', reasoningOffset: 1, reasoningContent: '考', toolCalls: '[2]' }
		]);
		const sha = 'a'.repeat(64);
		w.finish(sha); await advance(2);
		expect(frames().at(-1)).toMatchObject({ op: 'finish', sha256: sha, archiveId: 'archive', run: 'run-1' });
		server.archived = true;
		await advance(2505);
		expect(closed).toHaveBeenCalledTimes(1);
		expect(closed).toHaveBeenCalledWith(true);
		const sent = frames().length; await advance(10000); expect(frames()).toHaveLength(sent);
	});

	it('retries a lost acknowledgement without changing the in-flight payload', async () => {
		peer();
		const real = post.getMockImplementation()!;
		let lose = true;
		post.mockImplementation(async (...args) => {
			const accepted = await real(...args);
			if (args[2].op === 'patch' && lose) { lose = false; throw new TypeError('offline'); }
			return accepted;
		});
		const w = liveWriter(row, 1, context);
		w.update('first', ''); await advance(4);
		w.update('first second', ''); await advance(300);
		const patches = frames().filter((f) => f.op === 'patch');
		expect(patches[0]).toEqual(patches[1]);
		expect(patches[2]).toMatchObject({ contentOffset: 5, content: ' second' });
		w.stop();
	});

	it('counts an in-flight request toward the 50ms coalescing window', async () => {
		peer();
		const real = post.getMockImplementation()!;
		const starts: number[] = [];
		post.mockImplementation(async (...args) => {
			if (args[2].op === 'patch') {
				starts.push(Date.now());
				await new Promise(r => setTimeout(r, 40));
			}
			return real(...args);
		});
		const w = liveWriter(row, 1, context);
		w.update('a', ''); await advance(20);
		w.update('ab', ''); await advance(38);
		expect(starts).toHaveLength(2);
		expect(starts[1] - starts[0]).toBeLessThanOrEqual(50);
		w.stop();
	});

	it('resends an atomic paged snapshot and leaves the final packet intact when no new tokens arrive', async () => {
		const server = peer();
		const w = liveWriter(row, 4, context);
		const body = '🌿'.repeat(5000);
		w.update(body, 'think', '[1]'); await advance(180);
		w.interrupt(); await advance(5);
		server.resetRequired = true;
		await advance(2600);
		const pages = frames().filter((f) => f.op === 'reset');
		expect(pages).toHaveLength(2);
		expect(pages[0]).toMatchObject({ resetStart: true, contentOffset: 0 });
		expect(pages[1]).toMatchObject({ resetEnd: true, contentOffset: 8192, reasoningContent: 'think' });
		expect(pages.map((f) => f.content).join('')).toBe(body);
		w.stop();
	});

	it('keeps its backoff deadline when many tokens or a final frame arrive during a 429', async () => {
		peer();
		const w = liveWriter(row, 1, context);
		await advance(1);
		post.mockRejectedValueOnce(new ArchiveHttpError(429, 'live_busy'));
		w.update('a', ''); await advance(1);
		for (let n = 1; n < 20; n++) {
			w.update('a'.repeat(n + 1), '');
			await advance(5);
		}
		w.finish('f'.repeat(64));
		expect(frames().filter(f => f.op === 'patch')).toHaveLength(1);
		await advance(130);
		expect(frames().filter(f => f.op === 'patch').map(f => f.content)).toEqual(['a', 'a', 'a'.repeat(19)]);
		expect(frames().at(-1)?.op).toBe('finish');
		w.stop();
	});

	it('a replay cannot replace content or tools while it is catching the published prefix', async () => {
		const server = peer();
		Object.assign(server, { contentLength: 4, seq: 9, toolLength: 10 });
		const w = liveWriter(row, 7, context, true, true);
		w.update('ab', '', '[]'); await advance(3000);
		expect(frames().filter((f) => f.op === 'patch')).toHaveLength(0);
		w.update('abcde', '', '[]'); await advance(55);
		expect(frames().at(-1)).toMatchObject({ op: 'patch', seq: 10, content: 'e', contentOffset: 4 });
		expect(frames().at(-1)).not.toHaveProperty('toolCalls');
		w.stop();
	});

	it('a restarted gateway cannot revive a writer replaced by a newer browser tab', async () => {
		const server = peer();
		let owner = true;
		const done = vi.fn();
		liveWriter(row, 2, async () => ({ ...await context(), stillOwner: async () => owner }), true, false, done);
		await advance(3);
		owner = false;
		Object.assign(server, { run: 'restarted', seq: 0, resetRequired: true });
		await advance(2700);
		expect(done).toHaveBeenCalledTimes(1);
		expect(done).toHaveBeenCalledWith(false);
		expect(frames().map(f => f.op)).toEqual(['start']);
	});

	it('does not republish a prior gateway generation as a running stream on restart', async () => {
		const server = peer();
		const done = vi.fn();
		liveWriter(row, 2, context, true, false, done);
		await advance(3);
		Object.assign(server, { run: 'restarted', seq: 0, resetRequired: true });
		await advance(8000);
		expect(done).toHaveBeenCalledWith(false);
		expect(frames().map(f => f.op)).toEqual(['start', 'ping']);
	});

	it('checks shared ownership before sending a new suffix when the withdrawing tab went offline', async () => {
		peer();
		const done = vi.fn();
		let owned = true;
		const writer = liveWriter(row, 7, async () => ({ ...await context(), stillOwner: async () => owned }),
			true, false, done);
		writer.update('before', ''); await advance(3);
		owned = false;
		writer.update('before suffix after delete', '');
		await advance(3000);
		expect(frames().map(f => f.op)).toEqual(['start', 'patch']);
		expect(done).toHaveBeenCalledWith(false);
	});

	it('protects an existing writer during same-page replay until all three fields catch up', async () => {
		peer();
		const w = liveWriter(row, 2, context);
		const full = 'x'.repeat(85), partial = full.slice(0, 57);
		w.update('body', 'think', full); await advance(5);
		w.interrupt(); await advance(5);
		w.resumeReplay();
		w.update('bo', '', partial); await advance(55);
		w.update('body', 'think', partial); await advance(55);
		expect(frames().filter(f => f.op === 'patch').map(f => f.toolCalls)).toEqual([full]);
		w.update('body', 'think', full); await advance(55);
		w.update('body+', 'think', 'new'); await advance(55);
		expect(frames().filter(f => f.op === 'patch').map(f => f.toolCalls)).toEqual([full, 'new']);
		w.stop();
	});

	it('does not flood a reset request with an incomplete replay prefix', async () => {
		const server = peer();
		Object.assign(server, { seq: 2, contentLength: 4, resetRequired: true });
		const w = liveWriter(row, 3, context, true, true);
		w.update('a', '');
		await advance(1000);
		expect(frames().map(f => f.op)).toEqual(['start']);
		w.update('abcd', '');
		await advance(50);
		expect(frames().at(-1)).toMatchObject({ op: 'reset', content: 'abcd', resetEnd: true });
		w.stop();
	});

	it.each([new ArchiveHttpError(413, 'live_frame_too_large'), new ArchiveHttpError(429, 'live_capacity')])(
		'acknowledges a preview gap and still hands a capacity-limited message to its archived digest', async (error) => {
			const server = peer();
			const done = vi.fn();
			const w = liveWriter(row, 2, context, true, false, done);
			await advance(1);
			post.mockRejectedValueOnce(error);
			w.update('first', '', 'x'.repeat(256 * 1024 + 1));
			await advance(5);
			expect(frames().at(-1)).toMatchObject({ op: 'gap', seq: 1 });
			w.update('final', '');
			w.finish('c'.repeat(64));
			await advance(3);
			expect(frames().at(-1)).toMatchObject({ op: 'finish', seq: 2, sha256: 'c'.repeat(64) });
			server.archived = true;
			await advance(2600);
			expect(done).toHaveBeenCalledTimes(1);
		}
	);

	it('deletes a live projection using its source, conversation, epoch and new writer generation', async () => {
		const server = peer();
		await removeLiveNode('chat', 'assistant', 8, context);
		expect(post).toHaveBeenCalledWith('test-writer', 'live',
			{ convId: 'chat', epoch: 1, messageId: 'assistant', generation: 8, op: 'remove', seq: 0 }, 4000);
		expect(server.seq).toBe(0);
	});

	it('retries a deletion with its original incarnation and generation after network loss', async () => {
		peer();
		post.mockRejectedValueOnce(new TypeError('offline'));
		const removed = removeLiveNode('chat', 'older-message', 15, context);
		await advance(160); await removed;
		expect(frames().map(f => [f.op, f.generation, f.epoch])).toEqual([['remove', 15, 1], ['remove', 15, 1]]);
	});

	it('shares three HTTP slots across forty concurrently deleted messages', async () => {
		const sent = new Set<string>();
		let n = 0, maximum = 0;
		post.mockImplementation(async (_source, _op, frame) => {
			sent.add(frame.messageId);
			maximum = Math.max(maximum, ++n);
			await new Promise(r => setTimeout(r, 5));
			n--;
		});
		const done = Promise.all(Array.from({ length: 40 }, (_, i) => removeLiveNode('chat', 'm' + i, 100+i, context)));
		await advance(100); await done;
		expect(maximum).toBe(3);
		expect(sent.size).toBe(40);
	});
});
