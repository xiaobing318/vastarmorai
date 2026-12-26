// Run the pinned sender, stream manager and SSE parser against an isolated gateway.
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { ChatService } from '$lib/services/chat.service';
import { bindTask, observeCompletion, restoreTask, startTask } from '$lib/services/vastarmor-task';
import { ChatStreamManager, type ChatStreamHost } from '$lib/stores/chat/streams.svelte';

const db = vi.hoisted(() => ({
	getConversationMessages: vi.fn(), updateMessage: vi.fn(),
	identify: vi.fn(), progress: vi.fn()
}));
vi.mock('$lib/services/database.service', () => ({ DatabaseService: db }));
vi.mock('$lib/stores/settings/index.svelte', () => ({ settingsStore: { config: {} } }));
vi.mock('$lib/stores/models/index.svelte', () => ({
	modelsStore: { selectedModelName: 'changed', props: { modelSupportsVision: () => true } }
}));
vi.mock('$lib/stores/conversations/index.svelte', () => ({ conversationsStore: {} }));
vi.mock('$lib/services/session-archive-stream', () => ({
	archiveStream: () => ({ identify: db.identify, update: db.progress, finish: vi.fn(), interrupt: vi.fn() })
}));

const row = { id: 'original', convId: 'chat', role: 'assistant', content: '' };
const other = { ...row, id: 'other' };
const runId = '1'.repeat(32);
const post: Headers[] = [];
const reads: Array<{ url: URL; headers: Headers }> = [];
const finished: string[] = [];
let manager: ChatStreamManager;
let scenario = '';

beforeEach(() => {
	vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
	vi.clearAllMocks();
	for (const name of ['sessionStorage', 'localStorage']) {
		const data = new Map<string, string>();
		vi.stubGlobal(name, {
			getItem: (key: string) => data.get(key) ?? null,
			setItem: (key: string, value: string) => data.set(key, value),
			removeItem: (key: string) => data.delete(key)
		});
	}
	post.length = reads.length = finished.length = 0;
	scenario = '';
	db.getConversationMessages.mockResolvedValue([row, other]);
	manager = new ChatStreamManager({
		activity: { isLocal: () => false }, processing: { setState: vi.fn() },
		chatStreamingStates: new Map(), setChatLoading: vi.fn(), clearChatStreaming: vi.fn(),
		setChatStreaming: vi.fn(), getOrCreateAbortController: () => new AbortController()
	} as unknown as ChatStreamHost);
	vi.stubGlobal('fetch', async (path: string, init: RequestInit) => {
		const url = new URL(path, 'https://chat.example/');
		const headers = new Headers(init.headers);
		if (url.pathname === '/v1/chat/completions' && init.method === 'POST') {
			post.push(headers);
			throw new DOMException('Tab reloaded', 'AbortError');
		}
		if (url.pathname === '/v1/stream' && (!init.method || init.method === 'GET')) {
			reads.push({ url, headers });
			if (scenario === 'pending' && reads.length === 1) return new Response(null, { status: 425 });
			const turn = scenario === 'wrong turn' ? 'bad' : post[0].get('X-Vastarmor-Turn')!;
			const chunk = { id: 'generation', choices: [{ delta: { content: 'answer' }, finish_reason: 'stop' }] };
			return new Response('data: ' + JSON.stringify(chunk) + '\n\ndata: [DONE]\n\n', {
				headers: { 'Content-Type': 'text/event-stream', 'X-Vastarmor-Turn': turn }
			});
		}
		if (url.pathname.endsWith('/status')) {
			return Response.json({ runId, current: scenario !== 'restart', state: 'running' });
		}
		if (url.pathname.endsWith('/finish')) finished.push(JSON.parse(String(init.body)).state);
		return new Response(null, { status: 204, headers: {
			'X-Vastarmor-Run': runId, 'X-Vastarmor-Receipt': '2'.repeat(64)
		} });
	});
});

afterEach(() => {
	vi.useRealTimers();
	vi.unstubAllGlobals();
});

async function reload() {
	const task = await startTask();
	const controller = new AbortController();
	bindTask(task, 'chat', row.id, controller);
	await ChatService.sendMessage([], { stream: true, model: 'model' }, 'chat', controller.signal, task);
	expect(restoreTask('chat::model')?.completionId).toBe('');
	if (scenario === 'wrong generation') observeCompletion(task, 'earlier');
	await manager.discoverActiveStream('chat');
}

it('retries only GET while the original POST awaits headers and binds the first id to its exact row', async () => {
	scenario = 'pending';
	await reload();
	expect(db.updateMessage).not.toHaveBeenCalled();
	expect(finished).toEqual([]);
	await vi.runOnlyPendingTimersAsync();
	expect(post).toHaveLength(1);
	expect(post[0].get('X-Conversation-Id')).toBe('chat::model');
	expect(post[0].get('X-Vastarmor-Turn')).toMatch(/^[a-f0-9]{32}$/);
	expect(reads).toHaveLength(2);
	for (const { url, headers } of reads) {
		expect(url.searchParams.get('conv_id')).toBe('chat::model');
		expect(url.searchParams.get('from')).toBe('0');
		for (const name of ['X-Vastarmor-Task', 'X-Vastarmor-Turn']) {
			expect(headers.get(name)).toBe(post[0].get(name));
		}
	}
	expect(db.identify).toHaveBeenCalledWith('generation');
	expect(db.updateMessage).toHaveBeenCalledExactlyOnceWith(row.id, expect.objectContaining({ content: 'answer' }));
	expect(finished).toEqual(['completed']);
	await manager.discoverActiveStream('chat');
	expect(reads).toHaveLength(2);
});

it.each(['restart', 'missing row', 'wrong turn', 'wrong generation'])(
	'does not apply replay bytes after a %s', async reason => {
		scenario = reason;
		if (reason === 'missing row') db.getConversationMessages.mockResolvedValue([other]);
		await reload();
		expect(post).toHaveLength(1);
		expect(reads).toHaveLength(['restart', 'missing row'].includes(reason) ? 0 : 1);
		expect(db.updateMessage).not.toHaveBeenCalled();
		expect(db.progress).not.toHaveBeenCalled();
		expect(finished).not.toContain('completed');
	}
);
