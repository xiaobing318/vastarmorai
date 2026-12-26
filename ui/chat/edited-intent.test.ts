// Executed against the patched, pinned upstream chat flows during the release build.
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { DatabaseService } from '$lib/services/database.service';
import { ChatMessageFlows, type ChatFlowsHost } from '$lib/stores/chat/flows.svelte';

const fixture = vi.hoisted(() => {
	const user = { id: 'user-1', convId: 'conversation', role: 'user', type: 'text', parent: 'root', children: ['assistant-1'], content: 'first' };
	const assistant = { id: 'assistant-1', convId: 'conversation', role: 'assistant', parent: 'user-1', children: [] };
	const messages = [user, assistant];
	const store = {
		activeConversation: { id: 'conversation' }, activeMessages: messages,
		findMessageIndex: (id: string) => messages.findIndex(message => message.id === id),
		getConversationMessages: async () => messages,
		updateConversationTimestamp: vi.fn(), refreshActiveMessages: vi.fn(),
		updateCurrentNode: vi.fn(), applyTitleFromContent: vi.fn(),
		updateMessageAtIndex: vi.fn(), addMessageToActive: vi.fn(), sliceActiveMessages: vi.fn()
	};
	return { user, assistant, store, publishLiveMessage: vi.fn() };
});

vi.mock('$lib/services/session-live-binding', () => ({ publishLiveMessage: fixture.publishLiveMessage }));
vi.mock('$lib/services/chat.service', () => ({ ChatService: {} }));
vi.mock('$lib/services/database.service', () => ({
	DatabaseService: {
		createMessageBranch: vi.fn(async (draft: Record<string, unknown>) => ({ ...draft, id: 'new-branch' })),
		updateMessage: vi.fn(), deleteMessageCascading: vi.fn()
	}
}));
vi.mock('$lib/stores/conversations/index.svelte', () => ({ conversationsStore: fixture.store }));
vi.mock('$lib/utils', () => ({
	findMessageById: (messages: Array<{ id: string }>, id: string) => messages.find(x => x.id === id),
	filterByLeafNodeId: (messages: unknown[]) => messages, isAbortError: () => false,
	findDescendantMessages: vi.fn(), findLeafNode: vi.fn(), classifyContinueIntent: vi.fn()
}));

const stream = vi.fn();
let controller: AbortController;
const host = {
	cancelPreEncode: vi.fn(), isChatLoadingInternal: () => false, stopGeneration: vi.fn(),
	setChatLoading: vi.fn(), clearChatStreaming: vi.fn(), showErrorDialog: vi.fn(),
	createAssistantMessage: async () => fixture.assistant,
	getOrCreateAbortController: () => controller, streamChatCompletion: stream
} as unknown as ChatFlowsHost;

const requests: Array<{ url: string; data: Record<string, unknown> }> = [];
const run = 'a'.repeat(32);
beforeEach(() => {
	controller = new AbortController();
	requests.length = 0;
	fixture.publishLiveMessage.mockClear();
	stream.mockReset();
	vi.stubGlobal('fetch', vi.fn(async (url: string, init: RequestInit) => {
		requests.push({ url, data: JSON.parse(String(init.body)) });
		const headers = new Headers({ 'X-Vastarmor-Run': run });
		if (url.endsWith('/start')) headers.set('X-Vastarmor-Receipt', 'b'.repeat(64));
		return new Response(null, { status: 204, headers });
	}));
});
afterEach(() => vi.unstubAllGlobals());

it('opens a different trace for each edited submission that generates a new answer', async () => {
	const flows = new ChatMessageFlows(host);
	await flows.editMessageWithBranching('user-1', 'build a game');
	await flows.updateMessage('user-1', 'build a website');
	expect(stream).toHaveBeenCalledTimes(2);
	const ids = stream.mock.calls.map(call => call[6]?.id);
	expect(ids).toEqual(requests.map(request => request.data.id));
	expect(new Set(ids).size).toBe(2);
	expect(requests.every(request => request.url.endsWith('/tasks/start'))).toBe(true);
});

it('editing stored history makes no request, manual regeneration registers a fresh task', async () => {
	const flows = new ChatMessageFlows(host);
	await flows.editUserMessagePreserveResponses('user-1', 'corrected note');
	expect(stream).not.toHaveBeenCalled();
	expect(requests).toHaveLength(0);
	await flows.regenerateMessage('assistant-1');
	expect(stream).toHaveBeenCalledTimes(1);
	expect(requests).toHaveLength(1);
	expect(requests[0].url).toMatch(/\/tasks\/start$/);
	expect(stream.mock.calls[0][6]).toMatchObject({ ...requests[0].data, runId: run, receipt: 'b'.repeat(64) });
});

it('a manual retry without a valid registration receipt cannot trigger an untracked generation', async () => {
	const sender = globalThis.fetch;
	vi.stubGlobal('fetch', async (url: string, init: RequestInit) => {
		const reply = await sender(url, init);
		reply.headers.delete('X-Vastarmor-Receipt');
		return reply;
	});
	await new ChatMessageFlows(host).regenerateMessageWithBranching('assistant-1');
	expect(stream).not.toHaveBeenCalled();
	expect(requests.map(({ url }) => url.split('/').at(-1))).toEqual(['start', 'finish']);
	expect(requests[1].data).toMatchObject({ ...requests[0].data, state: 'incomplete' });
});

it('does not begin generation when Stop lands before the start receipt', async () => {
	let accept!: () => void;
	const reply = new Promise<void>(resolve => { accept = resolve; });
	const sender = globalThis.fetch;
	const started = new Promise<void>(resolve => {
		vi.stubGlobal('fetch', async (url: string, init: RequestInit) => {
			if (url.endsWith('/start')) { resolve(); await reply; }
			return sender(url, init);
		});
	});
	const flow = new ChatMessageFlows(host).editMessageWithBranching('user-1', 'new work');
	await started;
	controller.abort();
	accept();
	await flow;
	expect(stream).not.toHaveBeenCalled();
	expect(requests.at(-1)?.data.state).toBe('cancelled');
});

it('publishes a new assistant branch and a same-ID edit after the local message is saved', async () => {
	const flows = new ChatMessageFlows(host);
	await flows.editAssistantMessage('assistant-1', 'A', true);
	await flows.editAssistantMessage('assistant-1', 'B', false);
	expect(fixture.publishLiveMessage.mock.calls.map(([row]) => [row.convId, row.id, row.content])).toEqual([
		['conversation', 'new-branch', 'A'], ['conversation', 'assistant-1', 'B']
	]);
	expect(fixture.publishLiveMessage.mock.invocationCallOrder[1]).toBeGreaterThan(
		vi.mocked(DatabaseService.updateMessage).mock.invocationCallOrder.at(-1)!
	);
});

it('does not publish a message edit when its local transaction fails', async () => {
	vi.mocked(DatabaseService.updateMessage).mockRejectedValueOnce(new Error('fixture write failed'));
	const report = vi.spyOn(console, 'error').mockImplementation(() => {});
	try {
		await new ChatMessageFlows(host).editAssistantMessage('assistant-1', 'not saved', false);
		expect(fixture.publishLiveMessage).not.toHaveBeenCalled();
	} finally {
		report.mockRestore();
	}
});
