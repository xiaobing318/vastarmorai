import { beforeEach, expect, it, vi } from 'vitest';
import { chatStore } from '$lib/stores/chat/index.svelte';

const fixture = vi.hoisted(() => ({
	generating: {id: 'target', convId: 'chat', role: 'assistant', content: '', reasoningContent: '', toolCalls: ''},
	other: {id: 'sibling', convId: 'chat', role: 'assistant', content: 'another branch'},
	publish: vi.fn(), write: vi.fn(), clear: vi.fn()
}));
vi.mock('$lib/services/session-live-binding', () => ({ publishLiveMessage: fixture.publish }));
vi.mock('$lib/services/database.service', () => ({ DatabaseService: {
	getMessage: async (id: string) => id === fixture.generating.id ? fixture.generating : undefined,
	updateMessage: fixture.write
} }));
vi.mock('$lib/services/chat.service', () => ({ ChatService: {
	getStreamState: () => undefined, clearStreamState: fixture.clear, cancelServerStream: vi.fn()
} }));
vi.mock('$lib/stores/conversations/index.svelte', () => ({ conversationsStore: {
	activeConversation: {id: 'chat'}, activeMessages: [fixture.other]
} }));
vi.mock('$lib/stores/agentic/index.svelte', () => ({ agenticStore: {} }));
vi.mock('$lib/stores/mcp/index.svelte', () => ({ mcpStore: {} }));
vi.mock('$lib/stores/models/index.svelte', () => ({ modelsStore: {} }));
vi.mock('$lib/stores/settings/index.svelte', () => ({ settingsStore: {} }));
vi.mock('$lib/stores/server.svelte', () => ({ serverStore: {} }));
vi.mock('$lib/stores/tools.svelte', () => ({ toolsStore: {} }));
vi.mock('$lib/stores/chat/activity.svelte', () => ({ chatActivityStore: { localEnded: vi.fn() } }));
vi.mock('$lib/stores/chat/processing.svelte', () => ({ chatProcessingStore: {setState: vi.fn()} }));
vi.mock('$lib/stores/chat/streams.svelte', () => ({ ChatStreamManager: class { cancelResumeRetry() {} } }));
vi.mock('$lib/services/archive-hooks', () => ({}));
vi.mock('$lib/services/session-archive-stream', () => ({}));
vi.mock('$lib/services/vastarmor-task', () => ({}));
vi.mock('$lib/utils', () => ({}));

beforeEach(() => { vi.clearAllMocks(); });

it('ends the real assistant slot when Stop lands before its first token, even on a different viewed branch', async () => {
	chatStore.setChatStreaming('chat', '', 'target');
	await chatStore.stopGenerationForChat('chat');
	expect(fixture.publish).toHaveBeenCalledExactlyOnceWith(fixture.generating);
	expect(fixture.write).not.toHaveBeenCalled();
	expect(fixture.clear).toHaveBeenCalledWith('chat');
});
