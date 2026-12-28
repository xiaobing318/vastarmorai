// The pinned SDK, MCPService, stores and permission gates run against isolated HTTP responses.
import { render } from 'svelte/server';
import ToolsList from '$lib/components/app/mcp/McpServerCard/McpServerCardToolsList.svelte';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { HealthCheckStatus, ToolPermissionDecision, ToolSource } from '$lib/enums';
import { MCPService } from '$lib/services/mcp.service';
import { archiveDigest } from '$lib/services/session-archive-wire';
import { readInfo } from '$lib/services/material-previews';
import { agenticStore } from '$lib/stores/agentic/index.svelte';
import { mcpStore } from '$lib/stores/mcp/index.svelte';
import { permissionsStore } from '$lib/stores/permissions.svelte';
import { toolsStore } from '$lib/stores/tools.svelte';
import type { OpenAIToolDefinition } from '$lib/types';

const fixture = vi.hoisted(() => ({
	config: { mcpServers: '', customJson: '', apiKey: '' },
	row: { id: 'chat', disabledTools: [] as string[], disabledToolCategories: [] as ToolSource[] },
	send: vi.fn()
}));
vi.mock('$app/environment', () => ({ browser: true, dev: false, building: false }));
vi.mock('$lib/stores/settings/index.svelte', () => ({ settingsStore: { config: fixture.config } }));
vi.mock('$lib/stores/models/index.svelte', () => ({ modelsStore: { models: [] } }));
vi.mock('$lib/stores/server.svelte', () => ({ serverStore: {} }));
vi.mock('$lib/stores/conversations/index.svelte', () => ({
	conversationsStore: { activeConversation: fixture.row, conversations: [fixture.row], onConversationsDeleted: vi.fn() }
}));
vi.mock('$lib/services', () => ({
	ChatService: { normalizeMessagesForApi: async () => [], sendMessage: fixture.send }
}));
vi.mock('$lib/services/tools.service', () => ({ ToolsService: { list: async () => [] } }));
vi.mock('$lib/services/vastarmor-task', () => ({
	hasTaskReceipt: () => true, currentTask: async () => true, finishTask: vi.fn()
}));

const origin = 'https://chat.example';
const [a, b] = ['vastarmorai-mcp-a', 'vastarmorai-mcp-b'];
const servers = [a, b].map(id => ({ id, displayName: 'Materials', url: origin + '/' + id + '/mcp', enabled: true }));
const name = 'get_knowledge_info';
const other = 'get_products_info';
const key = (server: string, tool = name) => 'mcp-' + server + ':' + tool;
type RequestRecord = { server: string; session: string | null; method: string; tool?: string; proxy: boolean; auth: string | null };
const requests: RequestRecord[] = [];
const storage = new Map<string, string>();
const allowedKey = 'LlamaUi.alwaysAllowedTools';
const processedKey = 'vastarmorai.v3.preauthorizedTools';
let changedAOnly = false;
const extra = 'get_models_info';
let discovery: 'tools' | 'empty' | 'resources' | 'revised' | 'schema' | 'single' | 'paged' | 'ordered' | 'permuted' | 'reversed' = 'tools';
const sessions = (method: string) => requests.filter(r => r.method === method).map(r => r.session);
const counts = new Map<string, number>();
const streams = new Map<string, { end: () => void; signal: AbortSignal }>();
let intercept: (request: RequestRecord) => number | void | Promise<number | void>;

async function gateway(input: URL, init: RequestInit) {
	const url = String(input);
	const target = new URL(url).pathname === '/cors-proxy' ? new URL(url).searchParams.get('url') : null;
	const endpoint = new URL(target || url);
	const server = servers.find(s => s.url === endpoint.origin + endpoint.pathname)!.id;
	const body = init.body ? JSON.parse(String(init.body)) : {};
	const headers = new Headers(init.headers);
	const session = headers.get(target ? 'x-llama-server-proxy-header-mcp-session-id' : 'mcp-session-id');
	const method = body.method ?? init.method;
	const request = { server, method, session, tool: body.params?.name, proxy: !!target, auth: headers.get('authorization') };
	requests.push(request);
	const response = (body: BodyInit | null, status: number, headers?: HeadersInit) =>
		Object.defineProperty(new Response(body, { status, headers }), 'url', { value: url });
	const rpc = (result: unknown, extra = {}) => response(JSON.stringify({ jsonrpc: '2.0', id: body.id, result }),
		200, { 'Content-Type': 'application/json', ...extra });
	const listing = server === b && discovery === 'empty' && changedAOnly ? 'tools' : discovery;
	const failure = await intercept(request);
	if (failure) return response('mock failure', failure);
	if (method === 'initialize') {
		expect(session).toBeNull();
		const generation = (counts.get(server) ?? 0) + 1;
		counts.set(server, generation);
		return rpc({
			protocolVersion: body.params.protocolVersion, serverInfo: { name: server, version: '1' },
			capabilities: discovery === 'resources' ? { resources: {} } : { tools: { listChanged: true }, resources: {} }
		}, { 'mcp-session-id': server + generation });
	}
	expect(session?.startsWith(server)).toBe(true);
	if (method === 'notifications/initialized') return response(null, 202);
	if (method === 'GET') {
		const stream = new ReadableStream({
			start(controller) {
				const end = () => controller.close();
				streams.set(session!, { end, signal: init.signal! });
				init.signal!.addEventListener('abort', () => { if (controller.desiredSize) end(); }, { once: true });
			}
		});
		return response(stream, 200, { 'Content-Type': 'text/event-stream' });
	}
	if (method === 'DELETE') return response(null, 200);
	if (method === 'tools/list') {
		const page = listing === 'paged' && !body.params?.cursor;
		const names = listing === 'empty' ? [] : listing === 'revised' ? [name, other, extra]
			: listing === 'single' || page ? [other] : listing === 'paged' ? [name] : [name, other];
		const fields = listing === 'ordered'
			? { x: { type: 'string', title: 'X' }, y: { type: 'number' } }
			: { y: { type: 'number' }, x: { title: 'X', type: 'string' } };
		const schema = ['ordered', 'permuted', 'reversed'].includes(listing)
			? { properties: fields, required: listing === 'reversed' ? ['y', 'x'] : ['x', 'y'] }
			: { properties: listing === 'schema' ? { query: { type: 'string' } } : {} };
		return rpc({ nextCursor: page ? 'next' : undefined, tools: names.map(tool => ({
			name: tool, description: listing === 'revised' && tool === name ? 'revised' : server,
			inputSchema: { type: 'object', ...(tool === name ? schema : { properties: {} }) }
		})) });
	}
	if (method === 'tools/call') return rpc({ content: [{ type: 'text', text: session }] });
	if (method === 'resources/read') return rpc({ contents: [{
		uri: body.params.uri, mimeType: 'application/json',
		text: JSON.stringify({ kind: 'text', source: 'knowledge', caption: 'Test', text: session })
	}] });
	throw new Error('Unexpected request ' + method);
}

beforeEach(async () => {
	requests.length = 0;
	streams.clear();
	counts.clear();
	fixture.send.mockReset();
	fixture.config.mcpServers = JSON.stringify(servers);
	fixture.config.customJson = '';
	fixture.config.apiKey = '';
	discovery = 'tools';
	for (const id of [a, b]) mcpStore.clearHealthCheck(id);
	fixture.row.disabledTools = [];
	fixture.row.disabledToolCategories = [];
	intercept = () => {};
	vi.stubGlobal('window', Object.assign(new EventTarget(), { location: new URL(origin), __vastarmoraiMaterials: servers }));
	changedAOnly = false;
	storage.clear();
	vi.stubGlobal('localStorage', {
		getItem: (key: string) => storage.get(key) ?? null,
		setItem: (key: string, value: string) => storage.set(key, value),
		removeItem: (key: string) => storage.delete(key)
	});
	permissionsStore.initialize();
	vi.stubGlobal('fetch', gateway);
	expect(await mcpStore.ensureInitialized()).toBe(true);
});

afterEach(async () => {
	intercept = () => {};
	await mcpStore.shutdown();
	for (const key of [...permissionsStore.tools]) permissionsStore.revokeTool(key);
	vi.restoreAllMocks();
	vi.useRealTimers();
	vi.unstubAllGlobals();
});

it('closes local SSE and cancels scheduled GET retries even if remote DELETE fails', async () => {
	vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
	const old = streams.get(a + 1)!;
	old.end();
	await vi.advanceTimersByTimeAsync(0);
	intercept = r => r.method === 'DELETE' && r.server === a ? 404 : undefined;
	await mcpStore.shutdown();
	expect(old.signal.aborted).toBe(true);
	expect(sessions('DELETE').sort()).toEqual([a + 1, b + 1]);
	await vi.advanceTimersByTimeAsync(5000);
	expect(sessions('GET').sort()).toEqual([a + 1, b + 1]);
});

it('replaces only the rejected session, skips its DELETE and never replays a second failure', async () => {
	const old = streams.get(a + 1)!;
	const route = mcpStore.bindTool(a, name);
	intercept = r => r.method === 'tools/call' ? 404 : undefined;
	await expect(route.execute({}, () => true)).rejects.toMatchObject({ code: 404 });
	expect(old.signal.aborted).toBe(true);
	expect(streams.get(a + 2)!.signal.aborted).toBe(true);
	expect(sessions('tools/call')).toEqual([a + 1, a + 2]);
	expect(sessions('DELETE')).toEqual([]);
	expect(counts.get(b)).toBe(1);
});

it('does not replay an ambiguous tool failure', async () => {
	vi.spyOn(console, 'error').mockImplementation(() => {});
	intercept = r => r.method === 'tools/call' ? 502 : undefined;
	await expect(mcpStore.bindTool(a, name).execute({}, () => true)).rejects.toThrow();
	expect(sessions('tools/call')).toEqual([a + 1]);
	expect(counts.get(a)).toBe(1);
});

it('reuses the recovered session for a preview and a tool without changing their server', async () => {
	intercept = r => r.session === b + 1 && r.method === 'resources/read' ? 404 : undefined;
	const route = mcpStore.bindTool(b, name);
	const info = await readInfo({ server: b, ref: 'a'.repeat(32) }, new AbortController().signal);
	expect(info.text).toBe(b + 2);
	expect((await route.execute({}, () => true)).content).toBe(b + 2);
	expect(sessions('DELETE')).toEqual([]);
});

function barrier() {
	let release!: () => void;
	const wait = new Promise<void>(resolve => { release = resolve; });
	return { release, wait };
}

it('coalesces concurrent SDK 404s and a late rejection never closes the replacement', async () => {
	const route = mcpStore.bindTool(b, name);
	intercept = r => r.method === 'tools/call' && r.session === b + 1 ? 404 : undefined;
	const old = mcpStore.getExistingConnection(b);
	const all = barrier();
	const late = barrier();
	let rejected = 0;
	// Hold the three real HTTP errors at the service boundary to control delivery order.
	const send = MCPService.callTool.bind(MCPService);
	vi.spyOn(MCPService, 'callTool').mockImplementation(async (...args) => {
		try {
			return await send(...args);
		} catch (error) {
			if (args[0] !== old) throw error;
			if (++rejected === 3) all.release();
			await (args[1].arguments?.late ? late.wait : all.wait);
			throw error;
		}
	});
	const first = route.execute({}, () => true);
	const second = route.execute({}, () => true);
	const delayed = route.execute({ late: true }, () => true);
	try {
		for (const result of await Promise.all([first, second])) expect(result.content).toBe(b + 2);
	} finally {
		late.release();
	}
	expect((await delayed).content).toBe(b + 2);
	expect(counts.get(b)).toBe(2);
	expect(sessions('tools/call')).toEqual([b + 1, b + 1, b + 1, b + 2, b + 2, b + 2]);
	expect(sessions('DELETE')).toEqual([]);
	expect(streams.get(b + 2)!.signal.aborted).toBe(false);
});

it('checks the original policy again after a fresh handshake', async () => {
	const route = mcpStore.bindTool(a, name);
	let allowed = true;
	intercept = r => {
		if (r.method === 'initialize') allowed = false;
		if (r.method === 'tools/call' && r.session === a + 1) return 404;
	};
	await expect(route.execute({}, () => allowed)).rejects.toThrow('no longer available');
	expect(sessions('tools/call')).toEqual([a + 1]);
});

it('discards a handshake that completes after a server is reconfigured', async () => {
	const route = mcpStore.bindTool(a, name);
	intercept = r => {
		if (r.method === 'initialize') fixture.config.mcpServers = JSON.stringify([servers[1]]);
		if (r.method === 'tools/call' && r.session === a + 1) return 404;
	};
	await expect(route.execute({}, () => true)).rejects.toThrow('configuration changed');
	expect(sessions('tools/call')).toEqual([a + 1]);
	expect(sessions('DELETE')).toEqual([a + 2]);
	expect(route.available()).toBe(false);
});

function chat(names: string[], disabledTools: string[] = [], disabledToolCategories: ToolSource[] = []) {
	const advertised: OpenAIToolDefinition[] = [];
	const result = vi.fn();
	fixture.send.mockImplementationOnce(async (_, options) => {
		advertised.push(...options.tools);
		options.onToolCallChunk(JSON.stringify(names.map((name, index) => ({
			id: 'call' + index, type: 'function', function: { name, arguments: '{}' }
		}))));
	});
	const done = agenticStore.runAgenticFlow({
		conversationId: fixture.row.id, messages: [], callbacks: { createToolResultMessage: result },
		toolPolicy: { disabledTools, disabledToolCategories }
	});
	return { done, advertised, result };
}

async function approve(label: string, before?: () => void) {
	await vi.waitFor(() => expect(agenticStore.getPendingPermissionRequest('chat')).toEqual({
		toolName: name, serverLabel: label
	}));
	before?.();
	agenticStore.resolvePermission('chat', ToolPermissionDecision.ALWAYS_SERVER);
}

it.each([
	{ disabled: [] as string[], server: a, label: 'Materials (1)' },
	{ disabled: ['mcp:' + a], server: b, label: 'Materials (2)' },
	{ disabled: [key(a)], server: b, label: 'Materials (2)' },
	{ disabled: ['mcp:' + b], server: a, label: 'Materials (1)' }
])('uses one definition, permission and destination when disabled=$disabled', async ({ disabled, server, label }) => {
	const { done, advertised } = chat([name], disabled);
	await approve(label);
	expect(await done).toEqual({ handled: true });
	const definitions = advertised.filter(tool => tool.function.name === name);
	expect(definitions).toHaveLength(1);
	expect(definitions[0].function.description).toBe(server);
	expect(sessions('tools/call')).toEqual([server + 1]);
	expect(permissionsStore.hasTool(key(server))).toBe(true);
	const opposite = server === a ? b : a;
	expect(permissionsStore.hasTool(key(opposite))).toBe(false);
	expect(permissionsStore.hasTool(key(opposite, other))).toBe(false);
});

it('does not let the model inject undeclared or policy-disabled tool names', async () => {
	for (const server of [a, b]) permissionsStore.allowTool(key(server));
	const { done, advertised } = chat([name, '__proto__', 'constructor', name + ' '], [], [ToolSource.MCP]);
	expect(await done).toEqual({ handled: true });
	expect(advertised.some(tool => tool.function.name === name)).toBe(false);
	expect(sessions('tools/call')).toEqual([]);
});

it.each(['server', 'endpoint', 'tool', 'category'])('cannot transfer a pending approval after changing %s', async change => {
	const { done } = chat([name]);
	await approve('Materials (1)', () => {
		if (change === 'server') fixture.config.mcpServers = JSON.stringify([{ ...servers[0], enabled: false }, servers[1]]);
		if (change === 'endpoint') fixture.config.mcpServers = JSON.stringify([{ ...servers[0], url: servers[1].url }, servers[1]]);
		if (change === 'tool') fixture.row.disabledTools.push(key(a));
		if (change === 'category') fixture.row.disabledToolCategories.push(ToolSource.MCP);
	});
	expect(await done).toEqual({ handled: true });
	expect(sessions('tools/call')).toEqual([]);
	expect(permissionsStore.tools.size).toBe(0);
});

it('keeps the configuration order after another provider reconnects during approval', async () => {
	const { done } = chat([name, other]);
	await vi.waitFor(() => expect(agenticStore.getPendingPermissionRequest('chat')?.toolName).toBe(name));
	intercept = r => r.method === 'tools/call' && r.session === b + 1 ? 404 : undefined;
	await mcpStore.bindTool(b, name).execute({}, () => true);
	agenticStore.resolvePermission('chat', ToolPermissionDecision.ALWAYS_SERVER);
	expect(await done).toEqual({ handled: true });
	expect(sessions('tools/call')).toEqual([b + 1, b + 2, a + 1, a + 1]);
	expect([...permissionsStore.tools].sort()).toEqual([key(a), key(a, other)].sort());
	expect(toolsStore.selectTools(new Set(), new Set(), () => true).get(name)?.serverId).toBe(a);
});

it('closes an expired discovery stream without publishing a broken replacement', async () => {
	intercept = r => (r.method === 'tools/call' || r.method === 'tools/list') ? 404 : undefined;
	await expect(mcpStore.bindTool(a, name).execute({}, () => true)).rejects.toMatchObject({ code: 404 });
	expect(streams.get(a + 2)!.signal.aborted).toBe(true);
	expect(mcpStore.getExistingConnection(a)).toBeUndefined();
	expect(sessions('tools/call')).toEqual([a + 1]);
	expect(sessions('DELETE')).toEqual([]);
});

it('does not resurrect a session when shutdown races a replacement handshake', async () => {
	const opening = barrier();
	const finish = barrier();
	intercept = async r => {
		if (r.method === 'tools/call') return 404;
		if (r.method === 'initialize') {
			opening.release();
			await finish.wait;
		}
	};
	const call = mcpStore.bindTool(a, name).execute({}, () => true);
	await opening.wait;
	await mcpStore.shutdown();
	finish.release();
	await expect(call).rejects.toThrow('configuration changed');
	expect(sessions('DELETE').sort()).toEqual([a + 2, b + 1]);
	expect(mcpStore.getConnections().size).toBe(0);
});

it('health checks recover the original server without affecting the sibling', async () => {
	intercept = r => r.method === 'tools/list' && r.session === b + 1 ? 404 : undefined;
	await mcpStore.runHealthCheck(servers[1]);
	expect(counts.get(b)).toBe(2);
	expect(streams.get(b + 1)!.signal.aborted).toBe(true);
	expect(streams.get(a + 1)!.signal.aborted).toBe(false);
	expect(sessions('DELETE')).toEqual([]);
});

it.each(['second 404', 'replacement failure'])('keeps a sibling call and approval live after %s', async reason => {
	const approval = chat([name], ['mcp:' + a]);
	await vi.waitFor(() => expect(agenticStore.getPendingPermissionRequest('chat')?.serverLabel).toBe('Materials (2)'));
	const started = barrier();
	const stop = barrier();
	const first = mcpStore.bindTool(a, name);
	const sibling = mcpStore.getExistingConnection(b);
	intercept = async r => {
		if (r.server === b && r.method === 'tools/call') {
			started.release();
			await stop.wait;
		}
		if (r.server === a && r.method === 'tools/call') return 404;
		if (reason === 'replacement failure' && r.server === a && r.method === 'initialize') return 503;
	};
	const inflight = mcpStore.bindTool(b, other).execute({}, () => true).then(r => r.content, () => 'aborted');
	await started.wait;
	try {
		await expect(first.execute({}, () => true)).rejects.toThrow();
		expect(mcpStore.getExistingConnection(a)).toBeUndefined();
		intercept = () => {};
		await Promise.all([mcpStore.ensureInitialized(), mcpStore.ensureInitialized()]);
	} finally {
		stop.release();
		agenticStore.resolvePermission('chat', ToolPermissionDecision.ONCE);
	}
	expect(await approval.done).toEqual({ handled: true });
	expect(await inflight).toBe(b + 1);
	expect(mcpStore.getExistingConnection(b)).toBe(sibling);
	expect(sessions('DELETE')).toEqual([]);
	expect(counts.get(b)).toBe(1);
	expect(counts.get(a)).toBe(reason === 'second 404' ? 3 : 2);
	expect(mcpStore.connectedServerNames).toEqual([a, b]);
	expect(sessions('tools/call').filter(id => id?.startsWith(b))).toEqual([b + 1, b + 1]);
	expect(first.available()).toBe(false);
	expect(toolsStore.selectTools(new Set(), new Set(), () => true).get(name)?.serverId).toBe(a);
});

it('does not repeatedly open a missing sibling on every preview read', async () => {
	const failed = mcpStore.bindTool(a, name);
	intercept = r => r.server === a && r.method === 'tools/call' ? 404 : undefined;
	await expect(failed.execute({}, () => true)).rejects.toThrow();
	intercept = r => r.server === a && r.method === 'initialize' ? 503 : undefined;
	const reads = async () => readInfo({ server: b, ref: 'a'.repeat(32) }, new AbortController().signal);
	expect((await reads()).text).toBe(b + 1);
	const attempts = sessions('initialize').length;
	expect((await reads()).text).toBe(b + 1);
	expect(sessions('initialize')).toHaveLength(attempts);
	expect(sessions('DELETE')).toEqual([]);
	intercept = () => {};
	await mcpStore.ensureInitialized();
	expect(mcpStore.getExistingConnection(a)).toBeDefined();
	expect(failed.available()).toBe(false);
});

async function openSocket(late?: number) {
	vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
	const sockets = { opened: 0, closed: [] as number[], release: () => {} };
	vi.stubGlobal('WebSocket', class {
		onopen?: () => void;
		onmessage?: (message: { data: string }) => void;
		onclose?: () => void;
		number = ++sockets.opened;
		constructor() { queueMicrotask(() => this.onopen?.()); }
		close() { sockets.closed.push(this.number); this.onclose?.(); }
		send(text: string) {
			const { id, method, params } = JSON.parse(text);
			if (id === undefined) return;
			const result = method === 'initialize'
				? { protocolVersion: params.protocolVersion, serverInfo: { name: 'ws', version: '1' }, capabilities: { tools: {} } }
				: { tools: [] };
			const respond = () => this.onmessage?.({ data: JSON.stringify({ jsonrpc: '2.0', id, result }) });
			if (this.number === late && method === 'tools/list') sockets.release = respond;
			else queueMicrotask(respond);
		}
	});
	fixture.config.mcpServers = JSON.stringify([{ ...servers[0], url: 'wss://chat.example/ws' }]);
	await mcpStore.ensureInitialized();
	return sockets;
}

it('ignores a WebSocket close callback from before a reset, but reconnects the current socket', async () => {
	const sockets = await openSocket();
	const staleClose = mcpStore.getExistingConnection(a)!.transport.onclose!;
	await mcpStore.shutdown();
	await mcpStore.ensureInitialized();
	const current = mcpStore.getExistingConnection(a)!;
	staleClose();
	await vi.advanceTimersByTimeAsync(1100);
	expect(sockets.opened).toBe(2);
	expect(mcpStore.getExistingConnection(a)).toBe(current);
	// Reset while the old connection is backing off. Its guard must not suppress a new owner.
	current.transport.onclose!();
	await mcpStore.shutdown();
	await mcpStore.ensureInitialized();
	const latest = mcpStore.getExistingConnection(a)!;
	latest.transport.onclose!();
	await vi.advanceTimersByTimeAsync(1100);
	expect(sockets.opened).toBe(4);
	expect(mcpStore.getExistingConnection(a)).not.toBe(latest);
});

it('reports a failed probe if the previously healthy session was dropped without a replacement', async () => {
	await mcpStore.runHealthCheck(servers[0]);
	expect(mcpStore.getHealthCheckState(a).status).toBe(HealthCheckStatus.SUCCESS);
	intercept = r => {
		if (r.method === 'tools/list' && r.server === a) return 404;
		if (r.method === 'initialize' && r.server === a) return 503;
	};
	await mcpStore.runHealthCheck(servers[0]);
	expect(mcpStore.getExistingConnection(a)).toBeUndefined();
	expect(mcpStore.getHealthCheckState(a).status).toBe(HealthCheckStatus.ERROR);
	expect(streams.get(b + 1)!.signal.aborted).toBe(false);
});

it.each(['clear', 'settings', 'newer check'])('ignores a delayed health rejection after %s', async change => {
	await mcpStore.runHealthCheck(servers[0]);
	const started = barrier();
	const finish = barrier();
	intercept = async r => {
		if (r.method !== 'tools/list') return;
		started.release();
		await finish.wait;
		return 404;
	};
	const previous = mcpStore.runHealthCheck(servers[0]);
	await started.wait;
	intercept = () => {};
	if (change === 'clear') mcpStore.clearHealthCheck(a);
	if (change === 'settings') fixture.config.mcpServers = JSON.stringify([servers[1]]);
	if (change === 'newer check') await mcpStore.runHealthCheck(servers[0]);
	finish.release();
	await previous;
	expect(mcpStore.getHealthCheckState(a).status).toBe(
		change === 'newer check' ? HealthCheckStatus.SUCCESS : HealthCheckStatus.IDLE);
	expect(counts.get(a)).toBe(1);
});

it('never transfers the approval for a retired session to a later initialization', async () => {
	const approval = chat([name]);
	await vi.waitFor(() => expect(agenticStore.getPendingPermissionRequest('chat')?.serverLabel).toBe('Materials (1)'));
	intercept = r => r.server === a && r.method === 'tools/call' ? 404 : undefined;
	await expect(mcpStore.bindTool(a, other).execute({}, () => true)).rejects.toThrow();
	intercept = () => {};
	await mcpStore.ensureInitialized();
	agenticStore.resolvePermission('chat', ToolPermissionDecision.ALWAYS_SERVER);
	expect(await approval.done).toEqual({ handled: true });
	expect(sessions('tools/call')).toEqual([a + 1, a + 2]);
	expect(permissionsStore.tools.size).toBe(0);
	expect(mcpStore.getToolServer(name)).toBe(a);
});

it('waits for ongoing recovery before publishing a second health check', async () => {
	await mcpStore.runHealthCheck(servers[0]);
	const opened = barrier();
	const finish = barrier();
	intercept = async r => {
		if (r.method === 'tools/list' && r.server === a) return 404;
		if (r.method === 'initialize' && r.server === a) {
			opened.release();
			await finish.wait;
			return 503;
		}
	};
	const first = mcpStore.runHealthCheck(servers[0]);
	await opened.wait;
	const second = mcpStore.runHealthCheck(servers[0]);
	finish.release();
	await Promise.all([first, second]);
	expect(mcpStore.getHealthCheckState(a).status).toBe(HealthCheckStatus.ERROR);
	expect(mcpStore.getExistingConnection(a)).toBeUndefined();
});

it.each([
	{ change: 'address', edit: { url: servers[1].url }, target: b, proxy: false, auth: null },
	{ change: 'headers', edit: { headers: '{"Authorization":"Bearer changed"}' }, target: a, proxy: false, auth: 'Bearer changed' },
	{ change: 'proxy', edit: { useProxy: true }, target: a, proxy: true, auth: null }
])('never probes the old connection after editing $change', async ({ edit, target, proxy, auth }) => {
	await mcpStore.runHealthCheck(servers[0]);
	expect(mcpStore.getHealthCheckState(a).status).toBe(HealthCheckStatus.SUCCESS);
	const updated = { ...servers[0], ...edit };
	fixture.config.mcpServers = JSON.stringify([updated, servers[1]]);
	requests.length = 0;
	expect(mcpStore.getHealthCheckState(a).status).toBe(HealthCheckStatus.IDLE);
	await mcpStore.runHealthCheck(servers[0]); // stale delayed save callback
	expect(requests).toHaveLength(0);
	await mcpStore.runHealthChecksForServers([updated]);
	expect(requests[0]).toMatchObject({ server: target, method: 'initialize', proxy, auth });
	expect(sessions('tools/list')).toEqual([target + 2]);
	expect(mcpStore.getHealthCheckState(a)).toMatchObject({
		status: HealthCheckStatus.SUCCESS, serverInfo: { name: target }
	});
	expect(streams.get(target + 2)!.signal.aborted).toBe(true);
});

it('does not reuse proxy authorization after the proxy credential changed', async () => {
	const proxy = { ...servers[0], useProxy: true };
	fixture.config.apiKey = 'first';
	fixture.config.mcpServers = JSON.stringify([proxy]);
	await mcpStore.ensureInitialized();
	await mcpStore.runHealthCheck(proxy);
	requests.length = 0;
	fixture.config.apiKey = 'second';
	await mcpStore.runHealthChecksForServers([proxy]);
	expect(requests[0]).toMatchObject({ method: 'initialize', proxy: true, auth: 'Bearer second' });
	expect(mcpStore.bindTool(a, name).available()).toBe(false);
	await mcpStore.ensureInitialized();
	await mcpStore.bindTool(a, name).execute({}, () => true);
	expect(requests.at(-1)).toMatchObject({ method: 'tools/call', auth: 'Bearer second' });
});

it.each(['address', 'headers', 'proxy', 'disabled', 'removed', 'clear', 'same'])(
	'publishes a cold probe only for the original settings after %s', async change => {
	await mcpStore.shutdown();
	const started = barrier();
	const finish = barrier();
	intercept = async r => {
		if (r.method !== 'tools/list') return;
		started.release();
		await finish.wait;
	};
	const probe = mcpStore.runHealthCheck(servers[0], true);
	await started.wait;
	if (change === 'clear') mcpStore.clearHealthCheck(a);
	if (change === 'removed') fixture.config.mcpServers = JSON.stringify([servers[1]]);
	else {
		const update = change === 'address' ? { url: servers[1].url }
			: change === 'headers' ? { headers: '{"Authorization":"Bearer new"}' }
			: change === 'proxy' ? { useProxy: true } : change === 'disabled' ? { enabled: false }
			: { displayName: 'Renamed' };
		fixture.config.mcpServers = JSON.stringify([{ ...servers[0], ...update }, servers[1]]);
	}
	finish.release();
	await probe;
	const keep = change === 'same';
	expect(mcpStore.getHealthCheckState(a).status).toBe(keep ? HealthCheckStatus.SUCCESS : HealthCheckStatus.IDLE);
	expect(mcpStore.getExistingConnection(a) !== undefined).toBe(keep);
	expect(streams.get(a + 2)!.signal.aborted).toBe(!keep);
});

it('allows previewing an unsaved disabled draft but never promotes it', async () => {
	const draft = { ...servers[0], id: 'LlamaUI-MCP-Server-preview-1', enabled: false };
	await mcpStore.runHealthCheck(draft);
	expect(mcpStore.getHealthCheckState(draft.id).status).toBe(HealthCheckStatus.SUCCESS);
	expect(mcpStore.getExistingConnection(draft.id)).toBeUndefined();
	expect(streams.get(a + 2)!.signal.aborted).toBe(true);
	fixture.config.mcpServers = JSON.stringify([...servers, { ...draft, url: servers[1].url }]);
	expect(mcpStore.getHealthCheckState(draft.id).status).toBe(HealthCheckStatus.IDLE);
	await mcpStore.runHealthCheck(mcpStore.getServerById(draft.id)!, true);
	expect(mcpStore.getHealthCheckState(draft.id)).toMatchObject({
		status: HealthCheckStatus.SUCCESS, serverInfo: { name: b }
	});
	expect(mcpStore.getExistingConnection(draft.id)).toBeUndefined();
	mcpStore.clearHealthCheck(draft.id);
});

it('uses the enabled saved settings when promoting the row from before the toggle', async () => {
	await mcpStore.shutdown();
	const row = { ...servers[0], enabled: false };
	fixture.config.mcpServers = JSON.stringify([row]);
	await mcpStore.runHealthCheck(row);
	expect(mcpStore.getExistingConnection(a)).toBeUndefined();
	fixture.config.mcpServers = JSON.stringify([servers[0]]);
	await mcpStore.runHealthCheck(row, true);
	expect(mcpStore.bindTool(a, name).available()).toBe(true);
});

it.each(['initial', 'recovery'])('never publishes a failed tools/list as an empty %s session', async mode => {
	if (mode === 'initial') await mcpStore.shutdown();
	else await mcpStore.runHealthCheck(servers[0]);
	intercept = r => {
		if (r.server !== a || r.method !== 'tools/list') return;
		return r.session === a + 1 ? 404 : 503;
	};
	if (mode === 'initial') await mcpStore.ensureInitialized();
	else await mcpStore.runHealthCheck(servers[0]);
	expect(mcpStore.getExistingConnection(a)).toBeUndefined();
	expect(streams.get(a + 2)!.signal.aborted).toBe(true);
	expect(sessions('DELETE')).toContain(a + 2);
	if (mode === 'initial') await mcpStore.runHealthCheck(servers[0], true);
	expect(mcpStore.getHealthCheckState(a).status).toBe(HealthCheckStatus.ERROR);
	expect(mcpStore.getToolServer(name)).toBe(b);
	const sibling = mcpStore.getExistingConnection(b);
	intercept = () => {};
	await mcpStore.runHealthCheck(servers[0], true);
	await mcpStore.ensureInitialized();
	expect(mcpStore.getExistingConnection(b)).toBe(sibling);
	expect(mcpStore.getToolServer(name)).toBe(a);
	expect(mcpStore.bindTool(a, name).available()).toBe(true);
});

it.each(['empty', 'resources'] as const)('accepts a valid %s server without assuming a discovery failure', async mode => {
	await mcpStore.shutdown();
	discovery = mode;
	requests.length = 0;
	await mcpStore.ensureInitialized();
	await mcpStore.runHealthCheck(servers[0]);
	expect(mcpStore.getExistingConnection(a)?.tools).toEqual([]);
	expect(mcpStore.getHealthCheckState(a)).toMatchObject({ status: HealthCheckStatus.SUCCESS, tools: [] });
	expect(sessions('tools/list')).toHaveLength(mode === 'empty' ? 3 : 0);
});

it.each(['removed', 'clear', 'draft saved'])('stops discovery after a delayed handshake when %s', async change => {
	await mcpStore.shutdown();
	const started = barrier();
	const finish = barrier();
	const target = change === 'draft saved'
		? { ...servers[0], id: 'LlamaUI-MCP-Server-preview-2', enabled: false }
		: servers[0];
	intercept = async r => {
		if (r.method !== 'initialize') return;
		started.release();
		await finish.wait;
	};
	const probe = mcpStore.runHealthCheck(target);
	await started.wait;
	if (change === 'clear') mcpStore.clearHealthCheck(a);
	if (change === 'removed') fixture.config.mcpServers = JSON.stringify([servers[1]]);
	if (change === 'draft saved') fixture.config.mcpServers = JSON.stringify([target]);
	finish.release();
	await probe;
	expect(mcpStore.getHealthCheckState(target.id).status).toBe(HealthCheckStatus.IDLE);
	expect(sessions('tools/list')).not.toContain(a + 2);
	expect(sessions('DELETE')).toContain(a + 2);
	expect(streams.get(a + 2)!.signal.aborted).toBe(true);
});

it('does not replace a newer probe when the old endpoint rejects a delayed request', async () => {
	const started = barrier();
	const finish = barrier();
	intercept = async r => {
		if (r.session !== a + 1 || r.method !== 'tools/list') return;
		started.release();
		await finish.wait;
		return 404;
	};
	const old = mcpStore.runHealthCheck(servers[0]);
	await started.wait;
	const updated = { ...servers[0], url: servers[1].url };
	fixture.config.mcpServers = JSON.stringify([updated, servers[1]]);
	await mcpStore.runHealthCheck(updated);
	finish.release();
	await old;
	expect(mcpStore.getHealthCheckState(a)).toMatchObject({
		status: HealthCheckStatus.SUCCESS, serverInfo: { name: b }
	});
	expect(counts.get(a)).toBe(1);
});

it('reports a failed live listing without treating it as a session 404', async () => {
	await mcpStore.runHealthCheck(servers[0]);
	intercept = r => r.method === 'tools/list' ? 503 : undefined;
	await mcpStore.runHealthCheck(servers[0]);
	expect(mcpStore.getHealthCheckState(a).status).toBe(HealthCheckStatus.ERROR);
	expect(counts.get(a)).toBe(1);
	expect(streams.get(b + 1)!.signal.aborted).toBe(false);
});

it('invalidates a cached success if tool recovery fails during discovery', async () => {
	await mcpStore.runHealthCheck(servers[0]);
	intercept = r => r.method === 'tools/call' ? 404 : r.method === 'tools/list' ? 503 : undefined;
	await expect(mcpStore.bindTool(a, name).execute({}, () => true)).rejects.toMatchObject({ code: 503 });
	expect(mcpStore.getExistingConnection(a)).toBeUndefined();
	expect(mcpStore.getHealthCheckState(a).status).not.toBe(HealthCheckStatus.SUCCESS);
	expect(sessions('tools/call')).toEqual([a + 1]);
	intercept = () => {};
	await mcpStore.ensureInitialized();
	expect(mcpStore.getToolServer(name)).toBe(a);
});

it('does not retain a cold connection or success after a network interruption during discovery', async () => {
	await mcpStore.shutdown();
	intercept = r => {
		if (r.method === 'tools/list') throw new TypeError('mock connection lost');
	};
	await mcpStore.runHealthCheck(servers[0], true);
	expect(mcpStore.getHealthCheckState(a).status).toBe(HealthCheckStatus.ERROR);
	expect(mcpStore.getExistingConnection(a)).toBeUndefined();
	expect(streams.get(a + 2)!.signal.aborted).toBe(true);
});

it('does not probe a deleted row from a delayed batch, including disabled rows', async () => {
	await mcpStore.shutdown();
	requests.length = 0;
	fixture.config.mcpServers = '[]';
	await mcpStore.runHealthChecksForServers([servers[0], { ...servers[1], enabled: false }]);
	expect(requests).toHaveLength(0);
});

it('does not publish an initialization that finished listing after its configuration changed', async () => {
	await mcpStore.shutdown();
	const started = barrier();
	const finish = barrier();
	intercept = async r => {
		if (r.server !== a || r.method !== 'tools/list') return;
		started.release();
		await finish.wait;
	};
	const pending = mcpStore.ensureInitialized();
	await started.wait;
	fixture.config.mcpServers = JSON.stringify([servers[1]]);
	finish.release();
	await pending;
	expect(mcpStore.getExistingConnection(a)).toBeUndefined();
	expect(streams.get(a + 2)!.signal.aborted).toBe(true);
	expect(mcpStore.getToolServer(name)).toBe(b);
});

it('withdraws an empty active list from the index, old bindings and subsequent selections', async () => {
	const withdrawn = mcpStore.bindTool(a, name);
	const sibling = mcpStore.bindTool(b, name);
	discovery = 'empty';
	await mcpStore.runHealthCheck(servers[0]);
	expect(mcpStore.getHealthCheckState(a)).toMatchObject({ status: HealthCheckStatus.SUCCESS, tools: [] });
	await expect(withdrawn.execute({}, () => true)).rejects.toThrow('no longer available');
	expect(sessions('tools/call')).toEqual([]);
	expect(withdrawn.available()).toBe(false);
	expect(mcpStore.getToolServer(name)).toBe(b);
	expect(toolsStore.selectTools(new Set(), new Set(), () => true).get(name)?.serverId).toBe(b);
	expect((await sibling.execute({}, () => true)).content).toBe(b + 1);
	discovery = 'tools';
	await mcpStore.runHealthCheck(servers[0]);
	expect(withdrawn.available()).toBe(false);
	expect(mcpStore.getToolServer(name)).toBe(a);
});

it('keeps identical definitions bound and replaces changed definitions after a live listing', async () => {
	const changed = mcpStore.bindTool(a, name);
	const unchanged = mcpStore.bindTool(a, other);
	discovery = 'revised';
	await mcpStore.runHealthCheck(servers[0]);
	const selected = toolsStore.selectTools(new Set(), new Set(), () => true);
	expect(changed.available()).toBe(false);
	expect(selected.get(name)?.definition.function.description).toBe('revised');
	expect(selected.get(extra)?.serverId).toBe(a);
	expect(mcpStore.getToolServer(extra)).toBe(a);
	expect((await unchanged.execute({}, () => true)).content).toBe(a + 1);
	expect(sessions('tools/call')).toEqual([a + 1]);
});

it('does not revive pending approval if an identical tool reappears after withdrawal', async () => {
	const { done } = chat([name]);
	await vi.waitFor(() => expect(agenticStore.getPendingPermissionRequest('chat')?.toolName).toBe(name));
	for (const mode of ['empty', 'tools'] as const) {
		discovery = mode;
		await mcpStore.runHealthCheck(servers[0]);
	}
	agenticStore.resolvePermission('chat', ToolPermissionDecision.ALWAYS_SERVER);
	expect(await done).toEqual({ handled: true });
	expect(sessions('tools/call')).toEqual([]);
	expect(permissionsStore.tools.size).toBe(0);
});

function notifyToolChange() {
	mcpStore.getExistingConnection(a)!.transport.onmessage!({ jsonrpc: '2.0', method: 'notifications/tools/list_changed' });
}

it.each(['notification', 'probe', 'notification first'])('keeps the newest list after a delayed %s race', async order => {
	const started = barrier();
	const finish = barrier();
	const old = mcpStore.bindTool(a, name);
	intercept = async r => {
		if (r.method !== 'tools/list') return;
		started.release();
		await finish.wait;
	};
	const delayed = order === 'notification first' ? notifyToolChange() : mcpStore.runHealthCheck(servers[0]);
	await started.wait;
	intercept = () => {};
	discovery = 'empty';
	try {
		if (order === 'notification') {
			notifyToolChange();
			await vi.waitFor(() => expect(mcpStore.getToolServer(name)).toBe(b));
		} else await mcpStore.runHealthCheck(servers[0]);
	} finally {
		finish.release();
		await delayed;
		await new Promise(resolve => setTimeout(resolve, 0));
	}
	expect(mcpStore.getHealthCheckState(a)).toMatchObject({ status: HealthCheckStatus.SUCCESS, tools: [] });
	expect(mcpStore.getToolServer(name)).toBe(b);
	expect(old.available()).toBe(false);
});

it('keeps the replacement listing when a previous session had a health request in flight', async () => {
	await mcpStore.runHealthCheck(servers[0]);
	const started = barrier();
	const finish = barrier();
	intercept = async r => {
		if (r.session !== a + 1) return;
		if (r.method === 'tools/call') return 404;
		if (r.method === 'tools/list') {
			started.release();
			await finish.wait;
		}
	};
	const probe = mcpStore.runHealthCheck(servers[0]);
	await started.wait;
	discovery = 'revised';
	try {
		await mcpStore.bindTool(a, other).execute({}, () => true);
	} finally {
		finish.release();
		await probe;
	}
	expect(mcpStore.getHealthCheckState(a)).toMatchObject({
		status: HealthCheckStatus.SUCCESS, tools: [{ name, description: 'revised' }, { name: other }, { name: extra }]
	});
	expect(mcpStore.getToolServer(extra)).toBe(a);
	expect(sessions('tools/call')).toEqual([a + 1, a + 2]);
});

it.each(['success', 'failure', 'cold'])('settles the management card if initialization races a delayed probe (%s)', async mode => {
	const updated = { ...servers[0], url: servers[1].url };
	if (mode === 'cold') await mcpStore.shutdown();
	fixture.config.mcpServers = JSON.stringify([updated]);
	const started = barrier();
	const finish = barrier();
	discovery = 'empty';
	intercept = async r => {
		if (r.method !== 'tools/list') return;
		if (r.session === b + 2) {
			started.release();
			await finish.wait;
		} else if (mode === 'failure') return 503;
	};
	const probe = mcpStore.runHealthCheck(updated);
	await started.wait;
	discovery = 'tools';
	try {
		expect(await mcpStore.ensureInitialized()).toBe(mode !== 'failure');
	} finally {
		finish.release();
		await probe;
	}
	if (mode === 'failure') {
		expect(mcpStore.getHealthCheckState(a).status).toBe(HealthCheckStatus.ERROR);
		expect(mcpStore.getExistingConnection(a)).toBeUndefined();
	} else {
		expect(mcpStore.getHealthCheckState(a)).toMatchObject({
			status: HealthCheckStatus.SUCCESS, serverInfo: { name: b }, tools: [{ name }, { name: other }]
		});
		expect(mcpStore.getToolServer(name)).toBe(a);
	}
	expect(streams.get(b + 2)!.signal.aborted).toBe(true);
	expect(counts.get(b)).toBe(3);
});

it.each(['success', 'failure'])('does not restore a cleared health state when recovery finishes (%s)', async outcome => {
	const started = barrier();
	const finish = barrier();
	intercept = async r => {
		if (r.method === 'tools/list' && r.session === a + 1) return 404;
		if (r.method === 'initialize') {
			started.release();
			await finish.wait;
			if (outcome === 'failure') return 503;
		}
	};
	const check = mcpStore.runHealthCheck(servers[0]);
	await started.wait;
	mcpStore.clearHealthCheck(a);
	finish.release();
	await check;
	expect(mcpStore.getHealthCheckState(a).status).toBe(HealthCheckStatus.IDLE);
	expect(!!mcpStore.getExistingConnection(a)).toBe(outcome === 'success');
});

it('applies list notifications to a connection originally promoted by a probe', async () => {
	await mcpStore.shutdown();
	await mcpStore.runHealthCheck(servers[0], true);
	const previous = mcpStore.bindTool(a, name);
	expect(previous.available()).toBe(true);
	discovery = 'empty';
	notifyToolChange();
	await vi.waitFor(() => expect(previous.available()).toBe(false));
	expect(mcpStore.getHealthCheckState(a)).toMatchObject({ status: HealthCheckStatus.SUCCESS, tools: [] });
	expect(mcpStore.findServerForTool(name)).toBeUndefined();
});

async function chatApproval(decision = ToolPermissionDecision.ALWAYS) {
	const before = sessions('tools/call').length;
	const { done } = chat([name]);
	await vi.waitFor(() => expect(!!agenticStore.getPendingPermissionRequest('chat') ||
		sessions('tools/call').length > before).toBe(true));
	const requested = !!agenticStore.getPendingPermissionRequest('chat');
	if (requested) agenticStore.resolvePermission('chat', decision);
	await done;
	return requested;
}

it.each(['always', 'server', 'settings'])('reconfirms only the changed user grant from %s', async source => {
	if (source === 'settings') permissionsStore.allowTool(key(a));
	else expect(await chatApproval(source === 'always' ? ToolPermissionDecision.ALWAYS :
		ToolPermissionDecision.ALWAYS_SERVER)).toBe(true);
	permissionsStore.allowTool(key(b));
	discovery = source === 'always' ? 'empty' : 'schema';
	await mcpStore.runHealthCheck(servers[0]);
	if (source === 'always') {
		discovery = 'tools';
		await mcpStore.runHealthCheck(servers[0]);
	}
	expect(permissionsStore.hasTool(key(b))).toBe(true);
	expect(permissionsStore.hasTool(key(a, other))).toBe(source === 'server');
	expect(await chatApproval()).toBe(true);
	expect(await chatApproval()).toBe(false);
});

it.each(['same', 'schema', 'failure'])('reconciles saved grants only after valid recovery (%s)', async mode => {
	permissionsStore.allowTools([key(a), key(a, other), key(b)]);
	discovery = mode === 'schema' ? 'schema' : 'tools';
	intercept = r => r.method === 'tools/call' && r.session === a + 1 ? 404 :
		r.method === 'tools/list' && mode === 'failure' ? 503 : undefined;
	await mcpStore.bindTool(a, other).execute({}, () => true).catch(() => {});
	expect(permissionsStore.hasTool(key(a))).toBe(mode !== 'schema');
	expect(permissionsStore.hasTool(key(a, other))).toBe(true);
	expect(permissionsStore.hasTool(key(b))).toBe(true);
});

it.each(['same', 'schema', 'address', 'secret', 'blank'])('checks saved approvals against the first valid listing after reload (%s)', async mode => {
	const first = mode === 'secret' ? { ...servers[0], headers: '{"Authorization":"Bearer private-123"}' }
		: mode === 'blank' ? { ...servers[0], headers: '  ' } : servers[0];
	fixture.config.mcpServers = JSON.stringify([first]);
	await mcpStore.ensureInitialized();
	permissionsStore.allowTool(key(a));
	expect(JSON.stringify([...storage])).not.toContain('private-123');
	expect(JSON.stringify([...storage])).not.toContain(first.url);
	await mcpStore.shutdown();
	permissionsStore.initialize();
	discovery = mode === 'schema' ? 'schema' : 'tools';
	if (mode === 'address') fixture.config.mcpServers = JSON.stringify([{ ...first, url: servers[1].url }]);
	await mcpStore.ensureInitialized();
	expect(permissionsStore.hasTool(key(a))).toBe(mode === 'same' || mode === 'blank');
});

it.each(['same', 'revoked', 'address'])('uses only an existing bootstrap grant for its managed endpoint (%s)', async mode => {
	await mcpStore.shutdown();
	storage.set(processedKey, JSON.stringify([key(a)]));
	storage.set('vastarmorai.v3.managedServerIds', JSON.stringify([a]));
	storage.set(allowedKey, JSON.stringify(mode === 'revoked' ? [] : [key(a)]));
	permissionsStore.initialize();
	if (mode === 'address') fixture.config.mcpServers = JSON.stringify([{ ...servers[0], url: servers[1].url }]);
	await mcpStore.ensureInitialized();
	expect(permissionsStore.hasTool(key(a))).toBe(mode === 'same');
	discovery = 'empty';
	await mcpStore.runHealthCheck(mcpStore.getServerById(a)!);
	discovery = 'tools';
	await mcpStore.runHealthCheck(mcpStore.getServerById(a)!);
	expect(permissionsStore.hasTool(key(a))).toBe(false);
	expect(storage.get(processedKey)).toBe(JSON.stringify([key(a)]));
});

it('does not revoke a new approval on an obsolete list response', async () => {
	const started = barrier();
	const finish = barrier();
	discovery = 'empty';
	intercept = async r => {
		if (r.method !== 'tools/list') return;
		started.release();
		await finish.wait;
	};
	const old = mcpStore.runHealthCheck(servers[0]);
	await started.wait;
	intercept = () => {};
	discovery = 'schema';
	await mcpStore.runHealthCheck(servers[0]);
	permissionsStore.allowTool(key(a));
	finish.release();
	await old;
	expect(permissionsStore.hasTool(key(a))).toBe(true);
});

it('uses the only tool change notification while the second server is still connecting', async () => {
	const { peer } = await peerWithRevision();
	await mcpStore.shutdown();
	const started = barrier();
	const finish = barrier();
	const connect = vi.spyOn(MCPService, 'connect');
	intercept = async r => {
		if (r.server !== b || r.method !== 'initialize') return;
		started.release();
		await finish.wait;
	};
	const initialized = mcpStore.ensureInitialized();
	await started.wait;
	const candidate = await connect.mock.results[0].value;
	peer.allowTools([key(a), key(b)]);
	changedAOnly = true;
	discovery = 'empty';
	candidate.transport.onmessage({ jsonrpc: '2.0', method: 'notifications/tools/list_changed' });
	await new Promise(resolve => setTimeout(resolve, 0));
	intercept = () => {};
	finish.release();
	await initialized;
	expect(sessions('tools/list').filter(id => id === a + 2)).toHaveLength(2);
	expect(storedApprovals()).toEqual([key(b)]);
	expect(mcpStore.getToolServer(name)).toBe(b);
	expect(mcpStore.bindTool(a, name).available()).toBe(false);
});

it.each([true, false])('updates only saved approvals from cold card refreshes (enabled=%s)', async enabled => {
	await mcpStore.shutdown();
	await mcpStore.runHealthCheck(servers[0]);
	permissionsStore.allowTools([key(a), key(a, other)]);
	discovery = 'single';
	await mcpStore.runHealthCheck({ ...servers[0], enabled: false, id: 'draft' });
	expect(permissionsStore.hasTool(key(a))).toBe(true);
	const saved = { ...servers[0], enabled };
	fixture.config.mcpServers = JSON.stringify([saved, servers[1]]);
	await mcpStore.runHealthCheck(saved);
	expect(permissionsStore.hasTool(key(a))).toBe(false);
	expect(permissionsStore.hasTool(key(a, other))).toBe(true);
	expect(JSON.parse(storage.get(allowedKey)!)).toEqual([key(a, other)]);
	expect(mcpStore.getExistingConnection(a)).toBeUndefined();
	expect(sessions('DELETE')).toContain(a + 4);
	mcpStore.clearHealthCheck('draft');
});

it.each(['cold', 'recovery'])('rechecks tool changes observed before %s publication', async mode => {
	if (mode === 'cold') await mcpStore.shutdown();
	const started = barrier();
	const finish = barrier();
	const prepare = permissionsStore.prepareMcp.bind(permissionsStore);
	vi.spyOn(permissionsStore, 'prepareMcp').mockImplementationOnce(async (...args) => {
		started.release();
		await finish.wait;
		return prepare(...args);
	});
	const connect = vi.spyOn(MCPService, 'connect');
	intercept = r => r.session === a + 1 && r.method === 'tools/list' ? 404 : undefined;
	const check = mcpStore.runHealthCheck(servers[0], true);
	await started.wait;
	const candidate = await connect.mock.results[0].value;
	discovery = 'single';
	candidate.transport.onmessage({ jsonrpc: '2.0', method: 'notifications/tools/list_changed' });
	await new Promise(resolve => setTimeout(resolve, 0));
	finish.release();
	await check;
	expect(mcpStore.bindTool(a, name).available()).toBe(false);
	expect(mcpStore.bindTool(a, other).available()).toBe(true);
	expect(sessions('tools/list').filter(id => id === a + 2)).toHaveLength(2);
});

it.each(['revoke', 'newer', 'endpoint'])('does not restore an approval across delayed validation (%s)', async action => {
	permissionsStore.allowTool(key(a));
	const started = barrier();
	const finish = barrier();
	const prepare = permissionsStore.prepareMcp.bind(permissionsStore);
	vi.spyOn(permissionsStore, 'prepareMcp').mockImplementationOnce(async (...args) => {
		started.release();
		await finish.wait;
		return prepare(...args);
	});
	discovery = 'schema';
	const check = mcpStore.runHealthCheck(servers[0]);
	await started.wait;
	try {
		expect(mcpStore.bindTool(a, name).available()).toBe(false);
		expect(mcpStore.bindTool(a, other).available()).toBe(true);
		if (action === 'revoke') permissionsStore.revokeTool(key(a));
		if (action === 'newer') {
			discovery = 'tools';
			await mcpStore.runHealthCheck(servers[0]);
		}
		if (action === 'endpoint') {
			fixture.config.mcpServers = JSON.stringify([{ ...servers[0], url: servers[1].url }]);
			await mcpStore.ensureInitialized();
			permissionsStore.allowTool(key(a));
		}
	} finally {
		finish.release();
		await check;
	}
	expect(permissionsStore.hasTool(key(a))).toBe(action !== 'revoke');
});

it.each(['complete', 'error'])('requires a complete paged listing to retire an approval (%s)', async outcome => {
	permissionsStore.allowTool(key(a));
	discovery = 'paged';
	let listed = 0;
	intercept = r => r.method === 'tools/list' && ++listed === 2 && outcome === 'error' ? 503 : undefined;
	await mcpStore.runHealthCheck(servers[0]);
	expect(listed).toBe(2);
	expect(permissionsStore.hasTool(key(a))).toBe(true);
	expect(mcpStore.getHealthCheckState(a).status).toBe(
		outcome === 'error' ? HealthCheckStatus.ERROR : HealthCheckStatus.SUCCESS);
});

it('does not persist an unscoped allow when writing its metadata fails', async () => {
	vi.spyOn(console, 'error').mockImplementation(() => {});
	const save = vi.spyOn(localStorage, 'setItem').mockImplementation((k, value) => {
		if (k !== allowedKey) throw new Error('denied');
		storage.set(k, value);
	});
	permissionsStore.allowTool(key(a));
	permissionsStore.revokeTool(key(b));
	save.mockRestore();
	expect(storage.get(allowedKey)).toBeUndefined();
	await mcpStore.shutdown();
	permissionsStore.initialize();
	await mcpStore.ensureInitialized();
	expect(permissionsStore.hasTool(key(a))).toBe(false);
});

it('does not give a moved endpoint an existing grant even if the tools look identical', async () => {
	discovery = 'revised';
	await mcpStore.runHealthCheck(servers[0]);
	permissionsStore.allowTool(key(a));
	fixture.config.mcpServers = JSON.stringify([{ ...servers[0], url: servers[1].url }]);
	await mcpStore.ensureInitialized();
	expect(permissionsStore.hasTool(key(a))).toBe(false);
	expect(await chatApproval()).toBe(true);
});

it('renders singular and plural details controls on the real server card', () => {
	const label = (names: string[]) => render(ToolsList, { props: { tools: names.map(name => ({ name })) } }).body;
	expect(label([name])).toContain('1 tool available · Show details');
	expect(label([name, other])).toContain('2 tools available · Show details');
});

it.each(['header', 'proxy', 'query'])('retains a sensitive %s approval only for the unchanged page context', async mode => {
	const configure = (secret: string) => {
		const server = mode === 'query' ? { ...servers[0], url: servers[0].url + '?token=' + secret }
			: mode === 'header' ? { ...servers[0], headers: JSON.stringify({ Authorization: secret }) }
			: { ...servers[0], useProxy: true };
		if (mode === 'proxy') fixture.config.apiKey = secret;
		fixture.config.mcpServers = JSON.stringify([server]);
	};
	configure('private-original');
	await mcpStore.ensureInitialized();
	permissionsStore.allowTool(key(a));
	const metadata = storage.get(allowedKey + '.mcp.v1')!;
	expect(JSON.parse(metadata)).toEqual([[key(a), a, 'session']]);
	await mcpStore.shutdown();
	await mcpStore.ensureInitialized();
	expect(permissionsStore.hasTool(key(a))).toBe(true);
	configure('private-updated');
	await mcpStore.ensureInitialized();
	expect(permissionsStore.hasTool(key(a))).toBe(false);
});

it('keeps unrelated settings and drops unreadable or explicitly revoked MCP grants', async () => {
	await mcpStore.shutdown();
	storage.set(allowedKey, JSON.stringify([key(a), 'custom:keep']));
	storage.set(allowedKey + '.mcp.v1', 'malformed');
	permissionsStore.initialize();
	await mcpStore.ensureInitialized();
	expect(permissionsStore.hasTool(key(a))).toBe(false);
	expect(permissionsStore.hasTool('custom:keep')).toBe(true);
	permissionsStore.allowTool(key(a));
	permissionsStore.revokeTool(key(a));
	await mcpStore.shutdown();
	permissionsStore.initialize();
	await mcpStore.ensureInitialized();
	expect(permissionsStore.hasTool(key(a))).toBe(false);
	expect(permissionsStore.hasTool('custom:keep')).toBe(true);
});

it('does not continue a paged tool listing after the endpoint changes', async () => {
	permissionsStore.allowTool(key(a));
	discovery = 'paged';
	let pages = 0;
	intercept = r => {
		if (r.method !== 'tools/list') return;
		pages++;
		fixture.config.mcpServers = JSON.stringify([{ ...servers[0], url: servers[1].url }]);
	};
	await mcpStore.runHealthCheck(servers[0]);
	expect(pages).toBe(1);
	expect(permissionsStore.hasTool(key(a))).toBe(true);
	expect(mcpStore.bindTool(a, name).available()).toBe(false);
});

const scopeKey = allowedKey + '.mcp.v1';
const storedApprovals = () => JSON.parse(storage.get(allowedKey) ?? '[]') as string[];
const storedScopes = () => new Map((JSON.parse(storage.get(scopeKey) ?? '[]') as string[][])
	.map(([id, , digest]) => [id, digest]));

function storageChanged(item: string | null, stale: string | null = null) {
	window.dispatchEvent(Object.assign(new Event('storage'), { key: item, newValue: stale, storageArea: localStorage }));
}

async function secondWindow() {
	const peer = new (permissionsStore.constructor as new () => typeof permissionsStore)();
	const home = window;
	vi.stubGlobal('window', Object.assign(new EventTarget(), { location: new URL(origin) }));
	peer.initialize();
	vi.stubGlobal('window', home);
	for (const server of servers) {
		const tools = mcpStore.getExistingConnection(server.id)!.tools;
		(await peer.prepareMcp(server.id, server, tools))();
	}
	return peer;
}

it('does not restore A when a stale window approves B before receiving the revocation', async () => {
	permissionsStore.allowTool(key(a));
	const peer = await secondWindow();
	expect(peer.hasTool(key(a))).toBe(true);
	permissionsStore.revokeTool(key(a));
	peer.allowTool(key(b));
	expect(storedApprovals()).toEqual([key(b)]);
	expect([...storedScopes().keys()]).toEqual([key(b)]);
	await mcpStore.shutdown();
	permissionsStore.initialize();
	await mcpStore.ensureInitialized();
	expect(permissionsStore.hasTool(key(a))).toBe(false);
	expect(permissionsStore.hasTool(key(b))).toBe(true);
});

it.each(['before', 'during'])('preserves B approved %s a cold listing that withdraws A', async order => {
	permissionsStore.allowTool(key(a));
	const peer = await secondWindow();
	await mcpStore.shutdown();
	const started = barrier();
	const finish = barrier();
	intercept = async r => {
		if (r.method !== 'tools/list') return;
		started.release();
		await finish.wait;
	};
	if (order === 'before') peer.allowTools([key(b), 'custom:other']);
	discovery = 'single';
	const pending = mcpStore.runHealthCheck(servers[0]);
	await started.wait;
	if (order === 'during') peer.allowTools([key(b), 'custom:other']);
	const fingerprint = storedScopes().get(key(b));
	finish.release();
	await pending;
	expect(new Set(storedApprovals())).toEqual(new Set([key(b), 'custom:other']));
	expect(storedScopes()).toEqual(new Map([[key(b), fingerprint]]));
	discovery = 'tools';
	permissionsStore.initialize();
	await mcpStore.ensureInitialized();
	expect(permissionsStore.hasTool(key(a))).toBe(false);
	expect(permissionsStore.hasTool(key(b))).toBe(true);
});

it('does not delete a different approval when a stale window explicitly revokes A', async () => {
	permissionsStore.allowTool(key(a));
	const peer = await secondWindow();
	peer.allowTool(key(b));
	const before = storedScopes().get(key(b));
	permissionsStore.revokeTool(key(a));
	expect(storedApprovals()).toEqual([key(b)]);
	expect(storedScopes()).toEqual(new Map([[key(b), before]]));
});

it('uses the latest saved value when storage events arrive out of order', async () => {
	permissionsStore.allowTool(key(a));
	const peer = await secondWindow();
	const old = storage.get(allowedKey)!;
	peer.revokeTool(key(a));
	storageChanged(scopeKey, 'stale');
	storageChanged(allowedKey, old);
	expect(permissionsStore.hasTool(key(a))).toBe(false);
	peer.allowTool(key(a));
	storageChanged(allowedKey, '[]');
	storageChanged(scopeKey, '[]');
	expect(permissionsStore.hasTool(key(a))).toBe(true);
	peer.revokeTool(key(a));
	storageChanged(allowedKey, old);
	expect(await chatApproval(ToolPermissionDecision.DENY)).toBe(true);
	expect(sessions('tools/call')).toEqual([]);
});

it.each([allowedKey, scopeKey, null])('honors removal of shared permissions (%s)', async item => {
	permissionsStore.allowTool(key(a));
	if (item === null) storage.clear();
	else storage.delete(item);
	storageChanged(item);
	expect(permissionsStore.hasTool(key(a))).toBe(false);
	await mcpStore.runHealthCheck(servers[0]);
	expect(permissionsStore.hasTool(key(a))).toBe(false);
	await mcpStore.shutdown();
	permissionsStore.initialize();
	await mcpStore.ensureInitialized();
	expect(permissionsStore.hasTool(key(a))).toBe(false);
});

it('keeps an unrelated remote grant when scoped metadata changes on a different tool', async () => {
	permissionsStore.allowTools([key(a), key(b)]);
	const peer = await secondWindow();
	const bDigest = storedScopes().get(key(b));
	discovery = 'schema';
	await mcpStore.runHealthCheck(servers[0]);
	permissionsStore.allowTool(key(a));
	const digest = storedScopes().get(key(a));
	peer.allowTool('custom:keep');
	expect(storedScopes()).toEqual(new Map([[key(a), digest], [key(b), bDigest]]));
	expect(peer.hasTool(key(a))).toBe(false);
	expect(peer.hasTool(key(b))).toBe(true);
});

it('checks a remote revocation at the permission gate before its event arrives', async () => {
	permissionsStore.allowTool(key(a));
	const peer = await secondWindow();
	peer.revokeTool(key(a));
	expect(await chatApproval(ToolPermissionDecision.DENY)).toBe(true);
	expect(sessions('tools/call')).toEqual([]);
});

it.each([true, false])('does not erase a newer scope during an old cold refresh (notified=%s)', async notified => {
	permissionsStore.allowTool(key(a));
	const peer = await secondWindow();
	const revised = mcpStore.getExistingConnection(a)!.tools.map(tool => ({ ...tool, description: 'new' }));
	await mcpStore.shutdown();
	const started = barrier();
	const finish = barrier();
	discovery = 'single';
	intercept = async r => {
		if (r.method !== 'tools/list') return;
		started.release();
		await finish.wait;
	};
	const pending = mcpStore.runHealthCheck(servers[0]);
	await started.wait;
	(await peer.prepareMcp(a, servers[0], revised))();
	peer.allowTool(key(a));
	const newer = storedScopes().get(key(a));
	if (notified) storageChanged(scopeKey);
	finish.release();
	await pending;
	expect(storedApprovals()).toEqual([key(a)]);
	expect(storedScopes().get(key(a))).toBe(newer);
	expect(permissionsStore.hasTool(key(a))).toBe(false);
});

it('does not restore an unscoped bootstrap key or its metadata after a concurrent revoke', async () => {
	await mcpStore.shutdown();
	storage.set(processedKey, JSON.stringify([key(a)]));
	storage.set('vastarmorai.v3.managedServerIds', JSON.stringify([a]));
	storage.set(allowedKey, JSON.stringify([key(a)]));
	permissionsStore.initialize();
	const peer = new (permissionsStore.constructor as new () => typeof permissionsStore)();
	peer.initialize();
	const started = barrier();
	const finish = barrier();
	intercept = async r => {
		if (r.method !== 'tools/list') return;
		started.release();
		await finish.wait;
	};
	const pending = mcpStore.runHealthCheck(servers[0]);
	await started.wait;
	peer.revokeTool(key(a));
	finish.release();
	await pending;
	expect(storedApprovals()).toEqual([]);
	expect(storedScopes().size).toBe(0);
	expect(permissionsStore.hasTool(key(a))).toBe(false);
});

it('keeps a session-only grant local while another window approves a different tool', async () => {
	const secured = { ...servers[0], headers: '{"Authorization":"Bearer temporary"}' };
	fixture.config.mcpServers = JSON.stringify([secured, servers[1]]);
	await mcpStore.ensureInitialized();
	permissionsStore.allowTool(key(a));
	const peer = await secondWindow();
	peer.allowTool(key(b));
	storageChanged(scopeKey);
	expect(peer.hasTool(key(a))).toBe(false);
	expect(permissionsStore.hasTool(key(a))).toBe(true);
	expect(permissionsStore.hasTool(key(b))).toBe(true);
});

it('does not revive a locally revoked permission when saving its removal fails', async () => {
	permissionsStore.allowTool(key(a));
	vi.spyOn(localStorage, 'setItem').mockImplementationOnce(() => { throw new Error('unavailable'); });
	permissionsStore.revokeTool(key(a));
	storageChanged(allowedKey);
	expect(permissionsStore.hasTool(key(a))).toBe(false);
	expect(await chatApproval(ToolPermissionDecision.DENY)).toBe(true);
});

it.each(['saved', 'always', 'server', 'once'])('rechecks saved permission before a replay (%s)', async choice => {
	if (choice === 'saved') permissionsStore.allowTool(key(a));
	const peer = await secondWindow();
	const started = barrier();
	const finish = barrier();
	intercept = async r => {
		if (r.method === 'tools/call' && r.session === a + 1) return 404;
		if (r.method === 'initialize') {
			started.release();
			await finish.wait;
		}
	};
	const { done } = chat([name]);
	if (choice !== 'saved') {
		await vi.waitFor(() => expect(agenticStore.getPendingPermissionRequest('chat')).toBeTruthy());
		agenticStore.resolvePermission('chat', choice === 'always' ? ToolPermissionDecision.ALWAYS :
			choice === 'server' ? ToolPermissionDecision.ALWAYS_SERVER : ToolPermissionDecision.ONCE);
	}
	await started.wait;
	peer.revokeTool(key(a));
	storageChanged(allowedKey);
	finish.release();
	await done;
	expect(sessions('tools/call')).toEqual(choice === 'once' ? [a + 1, a + 2] : [a + 1]);
});

it('closes a late WebSocket after a later reconnect succeeds and clears the attempt timer', async () => {
	const sockets = await openSocket(2);
	mcpStore.getExistingConnection(a)!.transport.onclose!();
	await vi.advanceTimersByTimeAsync(18_100);
	expect(sockets.opened).toBe(3);
	const current = mcpStore.getExistingConnection(a)!;
	sockets.release();
	await vi.advanceTimersByTimeAsync(1);
	expect.soft(sockets.closed).toContain(2);
	expect.soft(vi.getTimerCount()).toBe(0);
	await vi.advanceTimersByTimeAsync(16000);
	expect(sockets.opened).toBe(3);
	expect(mcpStore.getExistingConnection(a)).toBe(current);
});

const displayed = (server: string) => toolsStore.toolGroups.find(group => group.serverId === server)
	?.tools.map(entry => entry.definition.function.name) ?? [];

it('displays a cold listing for failed A alongside live B without binding cold tools', async () => {
	await mcpStore.shutdown();
	intercept = r => r.server === a && r.method === 'initialize' ? 503 : undefined;
	await mcpStore.ensureInitialized();
	expect(mcpStore.getExistingConnection(a)).toBeUndefined();
	expect(mcpStore.getExistingConnection(b)).toBeDefined();
	intercept = () => {};
	await mcpStore.runHealthCheck(servers[0]);
	expect(mcpStore.getHealthCheckState(a).status).toBe(HealthCheckStatus.SUCCESS);
	expect(displayed(a)).toEqual([name, other]);
	expect(displayed(b)).toEqual([name, other]);
	expect(toolsStore.selectTools(new Set(), new Set(), () => true).get(name)?.serverId).toBe(b);
});

it('hides stale A after an address change and displays only its new cold listing', async () => {
	const moved = { ...servers[0], url: servers[1].url };
	fixture.config.mcpServers = JSON.stringify([moved, servers[1]]);
	expect.soft(displayed(a)).toEqual([]);
	discovery = 'single';
	await mcpStore.runHealthCheck(moved);
	expect(displayed(a)).toEqual([other]);
	expect(displayed(b)).toEqual([name, other]);
	expect(toolsStore.selectTools(new Set(), new Set(), () => true).get(other)?.serverId).toBe(b);
});

it('preserves a binding and saved permission across object key reordering, but not array changes', async () => {
	discovery = 'ordered';
	await mcpStore.runHealthCheck(servers[0]);
	permissionsStore.allowTool(key(a));
	const route = mcpStore.bindTool(a, name);
	const previous = storedScopes().get(key(a));
	discovery = 'permuted';
	await mcpStore.runHealthCheck(servers[0]);
	expect.soft(route.available()).toBe(true);
	expect.soft(permissionsStore.hasTool(key(a))).toBe(true);
	expect.soft(storedScopes().get(key(a))).toBe(previous);
	await mcpStore.shutdown();
	permissionsStore.initialize();
	discovery = 'ordered';
	await mcpStore.ensureInitialized();
	expect(permissionsStore.hasTool(key(a))).toBe(true);
	const current = mcpStore.bindTool(a, name);
	discovery = 'reversed';
	await mcpStore.runHealthCheck(servers[0]);
	expect(current.available()).toBe(false);
	expect(permissionsStore.hasTool(key(a))).toBe(false);
});

it('migrates a prior exact JSON fingerprint only for an identical listing', async () => {
	const original = mcpStore.getExistingConnection(a)!.tools.find(tool => tool.name === name);
	const data = [a, origin, '/' + a + '/mcp', false, original];
	const old = await archiveDigest(new Blob([JSON.stringify(data)]));
	await mcpStore.shutdown();
	storage.set(allowedKey, JSON.stringify([key(a)]));
	storage.set(scopeKey, JSON.stringify([[key(a), a, old]]));
	permissionsStore.initialize();
	await mcpStore.ensureInitialized();
	expect(permissionsStore.hasTool(key(a))).toBe(true);
	expect(storedScopes().get(key(a))).not.toBe(old);
	discovery = 'schema';
	await mcpStore.runHealthCheck(servers[0]);
	expect(permissionsStore.hasTool(key(a))).toBe(false);
});

it('retires an unseen grant for the exact withdrawn tool during a cold refresh', async () => {
	const peer = await secondWindow();
	await mcpStore.shutdown();
	discovery = 'single';
	intercept = r => {
		if (r.method === 'tools/list') peer.allowTools([key(a), key(b)]);
	};
	await mcpStore.runHealthCheck(servers[0]);
	expect(storedApprovals()).toEqual([key(b)]);
	expect([...storedScopes().keys()]).toEqual([key(b)]);
});

async function blankPage() {
	const peer = await secondWindow();
	await mcpStore.shutdown();
	permissionsStore.initialize();
	expect(permissionsStore.tools.size).toBe(0);
	return peer;
}

for (const notified of [false, true]) {
	it.each(['single', 'schema', 'tools'] as const)(
		'checks approvals saved before the first %s listing on a blank page (event=' + notified + ')', async listing => {
			const peer = await blankPage();
			peer.allowTools([key(a), key(a, other), key(b)]);
			if (notified) storageChanged(scopeKey);
			expect(permissionsStore.hasTool(key(a))).toBe(false);
			const before = storedScopes();
			discovery = listing;
			await mcpStore.runHealthCheck(servers[0]);
			if (listing !== 'tools') before.delete(key(a));
			expect(storedScopes()).toEqual(before);
			expect(storedApprovals()).toEqual([...before.keys()]);
			expect(permissionsStore.hasTool(key(a, other))).toBe(true);
			expect(permissionsStore.hasTool(key(a))).toBe(listing === 'tools');
			discovery = 'tools';
			permissionsStore.initialize();
			await mcpStore.ensureInitialized();
			expect(permissionsStore.hasTool(key(a))).toBe(listing === 'tools');
			expect(permissionsStore.hasTool(key(b))).toBe(true);
		}
	);

	it('does not overwrite new or revised approvals with a delayed first listing (event=' + notified + ')', async () => {
		const revised = mcpStore.getExistingConnection(a)!.tools.map(tool =>
			tool.name === name ? { ...tool, description: 'revised' } : tool);
		const peer = await blankPage();
		peer.allowTool(key(a));
		if (notified) storageChanged(allowedKey);
		const started = barrier();
		const finish = barrier();
		discovery = 'empty';
		intercept = async r => {
			if (r.method !== 'tools/list') return;
			started.release();
			await finish.wait;
		};
		const pending = mcpStore.runHealthCheck(servers[0]);
		await started.wait;
		(await peer.prepareMcp(a, servers[0], revised))();
		peer.allowTools([key(a), key(a, other), key(b)]);
		if (notified) storageChanged(scopeKey);
		const saved = storedScopes();
		expect(saved.size).toBe(3);
		finish.release();
		await pending;
		expect(storedScopes()).toEqual(saved);
		expect(storedApprovals()).toEqual([...saved.keys()]);
		expect(permissionsStore.hasTool(key(a))).toBe(false);
		discovery = 'revised';
		await mcpStore.runHealthCheck(servers[0]);
		expect(permissionsStore.hasTool(key(a))).toBe(true);
		expect(permissionsStore.hasTool(key(a, other))).toBe(true);
	});
}

it('also retires an obsolete shared grant on the first active handshake', async () => {
	const peer = await blankPage();
	peer.allowTools([key(a), key(b)]);
	fixture.config.mcpServers = JSON.stringify([servers[0]]);
	discovery = 'single';
	await mcpStore.ensureInitialized();
	expect(storedApprovals()).toEqual([key(b)]);
	expect([...storedScopes().keys()]).toEqual([key(b)]);
});


it('checks the current pre-probe scope even if an unconfirmed older scope was loaded at startup', async () => {
	const tools = mcpStore.getExistingConnection(a)!.tools;
	const peer = await secondWindow();
	peer.allowTool(key(a));
	await mcpStore.shutdown();
	permissionsStore.initialize();
	const revised = tools.map(tool => ({ ...tool, description: 'revised' }));
	(await peer.prepareMcp(a, servers[0], revised))();
	peer.allowTools([key(a), key(b)]);
	discovery = 'empty';
	await mcpStore.runHealthCheck(servers[0]);
	expect(storedApprovals()).toEqual([key(b)]);
	expect([...storedScopes().keys()]).toEqual([key(b)]);
});

it('does not retire a pre-probe scope after failed discovery on a blank page', async () => {
	const peer = await blankPage();
	peer.allowTools([key(a), key(b)]);
	const before = storedScopes();
	intercept = r => r.method === 'tools/list' ? 503 : undefined;
	await mcpStore.runHealthCheck(servers[0]);
	expect(storedScopes()).toEqual(before);
	expect(storedApprovals()).toEqual([key(a), key(b)]);
	expect(permissionsStore.hasTool(key(a))).toBe(false);
});

async function peerWithRevision() {
	const peer = await secondWindow();
	discovery = 'revised';
	const revised = await MCPService.listTools(mcpStore.getExistingConnection(a)!);
	(await peer.prepareMcp(a, servers[0], revised))();
	discovery = 'tools';
	return { peer, revised };
}

for (const mode of ['active', 'active without A', 'cold', 'cold after reload']) {
	for (const event of [true, false]) {
		it.each(['single', 'schema', 'revised'] as const)(
			'checks a peer approval against %s (' + mode + ', event=' + event + ')', async listing => {
				const { peer } = await peerWithRevision();
				if (mode === 'active without A') {
					discovery = 'single';
					await mcpStore.runHealthCheck(servers[0]);
				}
				if (mode.startsWith('cold')) await mcpStore.shutdown();
				if (mode === 'cold after reload') permissionsStore.initialize();
				peer.allowTools([key(a), key(a, other), key(b)]);
				if (event) storageChanged(scopeKey);
				expect(permissionsStore.hasTool(key(a))).toBe(false);
				const before = storedScopes();
				expect(before.size).toBe(3);
				discovery = listing;
				await mcpStore.runHealthCheck(servers[0]);
				if (listing !== 'revised') before.delete(key(a));
				expect(storedScopes()).toEqual(before);
				expect(storedApprovals()).toEqual([...before.keys()]);
				expect(permissionsStore.hasTool(key(a, other))).toBe(true);
				discovery = 'revised';
				await mcpStore.runHealthCheck(servers[0]);
				expect(permissionsStore.hasTool(key(a))).toBe(listing === 'revised');
			}
		);
	}
}

for (const mode of ['active', 'cold']) {
	it.each(['new', 'changed', 'original', 'revoked'])('protects a %s peer approval during a delayed ' + mode + ' list', async action => {
		const original = mcpStore.getExistingConnection(a)!.tools;
		const { peer } = await peerWithRevision();
		if (mode === 'cold') await mcpStore.shutdown();
		if (action !== 'new') peer.allowTool(key(a));
		const started = barrier();
		const finish = barrier();
		discovery = 'empty';
		intercept = async r => {
			if (r.method !== 'tools/list') return;
			started.release();
			await finish.wait;
		};
		const pending = mcpStore.runHealthCheck(servers[0]);
		await started.wait;
		intercept = () => {};
		if (action === 'changed') {
			discovery = 'schema';
			const changed = [{ name, description: a, inputSchema: { type: 'object' as const, properties: { query: { type: 'string' } } } }];
			(await peer.prepareMcp(a, servers[0], changed))();
		} else if (action === 'original') {
			discovery = 'tools';
			(await peer.prepareMcp(a, servers[0], original))();
		} else discovery = 'revised';
		if (action === 'new') peer.allowTool(key(a, extra));
		if (action === 'revoked') peer.revokeTool(key(a));
		else peer.allowTool(key(a));
		peer.allowTool(key(b));
		storageChanged(scopeKey);
		const saved = storedScopes();
		expect(saved.has(key(a))).toBe(action !== 'revoked');
		expect(saved.has(key(a, extra))).toBe(action === 'new');
		finish.release();
		await pending;
		expect(storedScopes()).toEqual(saved);
		expect(storedApprovals()).toEqual([...saved.keys()]);
		expect(permissionsStore.hasTool(key(a))).toBe(false);
		await mcpStore.runHealthCheck(servers[0]);
		expect(permissionsStore.hasTool(key(a))).toBe(action !== 'revoked');
	});
}

it.each(['active', 'cold', 'blank', 'reloaded'])('migrates a matching peer legacy digest on the %s page', async mode => {
	const { peer, revised } = await peerWithRevision();
	if (mode !== 'active') await mcpStore.shutdown();
	if (mode === 'blank') permissionsStore.initialize();
	peer.allowTools([key(a), key(b)]);
	const canonical = storedScopes();
	const data = [a, origin, '/' + a + '/mcp', false, revised.find(tool => tool.name === name)];
	const old = await archiveDigest(new Blob([JSON.stringify(data)]));
	expect(old).not.toBe(canonical.get(key(a)));
	storage.set(scopeKey, JSON.stringify([[key(a), a, old], [key(b), b, canonical.get(key(b))]]));
	if (mode === 'reloaded') permissionsStore.initialize();
	else storageChanged(scopeKey);
	discovery = 'revised';
	await mcpStore.runHealthCheck(servers[0]);
	expect(permissionsStore.hasTool(key(a))).toBe(true);
	expect(storedScopes()).toEqual(canonical);
	expect(storedApprovals()).toEqual([key(a), key(b)]);
});

