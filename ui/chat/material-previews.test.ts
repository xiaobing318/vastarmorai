import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { crc32, deflateSync } from 'node:zlib';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { StreamableHTTPClientTransport } from '@modelcontextprotocol/sdk/client/streamableHttp.js';
import type { MCPConnection } from '$lib/types/mcp';
import {
	configureMaterialReads, materialTransport, prioritizeTool, readImage, readInfo, toolPreviews
} from '$lib/services/material-previews';

const origin = 'https://chat.example';
const server = 'vastarmorai-mcp-materials';
const url = origin + '/' + server + '/mcp';
const item = { server, ref: 'a'.repeat(32) };
const heading = { source: 'official', kind: 'pdf', page: 4, caption: 'Synthetic page' };
const info = { ...heading, width: 2048, height: 1536, tileSize: 1024 };
const metadata = {
	content: [{ type: 'text', text: 'Answer' }],
	_meta: { 'vastarmorai/previews': { version: 1, items: [{ ref: item.ref, ...heading }] } }
};
const png = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aFekAAAAASUVORK5CYII=';

// Valid 16-bit RGB tile just below the binary limit, with a near-8-MiB SSE event.
function largeTile() {
	function chunk(type: string, body: Buffer) {
		const out = Buffer.alloc(12 + body.length);
		out.writeUInt32BE(body.length);
		out.write(type, 4);
		body.copy(out, 8);
		out.writeUInt32BE(crc32(out.subarray(4, -4)), out.length - 4);
		return out;
	}
	const header = Buffer.alloc(13);
	header.writeUInt32BE(1024);
	header.writeUInt32BE(1022, 4);
	header.set([16, 2], 8);
	const rows = Buffer.alloc((1 + 6 * 1024) * 1022);
	return Buffer.concat([
		Buffer.from('89504e470d0a1a0a', 'hex'), chunk('IHDR', header),
		chunk('IDAT', deflateSync(rows, { level: 0 })), chunk('IEND', Buffer.alloc(0))
	]);
}
const signal = new AbortController().signal;
beforeEach(() => {
	vi.stubGlobal('window', { location: { origin }, __vastarmoraiMaterials: [{ id: server, url }] });
});
afterEach(() => { vi.unstubAllGlobals(); });

function response(body: string | null, init: ResponseInit = {}, redirected = false) {
	return Object.defineProperties(new Response(body, init), {
		url: { value: url }, redirected: { value: redirected }
	});
}

function fake(readResource = vi.fn(), target = url, proxy = false) {
	const transport = materialTransport(server, new URL(target), proxy, fetch, () => ({}));
	const connection = {
		serverName: server, transport, client: { transport, readResource }
	} as unknown as MCPConnection;
	configureMaterialReads({ ready: async () => true, get: () => connection, recover: async () => false });
	return connection;
}

it('trusts the live managed transport, never a name, proxy, alias or fallback', async () => {
	const connection = fake();
	expect(toolPreviews(connection, metadata)).toEqual([item]);
	for (const other of [
		fake(vi.fn(), url, true), fake(vi.fn(), url + '?proxy'),
		fake(vi.fn(), 'https://elsewhere.example/mcp'),
		{ ...connection, serverName: server + '-2' }, { ...connection, client: fake().client }
	]) expect(toolPreviews(other, metadata)).toBeUndefined();
	for (const structuredContent of [{ safeAnswer: 'Only this answer' }, { responseMode: 'metadata_only' }]) {
		expect(toolPreviews(connection, { ...metadata, structuredContent })).toBeNull();
	}
	window.__vastarmoraiMaterials = [];
	expect(toolPreviews(connection, metadata)).toBeUndefined();
	await expect(readInfo(item, signal)).rejects.toMatchObject({ name: 'PreviewUnavailable' });
});

it('refuses redirects and non-matching request destinations', async () => {
	const send = vi.fn(async () => response(null, {}, true));
	const guard = materialTransport(server, new URL(url), false, send, f => f);
	await expect(guard(url)).rejects.toMatchObject({ name: 'PreviewUnavailable' });
	await expect(guard(url + '/fallback')).rejects.toMatchObject({ name: 'PreviewUnavailable' });
	expect(send).toHaveBeenCalledOnce();
});

it('uses the original SDK session for SSE resources, honors 429 and never caches old bytes', async () => {
	const client = new Client({ name: 'test', version: '1' });
	const target = new URL(url);
	const requests: string[] = [];
	const tile = largeTile();
	let busy = true;
	const transport = materialTransport(server, target, false, async (input, init) => {
		expect(String(input)).toBe(url);
		expect(init).toMatchObject({ redirect: 'error', cache: 'no-store', mode: 'same-origin' });
		if (init?.method === 'GET') return response(null, { status: 405 });
		const { id, method, params } = JSON.parse(String(init?.body));
		if (method === 'notifications/initialized') return response(null, { status: 202 });
		if (method === 'initialize') {
			return response(JSON.stringify({ id, jsonrpc: '2.0', result: {
				protocolVersion: params.protocolVersion, serverInfo: { name: 'Materials', version: '1' },
				capabilities: { resources: {}, tools: {} }
			} }), { headers: { 'Content-Type': 'application/json', 'mcp-session-id': 'managed' } });
		}
		expect(new Headers(init?.headers).get('mcp-session-id')).toBe('managed');
		const { uri } = params;
		if (method === 'resources/read') {
			requests.push(uri);
			if (busy) {
				busy = false;
				return response(null, { status: 429, headers: { 'Retry-After': '0' } });
			}
		}
		const result = method === 'tools/call' ? metadata : { contents: [
			uri.endsWith('/info') ? { uri, mimeType: 'application/json', text: JSON.stringify(info) }
				: { uri, mimeType: 'image/png', blob: tile.toString('base64') }
		] };
		return response('event: message\ndata: ' + JSON.stringify({ id, jsonrpc: '2.0', result }) + '\n\n',
			{ headers: { 'Content-Type': 'text/event-stream' } });
	}, send => new StreamableHTTPClientTransport(target, { fetch: send }));
	const connection = { client, serverName: server, transport } as MCPConnection;
	try {
		await client.connect(transport);
		configureMaterialReads({ ready: async () => true, get: () => connection, recover: async () => false });
		const result = await client.callTool({ name: 'get_products_info', arguments: {} });
		expect(toolPreviews(connection, result)).toEqual([item]);
		expect(JSON.stringify(result.content)).not.toContain(item.ref);
		expect(await readInfo(item, signal)).toEqual(info);
		const received = await readImage(item, signal, 1, 0);
		expect(received.type).toBe('image/png');
		expect(Buffer.from(await received.arrayBuffer()).equals(tile)).toBe(true);
		expect(await readInfo(item, signal)).toEqual(info);
		expect(requests).toEqual(['info', 'info', 'tile/1/0', 'info'].map(p => 'vastarmorai://preview/' + item.ref + '/' + p));
	} finally {
		await client.close();
	}
});

it('rejects wrong URIs, missing pages, malformed tables, oversized images and invalid coordinates', async () => {
	const read = vi.fn();
	fake(read);
	const expired = { name: 'PreviewUnavailable' };
	await expect(readImage(item, signal, 32, 1)).rejects.toMatchObject(expired);
	await expect(readImage(item, signal, 1)).rejects.toMatchObject(expired);
	await expect(readInfo({ ...item, ref: '../file' }, signal)).rejects.toMatchObject(expired);
	expect(read).not.toHaveBeenCalled();
	const uri = 'vastarmorai://preview/' + item.ref + '/info';
	for (const data of [{ ...info, page: 0 }, { ...info, width: 32769 },
		{ ...heading, kind: 'table', columns: ['Value', 'Unit'], rows: [['1']] }]) {
		read.mockResolvedValueOnce({ contents: [{ uri, mimeType: 'application/json', text: JSON.stringify(data) }] });
		await expect(readInfo(item, signal)).rejects.toMatchObject(expired);
	}
	read.mockResolvedValueOnce({ contents: [{ uri, mimeType: 'image/png', blob: png }] });
	await expect(readImage(item, signal)).rejects.toMatchObject(expired);
	read.mockRejectedValueOnce({ code: -32002 });
	await expect(readInfo(item, signal)).rejects.toMatchObject(expired);
	read.mockRejectedValueOnce({ code: -32000 });
	await expect(readInfo(item, signal)).rejects.toMatchObject({ name: 'Error' });
});

it('rechecks transport after session recovery and blocks untrusted replacements', async () => {
	const read = vi.fn().mockRejectedValue({ code: 404 });
	const backup = vi.fn();
	const bad = fake(backup, url, true);
	let current = fake(read);
	configureMaterialReads({ ready: async () => true, get: () => current, recover: async () => {
		current = bad;
		return true;
	} });
	await expect(readInfo(item, signal)).rejects.toMatchObject({ name: 'PreviewUnavailable' });
	expect(backup).not.toHaveBeenCalled();
});

it('serializes reads, lets tools preempt them and drops cancelled work', async () => {
	const events: string[] = [];
	let started!: () => void;
	const first = new Promise<void>(resolve => { started = resolve; });
	const read = vi.fn(async ({ uri }, options) => {
		if (!events.length) {
			events.push('active');
			started();
			await new Promise((_, reject) => options.signal.addEventListener('abort', () => reject(options.signal.reason)));
		}
		events.push('resumed');
		return { contents: [{ uri, mimeType: 'application/json', text: JSON.stringify(info) }] };
	});
	const connection = fake(read);
	const a = readInfo(item, signal);
	await first;
	const stop = new AbortController();
	const b = expect(readInfo(item, stop.signal)).rejects.toMatchObject({ name: 'AbortError' });
	stop.abort();
	await prioritizeTool(connection, async () => { events.push('foreground'); });
	expect(await a).toEqual(info);
	await b;
	expect(events).toEqual(['active', 'foreground', 'resumed']);
});
