/** Only the gateway bootstrap may nominate a managed Materials endpoint. */
import type { MCPConnection } from '$lib/types/mcp';

declare global {
	interface Window {
		__vastarmoraiMaterials?: Array<{ id: string; url: string }>;
	}
}

export type PreviewItem = { server: string; ref: string };
export type PreviewInfo = {
	kind: 'image' | 'pdf' | 'table' | 'text';
	source: 'official' | 'knowledge';
	caption: string;
	page?: number;
	width?: number;
	height?: number;
	text?: string;
	columns?: string[];
	rows?: string[][];
};

const root = 'vastarmorai://preview/';
const maxEncoded = 8 * 1024 * 1024;
const validRef = (ref: unknown): ref is string => typeof ref === 'string' && /^[a-f0-9]{32}$/.test(ref);
const record = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v);
const positive = (n: unknown): n is number => typeof n === 'number' && Number.isSafeInteger(n) && n > 0;
const unavailable = () => Object.assign(new Error('Preview expired'), { name: 'PreviewUnavailable' });
const retry = () => new Error('Preview temporarily unavailable');

function endpoint(server: string) {
	if (typeof window === 'undefined' || typeof server !== 'string' || server.length > 64 ||
		!/^vastarmorai-mcp-[a-z0-9]+(?:-[a-z0-9]+)*$/.test(server)) return;
	const url = window.location.origin + '/' + server + '/mcp';
	const managed = window.__vastarmoraiMaterials;
	if (Array.isArray(managed) && managed.some(entry => entry?.id === server && entry.url === url)) return url;
}

type Link = { server: string; url: string; reading?: { uri: string; signal: AbortSignal } };
const links = new WeakMap<object, Link>();

export function isMaterialTransport(transport: object) {
	return links.has(transport);
}

function pinned(connection: MCPConnection) {
	const link = links.get(connection.transport);
	if (link && connection.client.transport === connection.transport &&
		link.server === connection.serverName && link.url === endpoint(link.server)) return link;
}

function delay(ms: number, signal?: AbortSignal | null) {
	return new Promise<void>((resolve, reject) => {
		signal?.throwIfAborted();
		const cancel = () => { clearTimeout(timer); reject(signal?.reason); };
		const timer = setTimeout(() => {
			signal?.removeEventListener('abort', cancel);
			resolve();
		}, ms);
		signal?.addEventListener('abort', cancel, { once: true });
	});
}

function retryDelay(value: string | null) {
	const ms = !value ? 500 : /^\d+$/.test(value) ? Number(value) * 1000 : Date.parse(value) - Date.now();
	return Number.isFinite(ms) ? Math.max(100, ms) : 500;
}

// Pin the actual StreamableHTTP transport. Alternate connections, proxy fallbacks and
// redirected responses cannot inherit a server's authority by reusing its name.
export function materialTransport<T extends object>(server: string, target: URL, proxy: boolean,
	send: typeof fetch, create: (guard: typeof fetch) => T): T {
	const url = endpoint(server);
	if (!url || proxy || target.href !== url) return create(send);
	const link: Link = { server, url };
	const transport = create(async (input, init) => {
		const actual = input instanceof Request ? input.url : String(input);
		if (actual !== url || endpoint(server) !== url) throw unavailable();
		const body = init?.body;
		let signal = init?.signal;
		if (typeof body === 'string' && body.includes('resources/read')) {
			const request = JSON.parse(body);
			if (request.method === 'resources/read' && String(request.params?.uri).startsWith(root)) {
				if (!link.reading || request.params.uri !== link.reading.uri) throw unavailable();
				signal = signal ? AbortSignal.any([signal, link.reading.signal]) : link.reading.signal;
			}
		}

		for (let attempt = 0; ; attempt++) {
			signal?.throwIfAborted();
			const response = await send(input, {
				...init, signal, redirect: 'error', mode: 'same-origin', cache: 'no-store'
			});
			if (response.redirected || response.url !== url) {
				await response.body?.cancel();
				throw unavailable();
			}
			if (response.status !== 429 || attempt >= 2) return response;
			const wait = retryDelay(response.headers.get('Retry-After'));
			// Never retry sooner than requested, or hold a slot through a long backoff.
			if (wait > 3000) return response;
			await response.body?.cancel();
			await delay(wait, signal);
		}
	});
	links.set(transport, link);
	return transport;
}

function descriptor(data: Record<string, unknown>) {
	return typeof data.kind === 'string' && ['image', 'pdf', 'table', 'text'].includes(data.kind) &&
		(data.source === 'knowledge' || data.source === 'official') &&
		typeof data.caption === 'string' && data.caption.length <= 512 &&
		(data.page === undefined || positive(data.page) && data.page < 2 ** 31) &&
		(data.kind !== 'pdf' || positive(data.page));
}

/** null vetoes the entire turn, even if another tool returned previews. */
export function toolPreviews(connection: MCPConnection, result: unknown): PreviewItem[] | null | undefined {
	if (!pinned(connection) || !record(result)) return;
	const facts = result.structuredContent;
	if (record(facts) && (facts.safeAnswer || facts.responseMode)) return null;
	if (result.isError || !record(result._meta)) return;
	const manifest = result._meta['vastarmorai/previews'];
	if (!record(manifest) || manifest.version !== 1 || !Array.isArray(manifest.items) ||
		manifest.items.length > 12) return;
	const items: PreviewItem[] = [];
	for (const item of manifest.items) {
		if (!record(item) || !descriptor(item) || !validRef(item.ref)) return;
		items.push({ server: connection.serverName, ref: item.ref });
	}
	return items;
}

type Connections = {
	ready: () => Promise<boolean>;
	get: (server: string) => MCPConnection | undefined;
	recover: (connection: MCPConnection, error: unknown) => Promise<boolean>;
};
let connections: Connections;
export function configureMaterialReads(active: Connections) {
	connections = active;
}

let serial = Promise.resolve();
let foreground = 0;
let activeRead: AbortController | undefined;

export async function prioritizeTool<T>(connection: MCPConnection, execute: () => Promise<T>) {
	if (!pinned(connection)) return execute();
	foreground++;
	activeRead?.abort();
	try {
		return await execute();
	} finally {
		foreground--;
	}
}

async function resource(item: PreviewItem, part: string, signal: AbortSignal) {
	signal.throwIfAborted();
	if (!validRef(item.ref) || !endpoint(item.server)) throw unavailable();
	const uri = root + item.ref + '/' + part;
	if (!await connections.ready()) throw retry();
	let recovered = false;
	for (;;) {
		while (foreground) await delay(50, signal);
		signal.throwIfAborted();
		const conn = connections.get(item.server);
		if (!conn) throw retry();
		const link = pinned(conn);
		if (!link || link.server !== item.server) throw unavailable();
		const preempt = activeRead = new AbortController();
		const combined = AbortSignal.any([signal, preempt.signal, AbortSignal.timeout(12_000)]);
		link.reading = { uri, signal: combined };
		try {
			const { contents } = await conn.client.readResource({ uri }, { signal: combined, timeout: 12_000 });
			combined.throwIfAborted();
			if (connections.get(item.server) !== conn || pinned(conn) !== link ||
				contents.length !== 1 || contents[0].uri !== uri) throw unavailable();
			return contents[0];
		} catch (error) {
			signal.throwIfAborted();
			if (preempt.signal.aborted) continue;
			if (record(error) && (error.code === -32002 || error.name === 'PreviewUnavailable')) throw unavailable();
			if (recovered || !await connections.recover(conn, error)) throw retry();
			recovered = true;
		} finally {
			activeRead = undefined;
			link.reading = undefined;
		}
	}
}

function read(item: PreviewItem, part: string, signal: AbortSignal) {
	const next = serial.then(() => resource(item, part, signal));
	serial = next.then(() => {}, () => {});
	return next;
}

const strings = (value: unknown): value is string[] =>
	Array.isArray(value) && value.every(cell => typeof cell === 'string');

export async function readInfo(item: PreviewItem, signal: AbortSignal): Promise<PreviewInfo> {
	const part = await read(item, 'info', signal);
	if (part.mimeType !== 'application/json' || !('text' in part) ||
		part.text.length > 262144 || new Blob([part.text]).size > 262144) throw unavailable();
	let info: unknown;
	try {
		info = JSON.parse(part.text);
	} catch {
		throw unavailable();
	}
	if (!record(info) || !descriptor(info)) throw unavailable();
	const { width, height, columns, rows, kind, text } = info;
	if (kind === 'image' || kind === 'pdf') {
		if (!positive(width) || !positive(height) || width > 32768 || height > 32768 ||
			width * height > 40_000_000 || (info.tileSize !== undefined && info.tileSize !== 1024)) throw unavailable();
	} else if (kind === 'table') {
		if (!strings(columns) || !columns.length || !Array.isArray(rows) || !rows.length ||
			!rows.every(row => strings(row) && row.length === columns.length)) throw unavailable();
	} else if (kind !== 'text' || typeof text !== 'string' || !text.trim()) throw unavailable();
	return info as PreviewInfo;
}

export async function readImage(item: PreviewItem, signal: AbortSignal, x?: number, y?: number) {
	const tile = x !== undefined || y !== undefined;
	if (tile && ![x, y].every(n => typeof n === 'number' && Number.isInteger(n) && n >= 0 && n < 32)) {
		throw unavailable();
	}
	const part = await read(item, tile ? 'tile/' + x + '/' + y : 'preview', signal);
	if (!('blob' in part) || part.mimeType !== 'image/png' || part.blob.length > maxEncoded) throw unavailable();
	try {
		const binary = atob(part.blob);
		const bytes = new Uint8Array(binary.length);
		for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
		const data = new DataView(bytes.buffer);
		if (data.getUint32(0) !== 0x89504e47 || data.getUint32(4) !== 0x0d0a1a0a ||
			data.getUint32(12) !== 0x49484452 ||
			![data.getUint32(16), data.getUint32(20)].every(n => n > 0 && n <= 1024)) throw unavailable();
		return new Blob([bytes], { type: 'image/png' });
	} catch {
		throw unavailable();
	}
}
