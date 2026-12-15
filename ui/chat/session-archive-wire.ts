/** Transport for the official WebUI's write-only archive endpoint. */
import type Dexie from 'dexie';
import type { DatabaseMessage } from '$lib/types/database';
export const CHUNK_SIZE = 256 * 1024;

export interface ArchiveContext {
	convId: string;
	epoch: number;
	revision: number;
}

export interface ArchiveItem {
	key: string;
	sha256: string;
	size: number;
}

export class ArchiveHttpError extends Error {
	readonly status: number;
	readonly code: string;

	constructor(status: number, code: string) {
		super(`Session archive request failed (${status})`);
		this.status = status;
		this.code = code;
	}
}

function hex(bytes: Uint8Array): string {
	return Array.from(bytes, (byte) => byte.toString(16).padStart(2, '0')).join('');
}

export function randomSource(): string {
	return hex(crypto.getRandomValues(new Uint8Array(32)));
}

export async function archiveSource(db: Dexie): Promise<string> {
	const table = db.table('archiveMeta');
	return db.transaction('rw', table, async () => {
		const stored = await table.get('source');
		if (stored) return stored.value;
		const value = randomSource();
		await table.add({ key: 'source', value });
		return value;
	});
}

export function exportedMessage(message: DatabaseMessage): Record<string, unknown> {
	const { toolCalls, ...rest } = message;
	if (!toolCalls) return rest;
	if (typeof toolCalls !== 'string') return { ...rest, toolCalls };
	try {
		return { ...rest, toolCalls: JSON.parse(toolCalls) };
	} catch {
		return { ...rest, toolCalls };
	} // Preserve older imported data verbatim.
}

export function jsonBlob(value: unknown) {
	return new Blob([JSON.stringify(value)], { type: 'application/json' });
}

export async function archiveRequest<T>(
	source: string,
	operation: 'open' | 'chunk' | 'commit' | 'live',
	payload: unknown,
	timeoutMs = 30_000
): Promise<T> {
	const controller = new AbortController();
	const timer = setTimeout(() => controller.abort(), timeoutMs);
	try {
		const response = await fetch(`/vastarmorai/archive/${operation}`, {
			method: 'POST',
			mode: 'same-origin',
			credentials: 'omit',
			redirect: 'error',
			cache: 'no-store',
			headers: { 'Content-Type': 'application/json', 'X-Archive-Source': source },
			body: JSON.stringify(payload),
			signal: controller.signal
		});
		if (!response.ok) {
			const body = await response.json().catch(() => null);
			const code =
				typeof body?.error === 'string' && /^[a-z][a-z0-9_]{0,63}$/.test(body.error)
					? body.error
					: 'archive_request_failed';
			throw new ArchiveHttpError(response.status, code);
		}
		return (await response.json()) as T;
	} finally {
		clearTimeout(timer);
	}
}

// FIPS 180-4 SHA-256. SubtleCrypto has no incremental API and is unavailable
// on ordinary HTTP LAN origins. A blob is hashed in bounded, 64-byte-aligned slices.
const ROUND = new Uint32Array([
	0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
	0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
	0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
	0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
	0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
	0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
	0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
	0xc67178f2
]);

function rotate(word: number, bits: number): number {
	return (word >>> bits) | (word << (32 - bits));
}

function compress(state: Uint32Array, words: Uint32Array, data: DataView, offset: number): void {
	for (let i = 0; i < 16; i++) words[i] = data.getUint32(offset + i * 4);
	for (let i = 16; i < 64; i++) {
		const x = words[i - 15];
		const y = words[i - 2];
		const s0 = rotate(x, 7) ^ rotate(x, 18) ^ (x >>> 3);
		const s1 = rotate(y, 17) ^ rotate(y, 19) ^ (y >>> 10);
		words[i] = words[i - 16] + s0 + words[i - 7] + s1;
	}
	let a = state[0],
		b = state[1],
		c = state[2],
		d = state[3];
	let e = state[4],
		f = state[5],
		g = state[6],
		h = state[7];
	for (let i = 0; i < 64; i++) {
		const sum1 = rotate(e, 6) ^ rotate(e, 11) ^ rotate(e, 25);
		const temp1 = (h + sum1 + ((e & f) ^ (~e & g)) + ROUND[i] + words[i]) >>> 0;
		const sum0 = rotate(a, 2) ^ rotate(a, 13) ^ rotate(a, 22);
		const temp2 = sum0 + ((a & b) ^ (a & c) ^ (b & c));
		h = g;
		g = f;
		f = e;
		e = (d + temp1) >>> 0;
		d = c;
		c = b;
		b = a;
		a = (temp1 + temp2) >>> 0;
	}
	state[0] += a;
	state[1] += b;
	state[2] += c;
	state[3] += d;
	state[4] += e;
	state[5] += f;
	state[6] += g;
	state[7] += h;
}

export async function archiveDigest(blob: Blob): Promise<string> {
	const state = new Uint32Array([
		0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
	]);
	const words = new Uint32Array(64);
	const wholeBlocks = blob.size - (blob.size % 64);
	for (let start = 0; start < wholeBlocks; start += CHUNK_SIZE) {
		const buffer = await blob.slice(start, Math.min(start + CHUNK_SIZE, wholeBlocks)).arrayBuffer();
		const data = new DataView(buffer);
		for (let offset = 0; offset < buffer.byteLength; offset += 64) compress(state, words, data, offset);
	}
	const tail = new Uint8Array(await blob.slice(wholeBlocks).arrayBuffer());
	const padding = new Uint8Array(tail.length < 56 ? 64 : 128);
	padding.set(tail);
	padding[tail.length] = 0x80;
	const end = new DataView(padding.buffer);
	end.setUint32(padding.length - 8, Math.floor(blob.size / 0x20000000));
	end.setUint32(padding.length - 4, (blob.size % 0x20000000) * 8);
	for (let offset = 0; offset < padding.length; offset += 64) compress(state, words, end, offset);
	return Array.from(state, (word) => word.toString(16).padStart(8, '0')).join('');
}

function base64(buffer: ArrayBuffer): string {
	const bytes = new Uint8Array(buffer);
	const blocks: string[] = [];
	// Each intermediate block ends on a base64 triple boundary.
	const stride = 12 * 1024;
	for (let start = 0; start < bytes.length; start += stride) {
		blocks.push(btoa(String.fromCharCode(...bytes.subarray(start, start + stride))));
	}
	return blocks.join('');
}

export async function stageArchiveItem(
	source: string,
	context: ArchiveContext,
	key: string,
	blob: Blob
): Promise<ArchiveItem> {
	const sha256 = await archiveDigest(blob);
	const total = Math.max(1, Math.ceil(blob.size / CHUNK_SIZE));
	for (let index = 0; index < total; index++) {
		const buffer = await blob.slice(index * CHUNK_SIZE, (index + 1) * CHUNK_SIZE).arrayBuffer();
		await archiveRequest(source, 'chunk', { ...context, key, index, total, sha256, data: base64(buffer) });
	}
	return { key, sha256, size: blob.size };
}
