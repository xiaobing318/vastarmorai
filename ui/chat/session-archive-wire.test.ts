import { createHash } from 'node:crypto';
import { afterEach, expect, it, vi } from 'vitest';
import {
	ArchiveHttpError,
	archiveDigest,
	archiveRequest,
	CHUNK_SIZE,
	randomSource,
	stageArchiveItem
} from '$lib/services/session-archive-wire';

const context = { convId: 'local-id', epoch: 1, revision: 3 };
const credential = 'ef'.repeat(32);

afterEach(() => vi.unstubAllGlobals());

it('hashes raw octets and padding boundaries without SubtleCrypto', async () => {
	vi.stubGlobal('crypto', { subtle: undefined });
	for (const size of [0, 1, 55, 56, 63, 64, 65, 127, 128, CHUNK_SIZE, CHUNK_SIZE * 2 + 17]) {
		const bytes = Uint8Array.from({ length: size }, (_, i) => (i * 19) & 255);
		expect(await archiveDigest(new Blob([bytes]))).toBe(createHash('sha256').update(bytes).digest('hex'));
	}
});

it('stages bounded slices and preserves upload bytes including the original UTF-8 BOM', async () => {
	class CheckedBlob extends Blob {
		override arrayBuffer(): Promise<ArrayBuffer> {
			throw new Error('whole blob read');
		}
		override slice(start = 0, end = this.size): Blob {
			expect(Math.min(this.size, end) - start).toBeLessThanOrEqual(CHUNK_SIZE);
			return super.slice(start, end);
		}
	}
	const bytes = new Uint8Array(CHUNK_SIZE + 8);
	bytes.set([0xef, 0xbb, 0xbf, ...new TextEncoder().encode('显示器')]);
	bytes[CHUNK_SIZE + 7] = 0xff;
	const digest = createHash('sha256').update(bytes).digest('hex');
	const chunks: Buffer[] = [];
	vi.stubGlobal(
		'fetch',
		vi.fn(async (url: string, init: RequestInit) => {
			expect(url).toBe('/vastarmorai/archive/chunk');
			expect(new Headers(init.headers).get('x-archive-source')).toBe(credential);
			expect(init.redirect).toBe('error');
			const payload = JSON.parse(String(init.body));
			expect(payload).toMatchObject({
				...context,
				key: 'original:file',
				index: chunks.length,
				total: 2,
				sha256: digest
			});
			chunks.push(Buffer.from(payload.data, 'base64'));
			return Response.json({ ok: true });
		})
	);
	expect(await stageArchiveItem(credential, context, 'original:file', new CheckedBlob([bytes]))).toEqual({
		key: 'original:file',
		sha256: digest,
		size: bytes.length
	});
	expect(Buffer.concat(chunks).equals(Buffer.from(bytes))).toBe(true);
});

it('stages one empty part for an empty original', async () => {
	let sent: unknown;
	vi.stubGlobal(
		'fetch',
		vi.fn(async (_url: string, init: RequestInit) => {
			sent = JSON.parse(String(init.body));
			return Response.json({ ok: true });
		})
	);
	await stageArchiveItem(credential, context, 'original:empty', new Blob([]));
	expect(sent).toMatchObject({ index: 0, total: 1, data: '', sha256: createHash('sha256').digest('hex') });
});

it('preserves repeatable chunk identity after a failed upload', async () => {
	const payloads: string[] = [];
	vi.stubGlobal(
		'fetch',
		vi.fn(async (_url: string, init: RequestInit) => {
			payloads.push(String(init.body));
			return payloads.length === 1
				? Response.json({ error: 'staging_busy' }, { status: 503 })
				: Response.json({ ok: true });
		})
	);
	const blob = new Blob(['已返回的文字']);
	await expect(stageArchiveItem(credential, context, 'message:1', blob)).rejects.toMatchObject({
		status: 503,
		code: 'staging_busy'
	});
	await stageArchiveItem(credential, context, 'message:1', blob);
	expect(payloads[0]).toBe(payloads[1]);
});

it('does not propagate server response text through exceptions', async () => {
	vi.stubGlobal(
		'fetch',
		vi.fn(async () => new Response('private transcript', { status: 502 }))
	);
	const error = await archiveRequest(credential, 'open', { convId: 'private' }).catch((err: unknown) => err);
	expect(error).toBeInstanceOf(ArchiveHttpError);
	expect(error).toMatchObject({ code: 'archive_request_failed', status: 502 });
	expect(String(error)).not.toContain('private');
});

it('generates independent 256-bit browser source credentials', () => {
	const first = randomSource();
	expect(first).toMatch(/^[a-f0-9]{64}$/);
	expect(randomSource()).not.toBe(first);
});
