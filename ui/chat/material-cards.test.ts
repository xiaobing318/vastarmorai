import { render } from 'svelte/server';
import { afterEach, expect, it, vi } from 'vitest';
import MaterialCards from '$lib/services/MaterialCards.svelte';
import { fit, imageURL, MAX_ZOOM, move, observeCard, TILE, visibleTiles } from '$lib/services/material-cards';

const chart = { width: 7680, height: 4320 };
const frame = { width: 1280, height: 720 };
const origin = { x: 0, y: 0 };
const initial = { ...origin, scale: 1 };

afterEach(() => {
	vi.restoreAllMocks();
	vi.unstubAllGlobals();
});

it('shows three placeholders without exposing stale labels, references or endpoint data', () => {
	const items = Array.from({ length: 5 }, (_, i) => ({
		server: 'private-endpoint', ref: String(i).repeat(32), caption: 'old-caption'
	}));
	for (const [language, heading] of [['zh-CN', '相关资料'], ['en-US', 'Related materials']]) {
		vi.stubGlobal('navigator', { language });
		const { body } = render(MaterialCards, { props: { items } });
		expect(body.match(/<article\b/g)).toHaveLength(3);
		expect(body).toContain(heading);
		expect(body).toContain('aria-expanded="false"');
		expect(body).not.toMatch(/old-caption|private-endpoint|[0-9]{32}|<img/);
	}
	expect(render(MaterialCards, { props: { items: [] } }).body).not.toContain('<section');
	expect(render(MaterialCards, { props: { items: items.slice(0, 3) } }).body).not.toContain('aria-expanded');
});

it('tracks the last visibility change when a single delivery crosses the viewport twice', () => {
	let deliver!: (entries: { isIntersecting: boolean }[]) => void;
	const observe = vi.fn();
	const disconnect = vi.fn();
	vi.stubGlobal('IntersectionObserver', class {
		observe = observe;
		disconnect = disconnect;
		constructor(callback: typeof deliver) {
			deliver = callback;
		}
	});
	const card = {} as HTMLElement;
	const update = vi.fn();
	const stop = observeCard(card, update);
	expect(observe).toHaveBeenCalledWith(card);
	deliver([{ isIntersecting: false }, { isIntersecting: true }]);
	deliver([{ isIntersecting: true }, { isIntersecting: false }]);
	expect(update.mock.calls).toEqual([[true], [false]]);
	stop();
	expect(disconnect).toHaveBeenCalledTimes(1);
});

it('fits portrait pages and centers images smaller than the viewer', () => {
	const page = { width: 600, height: 1440 };
	expect(fit(page, { width: 0, height: 0 })).toBe(1);
	expect(move(page, frame, initial, 0, origin)).toEqual({ x: 490, y: 0, scale: 0.5 });
	expect(move({ width: 600, height: 320 }, frame, initial, 0, origin)).toEqual({
		x: 340, y: 200, scale: 1
	});
});

it('preserves the source pixel at a pinch midpoint and clamps the view at both limits', () => {
	const whole = { ...origin, scale: fit(chart, frame) };
	const before = { x: 320, y: 180 };
	const after = { x: 390, y: 105 };
	const zoomed = move(chart, frame, whole, 1, before, after);
	expect(zoomed).toEqual({ x: -1530, y: -975, scale: 1 });
	expect(move(chart, frame, zoomed, 0, after)).toEqual(whole);
	expect(move(chart, frame, zoomed, 100, after).scale).toBe(MAX_ZOOM);
	const far = { x: 50000, y: 50000 };
	expect(move(chart, frame, zoomed, 1, origin, far)).toEqual(initial);
	expect(move(chart, frame, zoomed, 1, far, origin)).toEqual({ scale: 1, x: -6400, y: -3600 });
});

it('does not request offscreen tiles at exact seams and clips the final row and column', () => {
	const square = { width: TILE, height: TILE };
	expect(visibleTiles(chart, square, { scale: 1, x: -TILE, y: 0 })).toEqual([
		{ x: 1, y: 0, ...square }
	]);
	expect(visibleTiles(chart, frame, { scale: 1, x: -6400, y: -3600 })).toEqual([
		{ x: 6, y: 3, ...square },
		{ x: 7, y: 3, width: 512, height: TILE },
		{ x: 6, y: 4, width: TILE, height: 224 },
		{ x: 7, y: 4, width: 512, height: 224 }
	]);
});

it('bounds detail requests while allowing every 8K tile to be reached at 1:1', () => {
	expect(visibleTiles(chart, frame, { ...origin, scale: fit(chart, frame) })).toEqual([]);
	const visited = new Set<string>();
	for (let x = 0; x < chart.width; x += 500) {
		for (let y = 0; y < chart.height; y += 500) {
			const view = move(chart, frame, initial, 1, { x, y }, origin);
			const tiles = visibleTiles(chart, frame, view);
			expect(tiles.length).toBeLessThanOrEqual(6);
			for (const tile of tiles) visited.add(tile.x + ':' + tile.y);
		}
	}
	expect(visited.size).toBe(40);
});

it('eviction releases the exact blob and prevents a late response from installing another', () => {
	const created = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:local');
	const released = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
	const life = new AbortController();
	expect(imageURL(new Blob(), life.signal)).toBe('blob:local');
	life.abort();
	expect(released).toHaveBeenCalledExactlyOnceWith('blob:local');
	expect(() => imageURL(new Blob(), life.signal)).toThrow();
	expect(created).toHaveBeenCalledTimes(1);
});
