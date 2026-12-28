// All positions are CSS pixels in the viewer, except tile indices and native image sizes.
export type Size = { width: number; height: number };
export type Point = { x: number; y: number };
export type View = Point & { scale: number };
export type Tile = Point & Size;

export const TILE = 1024;
export const MAX_ZOOM = 8;
const MAX_TILES = 16;

export function observeCard(node: HTMLElement, update: (nearby: boolean) => void) {
	// One observer per card. A layout change can queue both exit and re-entry
	// before delivery, so only the last event describes the current viewport.
	const observer = new IntersectionObserver((entries) => {
		const last = entries.at(-1);
		if (last) update(last.isIntersecting);
	}, { rootMargin: '200px' });
	observer.observe(node);
	return () => observer.disconnect();
}

export function fit(image: Size, frame: Size): number {
	if (!frame.width || !frame.height) return 1;
	return Math.min(1, frame.width / image.width, frame.height / image.height);
}

function constrain(offset: number, space: number): number {
	return space >= 0 ? space / 2 : Math.max(space, Math.min(0, offset));
}

// Pin the image pixel under the pointer while zooming and moving the pinch midpoint.
export function move(
	image: Size,
	frame: Size,
	view: View,
	scale: number,
	from: Point,
	to: Point = from
): View {
	scale = Math.min(MAX_ZOOM, Math.max(fit(image, frame), scale));
	const ratio = scale / view.scale;
	return {
		scale,
		x: constrain(to.x - (from.x - view.x) * ratio, frame.width - image.width * scale),
		y: constrain(to.y - (from.y - view.y) * ratio, frame.height - image.height * scale)
	};
}

export function visibleTiles(image: Size, frame: Size, view: View): Tile[] {
	const { scale, x, y } = view;
	const size = TILE * scale;
	const x0 = Math.max(0, Math.floor(-x / size));
	const y0 = Math.max(0, Math.floor(-y / size));
	const x1 = Math.ceil(Math.min(image.width / TILE, (frame.width - x) / size));
	const y1 = Math.ceil(Math.min(image.height / TILE, (frame.height - y) / size));
	// Keep the overview for distant zoom levels. At 1:1 the bounded viewer needs at most 3×3.
	if ((x1 - x0) * (y1 - y0) > MAX_TILES) return [];
	const tiles: Tile[] = [];
	for (let row = y0; row < y1; row++) {
		for (let col = x0; col < x1; col++) {
			tiles.push({
				x: col,
				y: row,
				width: Math.min(TILE, image.width - col * TILE),
				height: Math.min(TILE, image.height - row * TILE)
			});
		}
	}
	return tiles;
}

// A late response for an old message or viewport must never install a new object URL.
export function imageURL(blob: Blob, signal: AbortSignal): string {
	signal.throwIfAborted();
	const url = URL.createObjectURL(blob);
	signal.addEventListener('abort', () => URL.revokeObjectURL(url), { once: true });
	return url;
}
