<script lang="ts">
	import { Expand, Maximize, Minus, Plus, RotateCw, X } from '@lucide/svelte';
	import { readImage, readInfo, type PreviewInfo, type PreviewItem } from './material-previews';
	import {
		fit, imageURL, MAX_ZOOM, move, TILE, visibleTiles,
		type Point, type Size, type Tile, type View
	} from './material-cards';

	let { item, zh }: { item: PreviewItem; zh: boolean } = $props();
	const server = $derived(item.server);
	const ref = $derived(item.ref);
	const labels = $derived(zh
		? { image: '图片', pdf: 'PDF', table: '表格', text: '正文', official: '官网资料', knowledge: '后台录入' }
		: { image: 'Image', pdf: 'PDF', table: 'Table', text: 'Excerpt', official: 'Website', knowledge: 'Knowledge base' });
	let nearby = $state(false);
	let active = $state(true);
	let open = $state(false);
	let attempt = $state(0);
	let request: AbortController | undefined;
	let trigger = $state<HTMLButtonElement>();
	let info = $state.raw<PreviewInfo>();
	let overview = $state<string>();
	let error = $state<string>();
	let pending = $state(0);
	const loading = $derived(zh ? '正在载入资料…' : 'Loading material…');
	const title = $derived.by(() => {
		if (!info) return loading;
		const defaults = { image: '相关图片', pdf: '相关页面', table: '相关表格', text: '正文摘录' };
		if (!zh && info.caption === defaults[info.kind]) {
			return { image: 'Related image', pdf: 'Related page', table: 'Related table', text: 'Text excerpt' }[info.kind];
		}
		return info.caption || labels[info.kind];
	});

	// Revalidate on returning to a history item, resuming a tab and opening the viewer.
	function watch(node: HTMLElement) {
		const observer = new IntersectionObserver(([entry]) => (nearby = entry.isIntersecting), {
			rootMargin: '200px'
		});
		observer.observe(node);
		const resume = () => (active = !document.hidden);
		resume();
		document.addEventListener('visibilitychange', resume);
		return {
			destroy() {
				observer.disconnect();
				document.removeEventListener('visibilitychange', resume);
			}
		};
	}

	function failed(reason: unknown) {
		request?.abort();
		error = reason instanceof Error && reason.name === 'PreviewUnavailable'
			? (zh ? '资料已失效，请重新查询。' : 'This material is no longer available. Please ask again.')
			: (zh ? '资料暂时无法加载。' : 'Material temporarily unavailable.');
		info = undefined;
		overview = undefined;
	}

	const visible = $derived(active && (nearby || open));
	$effect(() => {
		const resource = { server, ref };
		attempt;
		info = undefined;
		overview = undefined;
		error = undefined;
		if (!visible) return;
		const controller = request = new AbortController();
		const { signal } = controller;
		async function load() {
			const current = await readInfo(resource, signal);
			signal.throwIfAborted();
			if (current.kind === 'image' || current.kind === 'pdf') {
				overview = imageURL(await readImage(resource, signal), signal);
			}
			info = current;
		}
		load().catch((reason) => {
			if (!signal.aborted) failed(reason);
		});
		return () => {
			controller.abort();
			request = undefined;
		};
	});

	let width = $state(0);
	let height = $state(0);
	const frame = $derived({ width, height });
	const image: Size = $derived({ width: info?.width ?? 1, height: info?.height ?? 1 });
	const minimum = $derived(fit(image, frame));
	let view = $state<View>({ scale: 1, x: 0, y: 0 });
	const pointers = new Map<number, Point>();

	$effect(() => {
		pointers.clear();
		view = move(image, frame, { scale: 1, x: 0, y: 0 }, minimum, { x: 0, y: 0 });
	});

	function zoom(scale: number, anchor: Point = { x: width / 2, y: height / 2 }) {
		view = move(image, frame, view, scale, anchor);
	}

	function point(event: MouseEvent): Point {
		const rect = (event.currentTarget as HTMLElement).getBoundingClientRect();
		return { x: event.clientX - rect.left, y: event.clientY - rect.top };
	}

	function start(event: PointerEvent) {
		if (event.button !== 0 || pointers.size >= 2) return;
		(event.currentTarget as HTMLElement).setPointerCapture(event.pointerId);
		pointers.set(event.pointerId, point(event));
	}

	function drag(event: PointerEvent) {
		const from = pointers.get(event.pointerId);
		if (!from) return;
		const to = point(event);
		pointers.set(event.pointerId, to);
		const other = [...pointers.entries()].find(([id]) => id !== event.pointerId)?.[1];
		if (!other) {
			view = move(image, frame, view, view.scale, from, to);
			return;
		}
		const distance = (p: Point) => Math.hypot(p.x - other.x, p.y - other.y);
		const center = (p: Point) => ({ x: (p.x + other.x) / 2, y: (p.y + other.y) / 2 });
		view = move(image, frame, view, view.scale * distance(to) / Math.max(1, distance(from)),
			center(from), center(to));
	}

	function wheel(event: WheelEvent) {
		event.preventDefault();
		zoom(view.scale * (event.deltaY < 0 ? 1.2 : 1 / 1.2), point(event));
	}

	function show(dialog: HTMLDialogElement) {
		dialog.showModal();
		function keys(event: KeyboardEvent) {
			if (!overview || event.metaKey || event.ctrlKey || event.altKey) return;
			const delta: Record<string, Point> = {
				ArrowLeft: { x: 80, y: 0 }, ArrowRight: { x: -80, y: 0 },
				ArrowUp: { x: 0, y: 80 }, ArrowDown: { x: 0, y: -80 }
			};
			if (delta[event.key]) view = move(image, frame, view, view.scale, { x: 0, y: 0 }, delta[event.key]);
			else if (event.key === '+' || event.key === '=') zoom(view.scale * 1.5);
			else if (event.key === '-') zoom(view.scale / 1.5);
			else return;
			event.preventDefault();
		}
		dialog.addEventListener('keydown', keys);
		return {
			destroy() {
				dialog.removeEventListener('keydown', keys);
				dialog.close();
			}
		};
	}

	function close() {
		open = false;
		trigger?.focus({ preventScroll: true });
	}

	// Keyed tiles retain overlapping cells during a drag. Skip requests for fleeting positions.
	const large = $derived(Math.max(image.width, image.height) > TILE);
	const tiles = $derived(large && (view.scale > minimum || view.scale === 1)
		? visibleTiles(image, frame, view) : []);

	function detail(node: HTMLImageElement, tile: Tile) {
		const controller = new AbortController();
		const { signal } = controller;
		const timer = setTimeout(async () => {
			pending++;
			try {
				const blob = await readImage({ server, ref }, signal, tile.x, tile.y);
				node.src = imageURL(blob, signal);
				await node.decode();
				if (!signal.aborted) node.style.visibility = 'visible';
			} catch (reason) {
				if (!signal.aborted) failed(reason);
			} finally {
				pending--;
			}
		}, 80);
		return {
			destroy() {
				clearTimeout(timer);
				controller.abort();
			}
		};
	}
</script>

{#snippet source(data: PreviewInfo)}
	<span class="text-muted-foreground text-xs">
		{labels[data.source]} · {labels[data.kind]}
		{#if data.page}
			{zh ? '第 ' + data.page + ' 页' : 'p. ' + data.page}
		{/if}
	</span>
{/snippet}

{#snippet excerpt(data: PreviewInfo, compact: boolean)}
	{#if data.kind === 'table'}
		<table class="w-full border-collapse text-start text-sm tabular-nums" class:compact>
			<thead><tr>
				{#each data.columns ?? [] as cell}
					<th class="bg-muted sticky top-0 text-start font-medium" scope="col">{cell}</th>
				{/each}
			</tr></thead>
			<tbody>
				{#each compact ? data.rows?.slice(0, 4) ?? [] : data.rows ?? [] as row}
					<tr>
						{#each row as cell}
							<td>{cell}</td>
						{/each}
					</tr>
				{/each}
			</tbody>
		</table>
	{:else}
		<p class="whitespace-pre-wrap [overflow-wrap:anywhere]" class:excerpt={compact}>{data.text}</p>
	{/if}
{/snippet}

{#snippet status()}
	<div class="text-muted-foreground m-auto flex min-h-32 flex-col items-center justify-center gap-2 p-3 text-center text-sm" role="status">
		{#if error}
			{error}
			<button class="text-foreground flex items-center gap-1 rounded-md p-2" type="button" onclick={() => attempt++}>
				<RotateCw size={14} />{zh ? '重试' : 'Retry'}
			</button>
		{:else}
			{loading}
		{/if}
	</div>
{/snippet}

<article use:watch class="bg-card text-card-foreground relative flex min-w-0 flex-col overflow-hidden rounded-xl border text-sm">
	{#if info}
		<div class="sample flex-1 overflow-hidden" aria-hidden="true">
			{#if overview}
				<img src={overview} alt="" class="h-full w-full bg-white object-contain" onerror={() => failed(null)} />
			{:else}
				{@render excerpt(info, true)}
			{/if}
		</div>
		<div class="flex items-center gap-2 border-t px-3 py-2.5">
			<div class="min-w-0 flex-1">
				<div class="truncate font-medium" {title}>{title}</div>
				{@render source(info)}
			</div>
			<button
				bind:this={trigger}
				type="button"
				class="expand text-muted-foreground hover:text-foreground p-1"
				aria-label={(zh ? '查看资料 ' : 'View material ') + title}
				aria-haspopup="dialog"
				onclick={() => { open = true; attempt++; }}
			>
				<Expand size={16} />
			</button>
		</div>
	{:else}
		<div class="placeholder grid">{@render status()}</div>
	{/if}
</article>

{#if open}
	<dialog
		use:show
		onclose={close}
		aria-label={zh ? '资料详情' : 'Material details'}
		class="bg-card text-card-foreground m-auto overflow-hidden rounded-xl border p-0 shadow-xl backdrop:bg-black/70"
	>
		<header class="flex items-center gap-2 border-b py-2 pr-2 pl-4 text-sm">
			<div class="min-w-0 flex-1">
				{#if info}
					<div class="line-clamp-2 font-medium [overflow-wrap:anywhere]" {title}>{title}</div>
					{@render source(info)}
				{/if}
			</div>
			<form method="dialog">
				<button class="tool" aria-label={zh ? '关闭' : 'Close'}><X size={20} /></button>
			</form>
		</header>
		{#if info && overview}
			<div
				bind:clientWidth={width}
				bind:clientHeight={height}
				class="bg-muted relative min-h-0 flex-1 touch-none overflow-hidden select-none"
				class:pan={view.scale > minimum}
				role="img"
				aria-label={title}
				onpointerdown={start}
				onpointermove={drag}
				onlostpointercapture={(event) => pointers.delete(event.pointerId)}
				onwheel={wheel}
			>
				<div
					class="pointer-events-none absolute top-0 left-0 origin-top-left"
					style:width={image.width + 'px'}
					style:height={image.height + 'px'}
					style:transform={'translate(' + view.x + 'px,' + view.y + 'px) scale(' + view.scale + ')'}
				>
					<img src={overview} alt="" class="h-full w-full" />
					{#each tiles as tile (tile.x + ':' + tile.y)}
						<img
							use:detail={tile}
							alt=""
							class="invisible absolute"
							style:left={tile.x * TILE + 'px'}
							style:top={tile.y * TILE + 'px'}
							width={tile.width}
							height={tile.height}
						/>
					{/each}
				</div>
			</div>
			<footer class="flex flex-wrap items-center justify-center gap-x-1 border-t p-1.5 text-sm">
				<span class="text-muted-foreground w-full text-center text-xs" role="status">
					{#if pending}
						{zh ? '正在加载高清细节…' : 'Loading full resolution…'}
					{:else if large && !tiles.length}
						{zh ? '点按 1:1 查看原始像素' : 'Select 1:1 for full resolution'}
					{:else}
						{image.width} × {image.height} px
					{/if}
				</span>
				<button type="button" class="tool" disabled={view.scale <= minimum}
					aria-label={zh ? '缩小' : 'Zoom out'} onclick={() => zoom(view.scale / 1.5)}>
					<Minus size={18} />
				</button>
				<output class="min-w-14 text-center tabular-nums">{Math.round(view.scale * 100)}%</output>
				<button type="button" class="tool" disabled={view.scale >= MAX_ZOOM}
					aria-label={zh ? '放大' : 'Zoom in'} onclick={() => zoom(view.scale * 1.5)}>
					<Plus size={18} />
				</button>
				<button type="button" class="tool" aria-label={zh ? '原始像素' : 'Actual size'} onclick={() => zoom(1)}>
					1:1
				</button>
				<button type="button" class="tool" aria-label={zh ? '适应窗口' : 'Fit to window'} onclick={() => zoom(minimum)}>
					<Maximize size={17} />
				</button>
			</footer>
		{:else if info}
			<div class="overflow-auto overscroll-contain p-4 leading-7">
				{@render excerpt(info, false)}
			</div>
		{:else}
			{@render status()}
		{/if}
	</dialog>
{/if}

<style>
	article { container-type: inline-size; }
	.sample, .placeholder { --preview-height: clamp(9rem, 56cqi, 24rem); }
	.sample { flex-basis: var(--preview-height); max-height: var(--preview-height); }
	.placeholder { min-height: calc(var(--preview-height) + 3.875rem); }
	.excerpt { padding: 0.875rem; line-height: 1.6; }
	.expand::after { position: absolute; inset: 0; content: ''; }
	article:focus-within { outline: 2px solid var(--ring); }
	td, th { border: 1px solid var(--border); padding: 0.5rem 0.75rem; white-space: pre-wrap; overflow-wrap: anywhere; min-width: 7rem; }
	.compact td, .compact th { white-space: nowrap; min-width: 0; padding: 0.375rem 0.5rem; font-size: 0.75rem; }
	dialog[open] { display: flex; flex-direction: column; width: min(96vw, 1920px); height: min(92dvh, 1280px); }
	.tool { display: grid; place-items: center; border-radius: 0.5rem; width: 2.5rem; height: 2.5rem; }
	.tool:hover:not(:disabled) { background: var(--accent); }
	.tool:disabled { opacity: 0.35; }
	.pan { cursor: grab; }
	.pan:active { cursor: grabbing; }
</style>
