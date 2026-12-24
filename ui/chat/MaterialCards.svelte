<script lang="ts">
	import { ChevronDown, ChevronUp } from '@lucide/svelte';
	import MaterialViewer from './MaterialViewer.svelte';
	import type { PreviewItem } from './material-previews';

	let { items }: { items: PreviewItem[] } = $props();
	const zh = typeof navigator === 'undefined' || /^zh/i.test(navigator.language);
	let expanded = $state(false);
	const initial = 3;
</script>

{#if items.length}
	<section class="mt-4 mb-2" aria-label={zh ? '相关资料' : 'Related materials'}>
		<h3 class="mb-2 text-sm font-semibold">{zh ? '相关资料' : 'Related materials'}</h3>
		<div class="materials grid gap-3">
			{#each expanded ? items : items.slice(0, initial) as item (item.server + ':' + item.ref)}
				<MaterialViewer {item} {zh} />
			{/each}
		</div>
		{#if items.length > initial}
			<button
				type="button"
				class="text-muted-foreground hover:text-foreground mx-auto mt-2 flex min-h-10 items-center gap-1 rounded-md px-3 text-sm"
				aria-expanded={expanded}
				onclick={() => (expanded = !expanded)}
			>
				{#if expanded}
					{zh ? '收起' : 'Show less'} <ChevronUp size={16} />
				{:else}
					{zh ? '展开其他相关资料' : 'Show more materials'}
					({items.length - initial}) <ChevronDown size={16} />
				{/if}
			</button>
		{/if}
	</section>
{/if}

<style>
	.materials {
		grid-template-columns: repeat(auto-fit, minmax(min(100%, max(12rem, 30%)), 1fr));
	}
</style>
