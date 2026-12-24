<script lang="ts">
	import type { DatabaseMessage } from '$lib/types/database';
	import { db } from './database.service';
	import { observeMaterials } from './material-history';
	import type { PreviewItem } from './material-previews';
	import MaterialCards from './MaterialCards.svelte';

	let { first, final }: { first: DatabaseMessage; final: DatabaseMessage } = $props();
	let items = $state.raw<PreviewItem[]>([]);

	$effect(() => {
		items = [];
		if (final.role !== 'assistant' || final.toolCalls || !final.content.trim()) return;
		return observeMaterials(db, first, final, value => { items = value; });
	});
</script>

{#if items.length}
	<MaterialCards {items} />
{/if}
