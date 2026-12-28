<script lang="ts">
	import type { DatabaseMessage } from '$lib/types/database';
	import { db } from './database.service';
	import { observeMaterials } from './material-history';
	import type { PreviewItem } from './material-previews';
	import MaterialCards from './MaterialCards.svelte';

	let { first, final }: { first: DatabaseMessage; final: DatabaseMessage } = $props();
	let items = $state.raw<PreviewItem[]>([]);

	// Streaming a later reply can replace earlier message objects on every token.
	// Keep the history subscription and visible cards until a binding input changes.
	const firstId = $derived(first.id);
	const parent = $derived(first.parent);
	const firstConv = $derived(first.convId);
	const answer = $derived(final.id);
	const convId = $derived(final.convId);
	const content = $derived(final.role === 'assistant' && !final.toolCalls ? final.content : '');

	$effect(() => {
		items = [];
		if (!content.trim()) return;
		return observeMaterials(db,
			{ id: firstId, parent, convId: firstConv },
			{ id: answer, convId, content },
			value => { items = value; }
		);
	});
</script>

{#if items.length}
	<MaterialCards {items} />
{/if}
