<script lang="ts">
  import type { Localize } from './api';
  import { analysisLevels, gapCount, unverifiedCount, type Evidence } from './knowledge';
  import { displayEffort } from './material-settings';

  let { t, item }: { t: Localize; item: { reasoningEffort?: string; fragments: Evidence[] } } = $props();
  const gaps = $derived(gapCount(item.fragments));
  const waiting = $derived(item.fragments.reduce((n, part) => n + unverifiedCount(part), 0));
  const levels = $derived(analysisLevels(item.fragments));
</script>

{#if gaps || waiting}
  <p class="feedback warning">
    {#if gaps}<span>{t('待补原文', 'Unreviewed text')} · {gaps}</span>{/if}
    {#if waiting}<span>{t('待补复核', 'Awaiting verification')} · {waiting}</span>{/if}
    {t('请在对应片段查看详情。缺少独立复核记录的内容不能核准。', 'See the affected segments. Approval requires an independent verification record.')}
  </p>
{/if}
{#if item.reasoningEffort !== undefined || levels.length}
  <p class="quiet">
    {#if item.reasoningEffort !== undefined}
      {t('发布时的理解档设置', 'Analysis setting at publication')} · {displayEffort(item.reasoningEffort, t)}
    {/if}
    {#if levels.length}
      <span>{t('片段实际理解档', 'Analysis levels used by segments')} ·
        {#if levels.length > 1}{t('混合', 'Mixed')} · {/if}{levels.map(level => displayEffort(level, t)).join(' / ')}
        {t('（含判空复查，详见片段）', '(including empty-result checks, see each segment)')}</span>
    {/if}
  </p>
{/if}

<style>
  span { display: block; }
</style>
