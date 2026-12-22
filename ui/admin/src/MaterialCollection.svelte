<script lang="ts">
  import type { Localize } from './api';
  import { bytes, type CollectionStats } from './materials';

  let { t, stats }: { t: Localize; stats: CollectionStats } = $props();
  const files = $derived(stats.mainAssets);
  const limits = $derived(stats.settings);
  const stages = $derived([
    ['pages', t('网页', 'Pages')], ['assets', t('原件', 'Originals')], ['external', t('外链', 'Linked sources')],
    ['compare', t('比对', 'Comparison')], ['preload', t('预加载', 'Preload')], ['publish', t('发布', 'Publication')],
  ] as const);
  const reasons = $derived(new Map([
    ['time', t('达到每轮时限', 'Time limit reached')], ['bytes', t('达到流量上限', 'Byte limit reached')],
    ['requests', t('达到请求上限', 'Request limit reached')], ['wait', t('等待时间超过剩余时限', 'Wait exceeds remaining time')],
  ]));

  function duration(ms: number) {
    if (ms < 1000) return ms + ' ms';
    if (ms < 60000) return Number((ms / 1000).toFixed(1)) + t(' 秒', ' s');
    const seconds = Math.round(ms / 1000);
    return Math.floor(seconds / 60) + t(' 分 ', ' min ') + seconds % 60 + t(' 秒', ' s');
  }
</script>

{#snippet metric(name: string, value: number | string)}
  <span>{name} <b>{value}</b></span>
{/snippet}

<details class="collection">
  <summary>
    {t('采集性能', 'Collection performance')}
    {#if files}
      {@render metric(t('主站原件成功', 'Successful website files'), files.successful + ' / ' + files.total)}
      {@render metric(t('45 分钟内成功', 'In first 45 min'), files.successfulAt45Minutes)}
    {/if}
    {@render metric(t('重试', 'Retries'), stats.retries)}
    {@render metric(t('限流', 'Throttled'), stats.throttled)}
  </summary>
  <dl>
    {#if files}
      <dt>{t('主站原件', 'Website files')}</dt>
      <dd>
        {@render metric(t('失败', 'Failed'), files.failed)}
        {@render metric(t('未尝试', 'Unattempted'), files.unattempted)}
        {@render metric(t('历史探测', 'Historical probes'), files.historicalProbes)}
        <span>{t('成功数按本轮主站原件网址去重。', 'Successes count each current website file URL once.')}</span>
      </dd>
    {/if}
    <dt>{t('阶段耗时', 'Stage durations')}</dt>
    <dd>
      {#each stages as [key, name]}
        {@const ms = stats.durationMs[key]}
        {#if ms != null}{@render metric(name, duration(ms))}{/if}
      {/each}
    </dd>
    <dt>{t('并发峰值', 'Peak concurrency')}</dt>
    <dd>
      {@render metric(t('在途请求', 'In flight'), stats.peakInFlight)}
      {@render metric(t('解析线程', 'Parser threads'), stats.peakParsers)}
      {#if stats.peakRssBytes != null}
        {@render metric(t('监管器 RSS 采样峰值', 'Supervisor peak sampled RSS'), bytes(stats.peakRssBytes))}
      {/if}
      {#if files}
        {@render metric(t('缓冲原件', 'Buffered files'), files.peakBuffered)}
        {@render metric(t('缓冲大小', 'Buffered data'), bytes(files.peakBufferedBytes))}
      {/if}
    </dd>
    <dt>{t('网络响应', 'Network responses')}</dt>
    <dd>
      {@render metric(t('重定向', 'Redirects'), stats.redirects)}
      {@render metric(t('未修改', 'Not modified'), stats.notModified)}
      {@render metric(t('网络错误', 'Network errors'), stats.networkErrors)}
      {@render metric(t('超时', 'Timeouts'), stats.timeouts)}
    </dd>
    <dt>{t('本轮设置', 'Run settings')}</dt>
    <dd>
      {@render metric(t('请求速率', 'Rate'), limits.requestsPerSecond + t(' 次/秒', ' req/s'))}
      {@render metric(t('在途上限', 'In-flight limit'), limits.maxInFlight)}
      {@render metric(t('解析线程数', 'Parser threads'),
        (limits.parserThreads === 'auto' ? t('自动 ', 'Auto ') : '') + stats.effectiveThreads)}
      {@render metric(t('重试上限', 'Retry limit'), limits.networkRetries)}
      {@render metric(t('时限', 'Time limit'), limits.maxRoundMinutes + t(' 分钟', ' min'))}
      {@render metric(t('请求上限', 'Request limit'), limits.maxRequests)}
    </dd>
  </dl>
  {#if stats.budgetReasons.length}
    <p class="feedback warning">{stats.budgetReasons.map(reason => reasons.get(reason) ?? reason).join(t('。', '. '))}</p>
  {/if}
</details>

<style>
  .collection { margin-block: 14px; border-block: 1px solid var(--line); font-variant-numeric: tabular-nums; }
  summary { padding-block: 12px; color: var(--green); font-weight: 640; }
  span { display: inline-block; color: var(--muted); font-weight: 450; }
  summary span { margin-left: 14px; }
  b { color: var(--ink); font-weight: 640; }
  dl { display: grid; grid-template-columns: max-content minmax(0, 1fr); gap: 8px 24px; margin: 0 0 14px; }
  dt { font-weight: 600; }
  dd { display: flex; flex-wrap: wrap; gap: 2px 16px; margin: 0; }
  .feedback { margin-bottom: 14px; }
  @media (max-width: 680px) {
    dl { grid-template-columns: minmax(0, 1fr); row-gap: 4px; }
    dd + dt { margin-top: 6px; }
  }
</style>
