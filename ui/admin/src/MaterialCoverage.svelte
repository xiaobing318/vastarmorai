<script lang="ts">
  import type { Localize } from './api';
  import { reviewScopes, reviewTotals, scopeLabel, type ReviewScope } from './material-reviews';
  import type { ReviewCounts } from './review-sheets';
  import { saveMode } from './material-download';
  import { bytes, label, linkedIncomplete, linkedSummary, publicColumn, timestamp, type CrawlCoverage, type Discovery, type EvidenceCounts,
    type ExternalCoverage, type Overview } from './materials';

  let { t, overview, queues, crawl, discovery, external, pending, onreviews }: {
    t: Localize; overview?: Overview; queues?: ReviewCounts; crawl?: CrawlCoverage | null;
    onreviews?: (scope: ReviewScope) => void;
    discovery?: Discovery | null; external?: ExternalCoverage | null; pending?: number | null;
  } = $props();
  const drivers = $derived(discovery?.drivers);
  const sitemap = $derived(discovery?.sitemap);
  const columns = $derived(discovery?.columns);
  const issues = $derived(external?.issues ?? []);
  const desktop = saveMode() === 'desktop';
</script>

{#snippet metric(title: string, value: number | undefined, warning = false)}
  <span class="metric" class:attention={warning && !!value}>{title} <strong>{value ?? '—'}</strong></span>
{/snippet}

{#snippet counts(row: EvidenceCounts)}
  {@render metric(t('业务字段', 'Fields'), row.fields)}
  {@render metric(t('原件', 'Originals'), row.assets)}
  {@render metric(t('图片', 'Images'), row.images)}
  {#if row.galleryImages != null}{@render metric(t('展示图', 'Gallery images'), row.galleryImages)}{/if}
  {@render metric(t('参数表', 'Spreadsheets'), row.spreadsheets)}
  {@render metric(t('受限', 'Restricted'), row.restricted, true)}
  {@render metric(t('冲突', 'Conflicts'), row.conflicts, true)}
{/snippet}

{#snippet entries(title: string, items: string[])}
  {#if items?.length}
    <details class="issues">
      <summary>{title} · {items.length}</summary>
      <ul>{#each items as item}<li>{item}</li>{/each}</ul>
    </details>
  {/if}
{/snippet}

<div class="coverage">
  {#if overview}
    <section class="panel">
      <header>
        <h2>{t('使用中的资料', 'Active library')} · {overview.versionName}</h2>
        <p class="quiet">{t('可引用数已排除受限正文及受影响的目录。展开栏目可查看原件和字段。',
          'Citable counts exclude restricted text and affected listings. Expand a category for evidence details.')}</p>
        {#if overview.earliestVerifiedAt && overview.latestVerifiedAt}
          <p class="quiet">{t('可引用正文核验日期', 'Citable text verified between')}
            {timestamp(overview.earliestVerifiedAt)} – {timestamp(overview.latestVerifiedAt)}</p>
        {/if}
        {#if !overview.lastCompleteUpdateAt}
          <p class="attention">{t('近期没有完整更新记录，请联网复核本地资料。', 'No recent complete update. Connect to verify the local library.')}</p>
        {/if}
      </header>
      {#each Object.entries(overview.coverage ?? {}) as [section, row] (section)}
        <details class="category">
          <summary>
            <b>{label(section, t)}</b>
            {@render metric(t('资料', 'Documents'), row.documents)}
            {@render metric(t('已核验', 'Verified'), row.verified)}
            {@render metric(t('可引用', 'Citable'), row.citable)}
          </summary>
          <div class="metrics">
            {@render metric(t('存档网页', 'Archived pages'), row.pages)}
            {@render counts(row)}
            {@render metric(label('metadata_only', t), row.metadataOnly)}
            {@render metric(label('partial', t), row.partial, true)}
            {@render metric(t('访问失败', 'Unavailable'), row.unavailable, true)}
          </div>
        </details>
      {:else}
        <p class="quiet">{t('此版本没有覆盖统计。', 'Coverage is unavailable for this edition.')}</p>
      {/each}
    </section>
    {#if overview.reviewCounts}
      {@const reviews = overview.reviewCounts}
      {@const totals = reviewTotals(queues)}
      <section class="panel">
        <header><h2>{t('审核与识别', 'Reviews and recognition')}</h2></header>
        <div class="metrics">
          {#each reviewScopes as scope}
            {#if onreviews}
              <button class="text-action" data-review={scope} onclick={() => onreviews?.(scope)}>
                {@render metric(scopeLabel(scope, t), totals[scope])} <i class="chevron"></i>
              </button>
            {:else}
              {@render metric(scopeLabel(scope, t), totals[scope])}
            {/if}
          {/each}
          {@render metric(label('approved', t), reviews.approved)}
          {@render metric(label('rejected', t), reviews.rejected)}
          {@render metric(label('revoked', t), reviews.revoked)}
          {@render metric(t('异常候选', 'Flagged candidates'), reviews.failed, true)}
          {@render metric(t('待识别原图', 'Queued images'), reviews.queued)}
          {@render metric(t('已处理原图', 'Processed images'), reviews.done)}
        </div>
      </section>
    {/if}
  {/if}

  {#if overview || crawl || discovery || pending != null}
    <section class="panel">
      <header>
        <h2>{overview ? t('最近一次主站采集', 'Last website update') : t('主站采集', 'Website coverage')}</h2>
        {#if overview?.lastCoverageAt}
          <p class="quiet">
            {label(overview.lastCoverageKind || 'update', t)} · {timestamp(overview.lastCoverageAt)}
            {#if overview.lastCoverageComplete === false} · <span class="attention">{t('采集未完成', 'Incomplete')}</span>{/if}
          </p>
        {/if}
        {#if crawl}
          <p class="quiet">{t('同一页面或原件可能属于多个栏目。解析记录数按业务条目统计。',
            'A page or file can belong to multiple categories. Parsed records are counted separately from pages.')}</p>
        {:else if overview}
          <p class="quiet">{t('暂无主站采集统计。', 'No website coverage report yet.')}</p>
        {/if}
        {#if pending != null}
          {@render metric(t('目录待核验', 'Listings to verify'), pending, true)}
        {/if}
      </header>
      {#each Object.entries(crawl ?? {}) as [section, row] (section)}
        <details class="category">
          <summary>
            <b>{label(section, t)}</b>
            {@render metric(t('发现网页', 'Pages found'), row.discovered)}
            {@render metric(t('解析网页', 'Pages parsed'), row.pages)}
            {@render metric(t('解析记录', 'Records'), row.parsed)}
          </summary>
          <div class="metrics">
            {@render metric(t('预期原件', 'Expected files'), row.expectedAssets)}
            {@render counts(row)}
          </div>
          {#if row.fieldCounts && Object.keys(row.fieldCounts).length}
            <div class="metrics breakdown">
              {#each Object.entries(row.fieldCounts) as [key, count]}
                {@render metric(key === 'pages' ? t('分页', 'Listing pages') : label(key, t), count)}
              {/each}
            </div>
          {/if}
        </details>
      {/each}
      {#if columns}
        {@const unresolved = columns.filter(column => column.status !== 'parsed').length}
        <details class="columns">
          <summary>
            {t('自动发现的官网栏目', 'Discovered website sections')} · {columns.length}
            {#if unresolved}
              <span class="attention"> · {t('待处理', 'Needs attention')} {unresolved}</span>
            {/if}
          </summary>
          {#if columns.length}
            <p class="quiet">{t('分页数只计本栏目。直属详情数只计已解析的详情页，不含下级栏目。',
              'Pages belong to this section only. Direct entries count parsed detail pages and exclude subsections.')}</p>
            <ul>
              {#each columns as column}
                <li>
                  <div>
                    <b>{column.title || t('未命名栏目', 'Untitled section')}</b>
                    {#if !desktop && publicColumn(column.url)}
                      <a href={column.url} target="_blank" rel="noopener noreferrer">{column.url}</a>
                    {:else}
                      <span class="address">{column.url}</span>
                    {/if}
                  </div>
                  <span>{column.category ? label(column.category, t) : t('未分类', 'Unclassified')}</span>
                  {@render metric(t('分页', 'Pages'), column.pages)}
                  {@render metric(t('直属详情', 'Direct entries'), column.articles)}
                  <strong class:attention={column.status !== 'parsed'}>{label(column.status, t)}</strong>
                </li>
              {/each}
            </ul>
          {:else}
            <p class="quiet">{t('本轮没有发现动态栏目。', 'No dynamic sections found in this run.')}</p>
          {/if}
        </details>
      {/if}
      {#if drivers}
        <details class="drivers">
          <summary>
            {t('驱动分组核对', 'Driver group check')} · {drivers.groups.length}
            {#if !drivers.complete}<span class="attention">{t('未完成', 'Incomplete')}</span>{/if}
          </summary>
          <div class="metrics">
            {@render metric(t('驱动总表', 'All drivers'), drivers.total)}
            {#each drivers.groups as group}
              {@render metric(group.title || group.url, group.entries)}
            {/each}
          </div>
          {@render entries(t('仅出现在分组中', 'Group only'), drivers.groupOnly)}
          {@render entries(t('仅出现在总表中', 'Main listing only'), drivers.totalOnly)}
          {@render entries(t('驱动冲突', 'Driver conflicts'), drivers.conflicts)}
        </details>
      {/if}
      {#if discovery}
        {@render entries(t('未适配入口', 'Unsupported links'), discovery.unsupported)}
        {@render entries(t('目录外链接', 'Unlisted links'), discovery.unlisted ?? [])}
        {#if sitemap?.status}
          <details>
            <summary>{t('站点地图', 'Sitemap')} · {label(sitemap.status, t)}</summary>
            {#if sitemap.reason}<p class="attention">{sitemap.reason}</p>{/if}
            <div class="metrics">
              {@render metric(t('入口', 'Links'), sitemap.discovered)}
              {@render metric(t('失效数字路径', 'Retired numeric URLs'), sitemap.numericMissing)}
            </div>
            {@render entries(t('可访问的数字路径', 'Live numeric URLs'), sitemap.numericLive ?? [])}
            {@render entries(t('无法核实', 'Unverified'), sitemap.failed ?? [])}
          </details>
        {/if}
      {/if}
    </section>
  {/if}

  {#if external || overview}
    <section class="panel">
      <header>
        <h2>{t('官方关联外链', 'Official linked sources')}</h2>
        {#if external}
          <p class="quiet" class:attention={linkedIncomplete(external)}>
            {linkedSummary(external, t)}
            {#if external.requests != null} · {external.requests} {t('次请求', 'requests')}{/if}
            {#if external.bytes != null} · {bytes(external.bytes)}{/if}
          </p>
        {:else}
          <p class="quiet">{t('暂无外链采集统计。', 'No linked source report yet.')}</p>
        {/if}
      </header>
      {#if external}
        <div class="metrics">
          {@render metric(t('专辑', 'Albums'), external.albums)}
          {@render metric(t('专辑归属', 'Memberships'), external.memberships)}
          {@render metric(t('独立文章', 'Unique articles'), external.articles)}
          {@render metric(t('已核验正文', 'Verified articles'), external.verified)}
          {@render metric(t('图片', 'Images'), external.images)}
          {@render metric(t('视频元数据', 'Video listings'), external.videos)}
        </div>
        {#if issues.length || external.issueCount}
          <details class="issues linked-issues">
            <summary>
              {#if external.issueCount != null}
                {t('外链异常总数', 'Total linked source issues')} · {external.issueCount}
                {#if external.issueCount > issues.length}
                  · {t('仅保留明细', 'Details retained')} {issues.length} / {external.issueCount}
                {/if}
              {:else}
                {t('已保留的外链异常明细', 'Retained linked source issues')} · {issues.length}
              {/if}
            </summary>
            <ul>{#each issues as issue}<li>{issue.reason} · {issue.url}</li>{/each}</ul>
          </details>
        {/if}
      {/if}
    </section>
  {/if}
</div>

<style>
  .coverage { display: grid; grid-template-columns: minmax(0, 1fr); gap: 16px; font-size: 14px; overflow-wrap: anywhere; }
  section { padding: 0 var(--inset); }
  header { padding: 18px 0; }
  header p, header .metric { margin-top: 5px; }
  section > p, .metrics { padding-bottom: 16px; }
  details { border-top: 1px solid var(--line); }
  summary { padding-block: 14px; color: var(--green); font-weight: 600; }
  .category summary { display: grid; grid-template-columns: 1.2fr 1fr 1fr 1fr; gap: 8px; align-items: baseline; }
  .category b::before {
    content: ''; display: inline-block; width: 7px; height: 7px; margin: 0 12px 2px 2px;
    border-right: 1.5px solid currentColor; border-bottom: 1.5px solid currentColor; transform: rotate(-45deg);
  }
  .category[open] b::before { transform: rotate(45deg); }
  .metrics { display: flex; flex-wrap: wrap; gap: 10px 24px; }
  .metrics button { padding: 0; font: inherit; }
  .metrics button .metric { color: var(--green); }
  .breakdown { font-size: 13px; padding: 12px; border-radius: 6px; background: var(--wash); margin-bottom: 14px; }
  .metric { display: inline-flex; flex-wrap: wrap; align-items: baseline; gap: 6px; color: var(--muted); font-weight: 460; }
  strong { color: var(--ink); font-weight: 660; font-variant-numeric: tabular-nums; }
  .attention, .attention strong, .issues summary { color: #944117; }
  ul { margin: 0 0 14px; padding-left: 18px; max-height: 18rem; overflow-y: auto; line-height: 1.7; }
  .columns p { margin-bottom: 10px; }
  .columns ul { max-height: 28rem; list-style: none; padding: 0 4px; }
  .columns li { display: grid; gap: 4px 14px; align-items: center; padding: 12px 0;
    grid-template-columns: minmax(0, 3fr) minmax(0, 1fr) repeat(3, auto); }
  .columns li + li { border-top: 1px solid var(--line); }
  .columns a, .address { display: block; font-size: 13px; color: var(--green); user-select: all; }
  .address { color: var(--muted); }
  @media (max-width: 780px) {
    .category summary { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .category b { grid-column: 1 / -1; }
    .category .metric { flex-direction: column; font-size: 13px; gap: 3px; }
    .columns li { grid-template-columns: repeat(2, minmax(0, 1fr)); font-size: 13px; }
    .columns li div { grid-column: 1 / -1; font-size: 14px; }
    .columns li > strong { grid-column: 2; grid-row: 2; }
  }
</style>
