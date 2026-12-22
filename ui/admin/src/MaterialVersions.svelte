<script lang="ts">
  import type { Localize } from './api';
  import { bytes, editionHint, type Edition, type Library } from './materials';

  let { t, library, busy, browse, activate }: {
    t: Localize; library: Library; busy: boolean;
    browse: (item: Edition) => void; activate: (item: Edition) => void;
  } = $props();
</script>

<section class="panel editions" aria-label={t('资料版本', 'Versions')}>
  <header class="panel-title">
    <h2>{t('资料版本', 'Versions')} · {library.items.length}</h2>
    <p class="quiet">{t('按创建时间从新到旧排列，时间为北京时间。浏览版本不会改变问答使用的资料。',
      'Newest first, in Beijing time. Browsing an edition leaves the live service unchanged.')}</p>
  </header>
  {#each library.items as item (item.version)}
    {@const active = item.version === library.version}
    {@const hint = editionHint(item, library.items, t)}
    <article>
      <div>
        <h3>{item.versionName}
          {#if hint}<span class="status">{hint}</span>{/if}
          {#if active}<span class="status running"><span></span>{t('使用中', 'Active')}</span>{/if}
          {#if item.version === library.latestVersion}<span class="status">{t('最新', 'Newest')}</span>{/if}
        </h3>
        <p class="quiet">
          {item.documentCount} {t('篇资料', 'documents')} · {item.verifiedCount} {t('篇正文已核验', 'verified')}
          {#if item.citableCount != null} · {item.citableCount} {t('篇可引用', 'citable')}{/if}
          · {item.restrictedCount} {t('篇受限', 'restricted')}
          · {item.assetCount} {t('份原件', 'originals')} ({bytes(item.assetBytes)})
        </p>
      </div>
      <div class="actions compact">
        <button onclick={() => browse(item)}>{t('浏览', 'Browse')}</button>
        <button disabled={busy || active} onclick={() => activate(item)}>{t('设为服务版本', 'Make active')}</button>
      </div>
    </article>
  {/each}
</section>

<style>
  article { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
    padding: 18px var(--inset); }
  article + article { border-top: 1px solid var(--line); }
  h3 { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; font-variant-numeric: tabular-nums; }
  .quiet { margin-top: 6px; font-size: 14px; }
  button { font-size: 14px; }
</style>
