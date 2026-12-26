<script lang="ts">
  import type { api, Localize } from './api';
  import type { Overview } from './materials';
  import OfficialPreviews from './OfficialPreviews.svelte';

  let { data, readError, t, request, poll }: {
    data: Overview; readError: unknown; t: Localize; request: typeof api; poll: () => Promise<void>;
  } = $props();
</script>

{#if data.publicPreview}
  {@const review = data.publicPreview}
  {@const refreshing = review.refreshing || data.reasoning?.ready === false}
  <details class="public-preview panel">
    <summary>
      <strong>{t('问答公开预览', 'Public previews in chat')}</strong>
      {#if readError || review.unavailable || refreshing}
        <span>{t('审核状态暂不可用', 'Review status unavailable')}</span>
      {:else}
        <span>{t('处理中', 'Processing')} <b>{review.pending}</b></span>
        <span>{t('允许展示', 'Allowed')} <b>{review.allowed}</b></span>
        <span>{t('暂缓展示', 'Deferred')} <b>{review.retry}</b></span>
        <span>{t('禁止展示', 'Blocked')} <b>{review.denied}</b></span>
      {/if}
      <span class="policy">{t('展示规则', 'How previews work')} <i class="chevron"></i></span>
    </summary>
    {#if refreshing && !readError}
      <p class="quiet">{t('模型或资料状态正在核验，审核统计将在核验后自动更新。',
        'Review counts refresh automatically after the model and library are verified.')}</p>
    {:else if review.unavailable && !readError}
      <p class="quiet">{t('请检查视觉模型和本机审核记录。若旧版记录缺少撤销范围，系统会暂停画面展示。请保留现有记录，核对与资料库匹配的完整备份。',
        'Check the vision model and local review records. Previews pause if the scope of a past withdrawal cannot be verified. Keep the current records and verify a complete backup matching this library.')}</p>
    {/if}
    <p class="quiet">{t('统计范围包括官网和录入资料中的图片和页面。模型在空闲时检查完整画面和高清细节。只有全部通过且相关事实仍可引用时，用户才能在回答中查看画面。',
      'Counts cover images and pages from the official site and imported materials. While idle, the model checks each full image or page and its fine details. A preview needs all checks to pass and its evidence to remain citable.')}</p>
    <p class="quiet">{t('判断不明确或处理出错时，后台会暂缓展示并有限次重试。禁止展示的画面不会公开。已核准的文字仍可用于回答。',
      'Uncertain results and processing errors defer the preview. The service retries a limited number of times. Blocked images and pages stay hidden. Approved text can still be used in answers.')}</p>
    <p class="quiet">{t('如发现敏感画面，可在下方停用官网原件预览，或在“后台录入”中撤下对应资料。要撤销官网事实的核准，请在“任务与审核”的“官网审核”中选择“已确认”。重新打开会话时会再次核验，已发到浏览器的画面无法收回。',
      'For sensitive images, disable previews of the official file below or withdraw the item in Imports. To revoke an official fact, select Approved under Website review. Reopening a chat checks access again. Images already sent to a browser cannot be recalled.')}</p>
    {#key data.revision}
      <OfficialPreviews {t} {request} revision={data.revision} disabled={!!readError} onrefresh={poll} />
    {/key}
  </details>
{/if}

<style>
  .public-preview { margin-top: 16px; padding: 0 var(--inset) 14px; }
  .public-preview summary { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 16px;
    padding-top: 14px; font-size: 14px; font-variant-numeric: tabular-nums; }
  .public-preview summary::-webkit-details-marker { display: none; }
  .public-preview span { color: var(--muted); }
  .public-preview b { color: var(--ink); }
  .public-preview .policy { color: var(--green); margin-left: auto; font-weight: 600; }
  .public-preview .chevron { margin: 0 3px 2px 5px; }
  .public-preview[open] .chevron { transform: rotate(45deg); }
  .public-preview p { margin-top: 8px; }
</style>
