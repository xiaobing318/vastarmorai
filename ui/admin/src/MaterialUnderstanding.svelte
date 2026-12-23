<script lang="ts">
  import type { api, Localize } from './api';
  import { deferredReason, matchingOriginal, officialScope, officialState } from './knowledge';
  import type { Edition, MaterialDetail } from './materials';
  import MaterialDownload from './MaterialDownload.svelte';

  let { t, request, detail, edition, revision }: {
    t: Localize; request: typeof api; detail: MaterialDetail; edition: Edition; revision: string;
  } = $props();
  const analysis = $derived(detail.source.understanding);
  const scope = $derived(officialScope(detail, t));
  let index = $state(0);
  const fragment = $derived(analysis?.fragments?.[index]);
</script>

<section class="understanding" aria-label={t('官网理解副本', 'Website analysis')}>
  <div class="heading">
    <h3>{t('官网理解副本', 'Website analysis')}</h3>
    <span class="status" class:running={analysis?.state === 'ready'}
      class:failed={analysis?.state === 'partial' || analysis?.state === 'missing'}>
      <span></span>{officialState(analysis?.state, t)}
    </span>
  </div>
  {#if analysis}
    {#if scope}<p>{t('适用范围', 'Applies to')} · {scope}</p>{/if}
    {#if analysis.state === 'missing'}
      <p class="quiet">{t('此版本缺少可处理的原件。请在官网更新后检查新版本。',
        'This edition lacks a usable original. Check the new edition after updating from the website.')}</p>
    {:else}
      <p class="quiet">{t('以下内容用于核对。模型的分析和差异说明不能直接作为官网事实引用。',
        'Use this analysis and change summary for review only. They cannot be cited as official facts.')}</p>
    {/if}
    {#if analysis.errors?.length}
      <div class="feedback warning">
        {#each analysis.errors as error}<p>{error}</p>{/each}
      </div>
    {/if}
    {#if analysis.overview && (analysis.fragments.length > 1 || analysis.overview !== fragment?.summary)}
      <h4>{t('全文理解', 'Document analysis')}</h4>
      <p class="copy">{analysis.overview}</p>
    {/if}
    {#if analysis.difference}
      <h4>{t('差异说明', 'Change summary')}</h4>
      <p class="copy">{analysis.difference}</p>
    {/if}
    {#if fragment}
      <label>{t('对照片段', 'Compare fragment')}
        <select bind:value={index}>
          {#each analysis.fragments as part, i}
            <option value={i}>{i + 1} / {analysis.fragments.length} · {part.location}{part.name ? ' · ' + part.name : ''}</option>
          {/each}
        </select>
      </label>
      <div class="pair">
        <div>
          <h4>{t('原本', 'Original')} · {fragment.location}</h4>
          {#if fragment.name}<p>{fragment.name}</p>{/if}
          <p class="source">{fragment.url}</p>
          {#if fragment.sha256}<small class="mono">SHA-256 {fragment.sha256}</small>{/if}
          {#if matchingOriginal(fragment, detail.assets)}
            {#key fragment.sha256}
              <MaterialDownload {t} {request} {revision} {edition} sha256={fragment.sha256} />
            {/key}
          {/if}
          {#if fragment.text}<p class="copy">{fragment.text}</p>
          {:else if fragment.visual}<p class="quiet">{t('请对照原件中的图像。', 'Check the image in the original.')}</p>{/if}
        </div>
        <div>
          <h4>{t('理解副本', 'Analysis')}</h4>
          <p class="copy">{fragment.summary || t('暂无片段说明。', 'No summary for this fragment.')}</p>
          {#if fragment.uncertain}
            <p class="feedback warning">{t('待核实', 'Uncertain')} · {fragment.uncertain}</p>
          {/if}
          {#if fragment.pending?.length}
            <h4>{t('生成副本时的候选事实', 'Proposed facts at the time of analysis')}</h4>
            <ul>
              {#each fragment.pending as fact}
                {@const reason = deferredReason(fragment, fact)}
                <li>
                  {fact}
                  {#if reason}
                    <p class="feedback warning">{t('暂缓核准', 'Approval deferred')} · {reason}</p>
                  {:else if fragment.automatic?.includes(fact)}
                    <strong>{t('生成时自动核准', 'Automatically approved at that time')}</strong>
                  {/if}
                </li>
              {/each}
            </ul>
            <p class="quiet">{t('后续核准或撤销可能改变引用范围。请在“待审核”中查看当前服务版本的审核记录。',
              'Later approvals and revocations can change what may be cited. Open Review for decisions in the active edition.')}</p>
          {/if}
        </div>
      </div>
    {/if}
    <small class="quiet">{t('原件关联标识', 'Source binding')} · {analysis.binding}
      <br />{t('处理指纹', 'Processor fingerprint')} · {analysis.processor}</small>
  {:else}
    <p class="quiet">{t('仅补建当前服务版本中符合条件的官网资料。若缺少原件，请先从官网更新。',
      'Only eligible official sources in the active edition can be analyzed. Update from the website if originals are missing.')}</p>
  {/if}
</section>

<style>
  section { border-top: 1px solid var(--line); padding-top: 14px; margin-top: 16px; }
  .heading, label { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 14px; }
  h3, h4 { font-size: 15px; margin: 0; }
  h4 { font-size: 14px; }
  p, small { margin-block: 6px; }
  .source { color: var(--green); user-select: all; }
  .copy { white-space: pre-wrap; max-height: 35vh; overflow-y: auto; }
  label { margin: 14px 0 8px; font-weight: 600; }
  select { max-width: 100%; font-weight: 450; }
  .pair { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
  .pair > div { padding: 12px; background: #f7faf7; border-radius: 6px; }
  small { display: block; color: var(--muted); }
  ul { padding-left: 18px; margin: 4px 0; }
  li { margin-top: 8px; white-space: pre-wrap; }
  li strong { display: block; color: var(--green); font-size: 13px; }
  @media (max-width: 640px) { .pair { grid-template-columns: minmax(0, 1fr); } }
</style>
