<script lang="ts">
  import { untrack } from 'svelte';
  import { adminApiPrefix, type Localize } from './api';
  import { displayValue, toolCalls, type ArchivedMessage, type Original } from './session-data';
  import type { TreeNode } from './session-tree';

  let { base, revision, message, originals, results, t, checkDownload, select, archive, streaming = false }: {
    base: string; revision: number; message: ArchivedMessage; originals: Original[]; results: TreeNode[];
    t: Localize; checkDownload: (path: string) => Promise<boolean>; select: (id: string) => void;
    archive?: ArchivedMessage | null; streaming?: boolean;
  } = $props();
  const published = $derived(archive === undefined ? message : archive);
  let downloadFailed = $state(false);
  let downloadAttempt = 0;
  const calls = $derived(toolCalls(message.toolCalls));
  const generation = $derived(streaming ? (message as ArchivedMessage & {generation?:number}).generation : undefined);
  const serverBody = untrack(() => typeof document === 'undefined' ? displayValue(message.content) : '');
  const serverReasoning = untrack(() => typeof document === 'undefined' ? message.reasoningContent || message.thinking || '' : '');
  function appendText(element: HTMLElement, initial: { value: string; generation?: number }) {
    const node = document.createTextNode(initial.value);
    element.replaceChildren(node);
    let rendered = initial;
    return { update(next: typeof initial) {
      if (rendered.value !== next.value) {
        // The live reader has already checked contiguous UTF-16 offsets within a
        // generation. Keep the existing Text and its DOM Range endpoints on append.
        const sameGeneration = next.generation !== undefined && next.generation === rendered.generation;
        if (next.value.length > rendered.value.length && (sameGeneration || next.value.startsWith(rendered.value))) {
          node.appendData(next.value.slice(rendered.value.length));
        } else {
          node.data = next.value;
        }
      }
      rendered = next;
    } };
  }
  let toolsOpen = $state(false);
  const resultGroups = $derived.by(() => {
    const grouped = new Map<number, TreeNode[]>();
    if (!toolsOpen) return grouped;
    for (const result of results) {
      const index = result.toolCallIndex ?? -1;
      const key = index >= 0 && index < calls.length ? index : -1;
      const group = grouped.get(key) ?? [];
      group.push(result);
      grouped.set(key, group);
    }
    return grouped;
  });
  async function download(event: MouseEvent, path: string) {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    const attempt = ++downloadAttempt;
    const allowed = await checkDownload(path);
    if (!allowed) {
      if (attempt === downloadAttempt) downloadFailed = true;
      return;
    }
    downloadFailed = false;
    // The browser streams large originals directly to disk. The GET checks the same
    // revision again if the archive changes after the lightweight HEAD request.
    const link = document.createElement('a');
    link.href = adminApiPrefix + path;
    link.download = '';
    link.click();
  }
</script>

{#snippet downloadLink(suffix: string, label: string)}
  {@const path = base + suffix + '?revision=' + revision}
  <a href={adminApiPrefix + path} download onclick={(event) => download(event, path)}>{label}</a>
{/snippet}

{#snippet files(message: ArchivedMessage)}
  {#if originals.length || message.extra?.length}
    <div class="session-files">
      <strong>{t('附件', 'Attachments')}</strong>
      {#each originals as file (file.id)}
        {@render downloadLink('/attachments/' + encodeURIComponent(file.id), t('下载原件', 'Download original') + ' · ' + file.name)}
      {/each}
      {#each message.extra ?? [] as extra, index}
        {#if extra && typeof extra === 'object'}
          <div>
            <span>{extra.name || extra.type || t('附件', 'Attachment')}</span>
            {#if !originals.some((file) => file.index === index) && !extra._archiveDownloads?.some((file) => file.original)}
              <small>{t('仅有 WebUI 保存的版本', 'Only the WebUI version is available')}</small>
            {/if}
            {#each extra._archiveDownloads ?? [] as file (file.id)}
              {@render downloadLink('/attachments/' + encodeURIComponent(file.id), (file.original ? t('下载原件', 'Download original') : t('下载 WebUI 版本', 'Download WebUI version')) + ' · ' + file.name)}
            {/each}
            {#if extra.content}<details><summary>{t('附件文本', 'Attachment text')}</summary><pre>{extra.content}</pre></details>{/if}
          </div>
        {/if}
      {/each}
    </div>
  {/if}
{/snippet}

{#snippet body(message: ArchivedMessage)}
  {#if message.reasoningContent || message.thinking}
    <details><summary>{t('推理内容', 'Reasoning')}</summary><pre use:appendText={{value: message.reasoningContent || message.thinking || '', generation}}>{serverReasoning}</pre></details>
  {/if}
  {#if message.content != null && message.content !== ''}
    <div class="session-text" use:appendText={{value: displayValue(message.content), generation}}>{serverBody}</div>
  {/if}
  {#if published}{@render files(published)}{/if}
  {#if streaming}
    <small class="session-placeholder">{published ? t('下载使用已归档版本。', 'Downloads use the archived version.') : t('等待归档', 'Awaiting archive')}</small>
  {/if}
  <details class="session-metadata">
    <summary>{t('消息信息', 'Message details')}</summary>
    <dl>
      <dt>{t('消息 ID', 'Message ID')}</dt><dd>{message.id}</dd>
      {#if message.parent}<dt>{t('父节点', 'Parent')}</dt><dd>{message.parent}</dd>{/if}
      {#if message.toolCallId}<dt>{t('调用 ID', 'Call ID')}</dt><dd>{message.toolCallId}</dd>{/if}
    </dl>
    {#if published?._archiveExportId}
      {@render downloadLink('/messages/' + encodeURIComponent(published._archiveExportId) + '/export', t('下载完整消息 JSON', 'Download full message JSON'))}
    {/if}
  </details>
  {#if downloadFailed}
    <small role="status">{t('下载未开始，请重新点击当前归档的下载链接。', 'Download did not start. Choose the current archive link again.')}</small>
  {/if}
{/snippet}


{@render body(message)}
{#if calls.length || results.length}
  <details class="session-tools" bind:open={toolsOpen}>
    <summary>{t('工具调用', 'Tool calls')} ({calls.length})</summary>
    {#if toolsOpen}
    {#each calls as call, index}
      <section>
        <h3>{call.function?.name || call.id || t('工具', 'Tool')}</h3>
        {#if call.function?.arguments}<pre>{displayValue(call.function.arguments)}</pre>{/if}
        {#each resultGroups.get(index) ?? [] as result (result.id)}
          {@render resultLink(result)}
        {:else}
          <small>{t('没有明确关联到此调用的结果。', 'No result is specifically linked to this call.')}</small>
        {/each}
      </section>
    {/each}
    {#if resultGroups.has(-1)}
      <section>
        <h3>{t('此消息的其他关联结果', 'Other results linked to this message')}</h3>
        {#each resultGroups.get(-1)! as result (result.id)}{@render resultLink(result)}{/each}
      </section>
    {/if}
    {/if}
  </details>
{/if}

{#snippet resultLink(result: TreeNode)}
  <button class="text-action session-result-link" data-result-id={result.id} onclick={() => select(result.id)}>{t('查看工具结果', 'View tool result')} · {result.preview || result.id}</button>
{/snippet}
