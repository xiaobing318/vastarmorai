<script lang="ts">
  import { onMount } from 'svelte';
  import { ApiError, knowledgeRoot as root, type api, type Localize } from './api';
  import { readMaterial, writeMaterial, unknownWrite, bytes, libraryError } from './materials';
  import { accept, batchIssue, caption, fileIssue, importNotice, suffix, targetName, uploadOrder,
    type Entry, type StatusUpdate, type Preview, type Upload } from './knowledge';

  let { t, request, entries, revision, disabled, target, readError, onretry, oncancel, oncommit }: {
    t: Localize; request: typeof api; entries: Entry[]; revision: string; disabled: boolean;
    target: string; readError: unknown; onretry: () => Promise<void>;
    oncancel: () => void; oncommit: (dataset: string, batchId: string) => void;
  } = $props();
  let dialog: HTMLDialogElement;
  let collection = $state(''), composing = $state(false), append = $state(false), url = $state(''), replacement = $state('');
  const dataset = $derived(target || (composing ? '' : collection.trim().normalize('NFC')));
  const duplicate = $derived(!target && !append && entries.some(item => item.dataset === dataset));
  const existing = $derived(target || (append ? dataset : ''));
  let files = $state.raw<Upload[]>([]);
  let picker = $state<HTMLInputElement>(), folder = $state<HTMLInputElement>();
  const targets = $derived(files.length === 1 && existing
    ? entries.filter(item => item.dataset === existing && suffix(item.name) === suffix(files[0].name)
      && item.name !== files[0].name && !item.name.startsWith('https://')) : []);
  const selected = $derived(files.length === 1 && replacement ? [{ ...files[0], name: replacement }] : files);
  const size = $derived(selected.reduce((n, item) => n + item.file.size, 0));
  const count = $derived(selected.length + Number(!!url.trim()));
  const invalid = $derived(selected.filter(item => fileIssue(item, t)));
  let staged = $state.raw<{ id: string; revision: string; items: Preview[] }>();
  let draftId = $state(''), uncertain = $state(false);
  let operation = $state<'upload' | 'commit' | 'discard' | 'check' | ''>(''), progress = $state(0);
  let error = $state(''), skipped = $state('');
  const locked = $derived(!!operation || !!draftId);
  const cleanupFailed = $derived(!!draftId && !operation && !staged);
  let controller: AbortController | undefined;

  function add(input: HTMLInputElement) {
    if (!input.files?.length) return;
    if (files.length + input.files.length > 512) {
      error = t('本次选择超过 512 个文件，请分批添加。', 'This selection exceeds 512 files. Add a smaller batch.');
    } else {
      files = [...files, ...Array.from(input.files, file => ({ name: targetName(file), file }))];
      error = replacement = skipped = '';
    }
    input.value = '';
  }

  function clear() {
    files = [];
    replacement = url = error = skipped = '';
  }

  function removeInvalid() {
    skipped = t('已移除', 'Removed') + ' ' + invalid.length + ' ' + t('份不支持的文件。', 'unsupported files.');
    files = files.filter(item => !fileIssue(item, t));
    error = replacement = '';
  }

  onMount(() => {
    dialog.showModal();
    return () => {
      controller?.abort();
      if (draftId && !uncertain && operation !== 'commit' && operation !== 'discard') {
        // A departed session can no longer retry cleanup. Its drafts expire automatically.
        void request(root + '/control', 'POST', { id: draftId, action: 'cancel' })
          .catch(() => console.warn('Could not discard the import draft. It will expire automatically.'));
      }
    };
  });

  function finish(batchId = '') {
    draftId = '';
    dialog.close();
    if (batchId) oncommit(dataset, batchId);
    else oncancel();
  }

  async function discard(close: boolean) {
    if (uncertain || (operation && operation !== 'upload')) return;
    controller?.abort();
    if (!draftId) {
      if (close) finish();
      return;
    }
    operation = 'discard';
    staged = undefined;
    controller = new AbortController();
    const { signal } = controller;
    try {
      await writeMaterial(request, root + '/control', { id: draftId, action: 'cancel' }, signal);
      if (signal.aborted) return;
      draftId = '';
      progress = 0;
      if (close) finish();
    } catch (e) {
      if (signal.aborted) return;
      if (e instanceof ApiError && e.status === 409 && ['invalid_job', 'invalid_batch', 'materials_busy'].includes(e.code)) {
        // A commit can still complete between a lost response and a request to discard the draft.
        uncertain = true;
        await checkCommit();
      } else error = t('未能确认草稿已取消，请重试。', 'Draft cancellation was not confirmed. Try again.') + ' ' + libraryError(e, t);
    } finally {
      if (!signal.aborted) operation = '';
    }
  }

  async function preview() {
    if (locked || disabled || duplicate || composing) return;
    error = batchIssue(dataset, selected, url.trim(), t);
    if (error) return;
    operation = 'upload';
    progress = 0;
    controller = new AbortController();
    const { signal } = controller;
    const snapshot = revision;
    const operationId = Array.from(crypto.getRandomValues(new Uint8Array(16)),
      value => value.toString(16).padStart(2, '0')).join('');
    draftId = operationId;
    let name = '';
    try {
      const items: Preview[] = [];
      const { id } = await writeMaterial<{ id: string }>(request, root + '/create',
        { dataset, revision: snapshot, operationId, mode: existing ? 'append' : 'new' }, signal);
      signal.throwIfAborted();
      if (id !== operationId) throw new ApiError(409, 'invalid_batch', '');
      for (const item of uploadOrder(selected)) {
        name = item.name;
        const params = new URLSearchParams({ id, name });
        items.push(await request<Preview>(root + '/upload?' + params, 'POST', item.file, signal));
        signal.throwIfAborted();
        progress++;
      }
      if (url.trim()) {
        name = t('公开网页', 'Public web page');
        items.push(await request<Preview>(root + '/url', 'POST', { id, url: url.trim() }, signal));
        signal.throwIfAborted();
        progress++;
      }
      staged = { id, revision: snapshot, items };
    } catch (e) {
      if (signal.aborted) return;
      error = (name ? name + ' · ' : '') + importNotice(libraryError(e, t), t);
      await discard(false);
    } finally {
      if (!signal.aborted) operation = '';
    }
  }

  async function checkCommit() {
    if (!uncertain || !draftId || operation === 'check') return;
    operation = 'check';
    controller = new AbortController();
    const { signal } = controller;
    try {
      const query = new URLSearchParams({ revision, batchId: draftId });
      const result = await readMaterial<StatusUpdate>(request, root + '/status?' + query, signal);
      if (signal.aborted) return;
      if (result.batches?.some(batch => batch.id === draftId)) finish(draftId);
      else error = t('提交结果未知，尚未查到该批次。请稍后按批次号核对。', 'Outcome unknown. This batch was not found. Check the batch ID again later.');
    } catch (e) {
      if (!signal.aborted) error = t('提交结果暂时未知，请重新查询。', 'Submission status is unknown. Check again.') + ' ' + libraryError(e, t);
    } finally {
      if (!signal.aborted) operation = '';
    }
  }

  async function commit() {
    if (!staged || staged.revision !== revision || operation || disabled || uncertain) return;
    operation = 'commit';
    error = '';
    controller = new AbortController();
    const { signal } = controller;
    try {
      const { batchId } = await writeMaterial<{ batchId: string }>(request, root + '/commit', { id: staged.id }, signal);
      if (signal.aborted) return;
      if (batchId === draftId) finish(batchId);
      else {
        uncertain = true;
        await checkCommit();
      }
    } catch (e) {
      if (signal.aborted) return;
      if (!unknownWrite(e)) error = libraryError(e, t);
      else {
        uncertain = true;
        await checkCommit();
      }
    } finally {
      if (!signal.aborted) operation = '';
    }
  }
</script>

<dialog class="account-dialog" bind:this={dialog} aria-labelledby="import-heading"
  oncancel={event => { event.preventDefault(); if (!composing) void discard(true); }}>
  <header>
    <h2 id="import-heading">{existing ? t('录入资料', 'Import materials') + ' · ' + existing : t('新建资料集', 'New collection')}</h2>
    <p class="quiet">{t('请只录入可公开的资料。回答可能展示整张高清图片、整页 PDF、表格或文字摘录。模型可能漏判，请先移除隐私和内部信息。原件留在本机，问答不提供原件下载。',
      'Only import public material. Answers may show full-resolution images, entire PDF pages, tables or excerpts. The model can miss sensitive details. Remove private and internal information first. Originals stay on this device and cannot be downloaded from chat.')}</p>
  </header>
  <fieldset class="form-shell" disabled={locked}>
    <div class="fields">
      {#if !target}
        <div>
          <label class="field">{t('资料集名称', 'Collection name')}
            <input id="collection-name" autocomplete="off" placeholder={t('例如 AMDGPU 性能测试', 'For example, AMDGPU benchmarks')}
              oncompositionstart={() => composing = true}
              oncompositionend={event => { composing = false; collection = event.currentTarget.value; }}
              oninput={event => { collection = event.currentTarget.value; append = false; replacement = error = ''; }} />
          </label>
          {#if duplicate}
            <p class="feedback warning" role="alert">{t('同名资料集已存在。', 'This collection exists.')}
              <button class="text-action" onclick={() => append = true}>{t('追加到此资料集', 'Append here')}</button>
            </p>
          {/if}
        </div>
      {/if}
      <label class="field">{t('公开网页（可选）', 'Public web page (optional)')}
        <input type="url" bind:value={url} oninput={() => error = ''} placeholder="https://" autocomplete="off" />
      </label>
    </div>
    <div class="actions">
      <input hidden type="file" {accept} multiple bind:this={picker} aria-label={t('文件', 'Files')}
        onchange={event => add(event.currentTarget)} />
      <input hidden type="file" webkitdirectory multiple bind:this={folder} aria-label={t('目录', 'Directory')}
        onchange={event => add(event.currentTarget)} />
      <button onclick={() => picker?.click()}>{t('选择文件', 'Choose files')}</button>
      <button onclick={() => folder?.click()}>{t('选择目录', 'Choose folder')}</button>
      {#if count}<button class="text-action" onclick={clear}>{t('清空选择', 'Clear selection')}</button>{/if}
    </div>
    <p class="quiet">{t('支持文本、图片、PDF、Word、PPT、Excel 和 HTML。动图和视频最长 5 分钟，视频支持 MP4（H.264）和 WebM（VP9）。只分析抽取的画面，不分析音频。可多次添加文件和目录，每件最多 32 MiB，每批最多 512 件、512 MiB。',
      'Text, images, PDFs, Word, PowerPoint, Excel and HTML. Animated GIFs, MP4 (H.264) and WebM (VP9) can be up to 5 minutes long. Analysis covers sampled frames only and skips audio. Add files and folders together. Maximum 32 MiB per file, 512 items and 512 MiB per batch.')}</p>
    {#if targets.length}
      <label class="field">{t('导入目标', 'Import target')}
        <select bind:value={replacement}>
          <option value="">{t('使用所选文件名', 'Use selected file name')} · {files[0].name}</option>
          {#each targets as entry}
            <option value={entry.name}>{t('替换', 'Replace')} · {entry.name}</option>
          {/each}
        </select>
      </label>
    {/if}
  </fieldset>

  {#if staged}
    <h3>{t('导入预览', 'Import preview')} · {dataset} · {staged.items.length}</h3>
    <ul>
      {#each staged.items as item}
        <li>
          <span><b>{caption(item.change, t)}</b> · {item.name}
            {#if item.restricted && item.change === 'replace'}
              <small>{t('原资料已受限。确认替换后，即使内容相同，新件也可能在当前服务版本恢复使用。历史版本的限制不变。',
                'The original is restricted. Confirming replacement may restore use in the active version even for identical content. Earlier versions keep their restrictions.')}</small>
            {/if}
            {#each item.warnings as warning}<small>{importNotice(warning, t)}</small>{/each}
          </span>
          <span class="quiet">{bytes(item.size)}</span>
        </li>
      {/each}
    </ul>
    {#if revision !== staged.revision}
      <p class="feedback warning" role="alert">{t('资料版本已变化，请返回重新预览。', 'The library has changed. Go back to preview again.')}</p>
    {:else}
      <p class="quiet">{t('在此资料集中，相对路径相同的资料会在导入成功后替换。未选中的资料将保留。预览 30 分钟后失效。', 'Matching paths are replaced after a successful import. Unselected items remain. This preview expires in 30 minutes.')}</p>
    {/if}
    <div class="actions">
      {#if !uncertain}
        <button class="primary" disabled={!!operation || disabled || revision !== staged.revision} onclick={commit}>
          {operation ? t('正在提交…', 'Submitting…') : t('确认导入', 'Confirm import')}</button>
        <button disabled={!!operation} onclick={() => { error = ''; void discard(false); }}>{t('返回修改', 'Back to selection')}</button>
      {/if}
    </div>
  {:else}
    {#if files.length}
      <details>
        <summary>{t('已选文件', 'Selected files')} · {files.length} · {bytes(size)}</summary>
        <ul>
          {#each selected as item, i}
            {@const issue = fileIssue(item, t)}
            <li>
              <span>{item.name} · {bytes(item.file.size)}{#if issue}<small>{issue}</small>{/if}</span>
              <button class="text-action" disabled={locked} onclick={() => {
                files = files.filter((_, index) => index !== i);
                error = replacement = '';
              }}>{t('移除', 'Remove')}</button>
            </li>
          {/each}
        </ul>
      </details>
    {/if}
    {#if invalid.length}
      <div class="feedback warning" role="alert">{invalid.length} {t('份文件无法导入，请展开已选文件查看原因。', 'files cannot be imported. Expand the list for details.')}
        <button class="text-action" disabled={locked} onclick={removeInvalid}>{t('移除这些文件', 'Remove these files')}</button>
      </div>
    {/if}
    {#if skipped}<p class="quiet" role="status">{skipped}</p>{/if}
    <div class="actions">
      {#if operation === 'upload'}
        <progress value={progress} max={count} aria-label={t('上传进度', 'Upload progress')}></progress>
        <span role="status">
          {#if url.trim() && progress === selected.length}
            {t('正在获取公开网页和配图，大图可能需要几分钟。', 'Fetching the public page and its images. Large images may take a few minutes.')}
          {:else}
            {t('正在上传', 'Uploading')} {progress} / {count}
          {/if}
        </span>
      {:else if !uncertain && !cleanupFailed}
        <button class="primary" data-action="preview" disabled={disabled || locked || duplicate || !count || !dataset || !!invalid.length} onclick={preview}>
          {t('上传并预览', 'Upload and preview')}</button>
        {#if disabled}<span class="quiet">{t('正在等待资料库就绪', 'Waiting for the library')}</span>{/if}
      {/if}
    </div>
  {/if}
  {#if readError}
    <p class="feedback error" role="alert">{libraryError(readError, t)}
      <button class="text-action" disabled={!!operation} onclick={onretry}>{t('重试读取', 'Retry read')}</button>
    </p>
  {/if}
  {#if error}<p class="feedback error" role="alert">{error}</p>{/if}
  {#if uncertain}
    <p class="quiet">{t('批次', 'Batch')} · {draftId}</p>
    <button disabled={!!operation} onclick={() => finish()}>{t('关闭并稍后核对', 'Close and check later')}</button>
    <button class="primary" disabled={!!operation} onclick={checkCommit}>{t('查询提交结果', 'Check submission')}</button>
  {/if}
  <button data-action="discard" disabled={uncertain || (!!operation && operation !== 'upload')} onclick={() => discard(true)}>
    {operation === 'discard' ? t('正在取消…', 'Cancelling…') :
      cleanupFailed ? t('重试取消', 'Retry cancellation') : t('取消本次录入', 'Cancel import')}
  </button>
</dialog>

<style>
  dialog.account-dialog { width: min(700px, calc(100% - 32px)); padding: var(--inset); font-size: 14px; overflow-wrap: anywhere; }
  fieldset, .fields { display: grid; gap: 12px; }
  .account-dialog .field, fieldset .actions { margin: 0; }
  fieldset, h3, dialog > .actions, details, button[data-action=discard] { margin-top: 16px; }
  .fields { grid-template-columns: repeat(auto-fit, minmax(min(190px, 100%), 1fr)); }
  .fields > div, label { min-width: 0; }
  select, input, progress { max-width: 100%; }
  select { width: 100%; }
  h2, ul, summary { margin-bottom: 6px; }
  ul { list-style: none; padding: 0; max-height: 15rem; overflow: auto; }
  li { display: flex; gap: 12px; justify-content: space-between; align-items: center; padding: 7px 0; border-top: 1px solid var(--line); }
  li > :last-child { flex: none; }
  small { display: block; color: #944117; }
  b, summary { color: var(--green); }
  progress { accent-color: var(--green); }
</style>
