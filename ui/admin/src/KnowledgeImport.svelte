<script lang="ts">
  import { onDestroy } from 'svelte';
  import { knowledgeRoot as root, type api, type Localize } from './api';
  import { bytes, libraryError } from './materials';
  import { accept, batchIssue, caption, fileIssue, suffix, targetName, uploadOrder,
    type Entry, type Preview, type Upload } from './knowledge';

  let { t, request, entries, revision, disabled, oncommit }: {
    t: Localize; request: typeof api; entries: Entry[]; revision: string; disabled: boolean;
    oncommit: (dataset: string) => void;
  } = $props();
  let collection = $state(''), existing = $state(''), url = $state(''), replacement = $state('');
  const datasets = $derived([...new Set(entries.map(item => item.dataset))]);
  const dataset = $derived(existing || collection.trim().normalize('NFC'));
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
  let operation = $state<'upload' | 'commit' | ''>(''), progress = $state(0);
  let error = $state(''), skipped = $state('');
  const locked = $derived(!!operation || !!staged);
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

  function discard(id: string) {
    // Uncommitted sessions also expire server-side if the connection is lost.
    void request(root + '/control', 'POST', { id, action: 'cancel' }).catch(() => {});
  }

  function edit() {
    if (staged) discard(staged.id);
    staged = undefined;
    error = '';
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

  onDestroy(() => {
    controller?.abort();
    if (staged && operation !== 'commit') discard(staged.id);
  });

  async function preview() {
    if (locked || disabled) return;
    error = batchIssue(dataset, selected, url.trim(), t);
    if (error) return;
    operation = 'upload';
    progress = 0;
    controller = new AbortController();
    const { signal } = controller;
    let id = '', name = '';
    const snapshot = revision;
    try {
      const items: Preview[] = [];
      ({ id } = await request<{ id: string }>(root + '/create', 'POST', { dataset, revision: snapshot }, signal));
      for (const item of uploadOrder(selected)) {
        name = item.name;
        const params = new URLSearchParams({ id, name });
        items.push(await request<Preview>(root + '/upload?' + params, 'POST', item.file, signal));
        progress++;
      }
      if (url.trim()) {
        name = url.trim();
        items.push(await request<Preview>(root + '/url', 'POST', { id, url: name }, signal));
        progress++;
      }
      signal.throwIfAborted();
      staged = { id, revision: snapshot, items };
    } catch (e) {
      if (id) discard(id);
      if (!signal.aborted) error = (name ? name + ' · ' : '') + libraryError(e, t);
    } finally {
      operation = '';
    }
  }

  async function commit() {
    if (!staged || staged.revision !== revision || operation || disabled) return;
    operation = 'commit';
    error = '';
    controller = new AbortController();
    const { signal } = controller;
    try {
      await request(root + '/commit', 'POST', { id: staged.id }, signal);
      if (!signal.aborted) {
        staged = undefined;
        clear();
        oncommit(dataset);
      }
    } catch (e) {
      if (!signal.aborted) error = libraryError(e, t);
    } finally {
      operation = '';
    }
  }
</script>

<section class="panel" aria-labelledby="import-heading">
  <header>
    <h2 id="import-heading">{t('录入资料', 'Import materials')}</h2>
    <p class="quiet">{t('请只录入可公开的资料。回答可能展示整张高清图片、整页 PDF、表格或文字摘录。模型可能漏判，请先移除隐私和内部信息。原件留在本机，问答不提供原件下载。',
      'Only import public material. Answers may show full-resolution images, entire PDF pages, tables or excerpts. The model can miss sensitive details. Remove private and internal information first. Originals stay on this device and cannot be downloaded from chat.')}</p>
  </header>
  <fieldset class="form-shell" disabled={locked}>
    <div class="fields">
      <label class="field">{t('资料集', 'Collection')}
        <select bind:value={existing} onchange={() => { replacement = error = ''; }}>
          <option value="">{t('新建资料集', 'New collection')}</option>
          {#each datasets as name}<option value={name}>{name}</option>{/each}
          {#if existing && !datasets.includes(existing)}<option value={existing}>{existing}</option>{/if}
        </select>
      </label>
      {#if !existing}
        <label class="field">{t('资料集名称', 'Collection name')}
          <input bind:value={collection} placeholder={t('例如 AMDGPU 性能测试', 'For example, AMDGPU benchmarks')} />
        </label>
      {/if}
      <label class="field">{t('公开网页（可选）', 'Public web page (optional)')}
        <input type="url" bind:value={url} placeholder="https://" autocomplete="off" />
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
    <p class="quiet">{t('文本、图片、PDF、Word、PPT、Excel 和 HTML。可以多次添加文件和目录，每件最多 32 MiB，每批最多 512 件、512 MiB。',
      'Text, images, PDFs, Word, PowerPoint, Excel and HTML. Add files and folders together. Maximum 32 MiB per file, 512 items and 512 MiB per batch.')}</p>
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
            {#each item.warnings as warning}<small>{warning}</small>{/each}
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
      <button class="primary" disabled={!!operation || disabled || revision !== staged.revision} onclick={commit}>
        {operation ? t('正在提交…', 'Submitting…') : t('确认导入', 'Confirm import')}</button>
      <button disabled={!!operation} onclick={edit}>{t('返回修改', 'Back to selection')}</button>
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
        <span role="status">{t('正在上传', 'Uploading')} {progress} / {count}</span>
        <button onclick={() => controller?.abort()}>{t('取消上传', 'Cancel upload')}</button>
      {:else}
        <button class="primary" disabled={disabled || !count || !dataset || !!invalid.length} onclick={preview}>
          {t('上传并预览', 'Upload and preview')}</button>
        {#if disabled}<span class="quiet">{t('正在等待资料库就绪', 'Waiting for the library')}</span>{/if}
      {/if}
    </div>
  {/if}
  {#if error}<p class="feedback error" role="alert">{error}</p>{/if}
</section>

<style>
  section { padding: var(--inset); font-size: 14px; overflow-wrap: anywhere; }
  fieldset, .fields { display: grid; gap: 12px; }
  fieldset, h3, section > .actions, details { margin-top: 16px; }
  .fields { grid-template-columns: repeat(auto-fit, minmax(min(190px, 100%), 1fr)); }
  label { min-width: 0; }
  select { width: 100%; }
  h2, ul, summary { margin-bottom: 6px; }
  ul { list-style: none; padding: 0; max-height: 15rem; overflow: auto; }
  li { display: flex; gap: 12px; justify-content: space-between; align-items: center; padding: 7px 0; border-top: 1px solid var(--line); }
  li > :last-child { flex: none; }
  small { display: block; color: #944117; }
  b, summary { color: var(--green); }
  progress { accent-color: var(--green); }
</style>
