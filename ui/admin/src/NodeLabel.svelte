<script lang="ts">
  import { tick } from 'svelte';
  import type { TreeNode } from './session-tree';

  let { node, fallback, hovered, readLabel, onLabelError, retryHint = '' }: {
    node: TreeNode;
    fallback: string;
    hovered: boolean;
    readLabel: (id: string, cursor: string | null) => Promise<{ text: string; nextCursor: string | null }>;
    onLabelError?: (error: unknown) => void;
    retryHint?: string;
  } = $props();

  let viewport: HTMLSpanElement;
  let text: HTMLSpanElement;
  let moving = $state<string | null>(null);
  let readFailed = $state(false);
  const id = $derived(node.id);
  const preview = $derived(node.preview);
  const labelTruncated = $derived(node.labelTruncated);
  const generationId = $derived((node as TreeNode & {generation?: number}).generation);
  const idle = $derived(labelTruncated ? preview + '…' : preview || fallback);

  $effect(() => {
    if (!hovered) return;
    const messageId = id;
    const truncated = labelTruncated;
    generationId;
    const initial = preview || fallback;
    const clip = viewport;
    const label = text;
    const read = readLabel;
    const report = onLabelError;
    const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
    const observer = new ResizeObserver(() => measure());
    let timer: number;
    let prefetchTimer: number;
    let endOfWindow: (() => void) | undefined;
    let generation = 0;
    let animation: Animation | undefined;
    let distance = 0;
    let windowText = initial;
    let cursor: string | null = null;
    let loading = false;
    const windowLimit = 16384;

    function offset() {
      return Math.min(distance, Number(animation?.currentTime ?? 0) * 50 / 1000);
    }

    function scheduleContinuation() {
      clearTimeout(prefetchTimer);
      if (!cursor || loading) return;
      // Keep one page ready for the transition. At 50 px/s a 1.5s lead is 75 px.
      const remainingMs = (distance - offset()) * 1000 / 50;
      prefetchTimer = window.setTimeout(() => void load(generation, false), Math.max(0, remainingMs - 1500));
    }

    function atEnd() {
      if (endOfWindow) {
        const resume = endOfWindow;
        endOfWindow = undefined;
        resume();
      } else if (cursor && !loading) {
        clearTimeout(prefetchTimer);
        void load(generation, false);
      }
    }

    function measure(continueFrom?: number) {
      const zoom = label.currentCSSZoom || 1;
      const overflow = (label.getBoundingClientRect().width - clip.getBoundingClientRect().width) / zoom;
      const next = Math.max(0, overflow);
      if (next === distance && continueFrom === undefined) return;
      // A font or viewport resize after the animation has ended should keep the end visible.
      const start = continueFrom ?? (animation?.playState === 'finished' ? next : offset());
      animation?.cancel();
      animation = undefined;
      distance = next;
      if (!distance) {
        atEnd();
        return;
      }
      animation = label.animate(
        [{ transform: 'translateX(0)' }, { transform: `translateX(${-distance}px)` }],
        { duration: distance * 1000 / 50, easing: 'linear', fill: 'forwards' }
      );
      animation.currentTime = Math.min(start, distance) * 1000 / 50;
      const running = animation;
      running.onfinish = () => {
        if (running === animation) atEnd();
      };
      scheduleContinuation();
    }

    // Discard text after it has scrolled past. Keep overlap so the visible suffix
    // and its shaping survive an API boundary, including emoji or combining marks.
    function trimWindow() {
      const value = label.firstChild;
      if (!value || value.nodeType !== Node.TEXT_NODE || windowText.length <= windowLimit) return offset();
      const midpoint = windowText.length - windowLimit / 2;
      let cut = new Intl.Segmenter().segment(windowText).containing(midpoint)?.index ?? midpoint;
      // A single pathological grapheme can be longer than the whole scroll window.
      // Keep its visible tail bounded and never cut a Unicode surrogate pair in half.
      if (cut < midpoint / 2) {
        cut = midpoint;
        if (windowText.charCodeAt(cut) >= 0xdc00 && windowText.charCodeAt(cut) <= 0xdfff) cut++;
      }
      const range = document.createRange();
      range.setStart(value, cut);
      range.setEnd(value, windowText.length);
      const zoom = label.currentCSSZoom || 1;
      const discarded = (label.getBoundingClientRect().width - range.getBoundingClientRect().width) / zoom;
      const start = Math.max(0, offset() - discarded);
      windowText = windowText.slice(cut);
      return start;
    }

    async function load(token: number, first: boolean) {
      loading = true;
      try {
        do {
          const page = await read(messageId, cursor);
          if (generation !== token) return;
          // The next page can arrive before the tail is read. Hold it outside the DOM
          // until the old window finishes, so even a narrow/zero-width suffix is safe to trim.
          if (!first && windowText.length > windowLimit && animation && animation.playState !== 'finished') {
            await new Promise<void>(resolve => { endOfWindow = resolve; });
            if (generation !== token) return;
          }
          const start = first ? offset() : trimWindow();
          windowText = first ? page.text : windowText + page.text;
          first = false;
          moving = windowText;
          cursor = page.nextCursor;
          await tick();
          if (generation !== token) return;
          measure(start);
          // Prefetch nearby text. A long label advances through bounded windows
          // as the reader reaches their ends, instead of loading the full message.
        } while (cursor && (windowText.length <= windowLimit || !distance || offset() >= distance));
      } catch (error) {
        if (generation === token) {
          cursor = null;
          const start = offset();
          moving = windowText + '…';
          readFailed = true;
          report?.(error);
          await tick();
          if (generation === token) measure(start);
        }
      } finally {
        if (generation === token) {
          loading = false;
          scheduleContinuation();
        }
      }
    }

    function stop() {
      generation++;
      clearTimeout(timer);
      clearTimeout(prefetchTimer);
      endOfWindow?.();
      endOfWindow = undefined;
      observer.disconnect();
      if (animation) animation.onfinish = null;
      animation?.cancel();
      animation = undefined;
      distance = 0;
      cursor = null;
      loading = false;
      windowText = initial;
      moving = null;
      readFailed = false;
    }

    function schedule() {
      stop();
      if (reducedMotion.matches) return;
      const token = generation;
      timer = window.setTimeout(async () => {
        moving = initial;
        await tick();
        if (generation !== token) return;
        measure();
        observer.observe(clip);
        observer.observe(label);
        if (truncated) void load(token, true);
      }, 300);
    }

    reducedMotion.addEventListener('change', schedule);
    schedule();
    return () => {
      reducedMotion.removeEventListener('change', schedule);
      stop();
    };
  });
</script>

<span class="node-label-viewport" title={readFailed ? retryHint : undefined} bind:this={viewport}>
  <span class="node-label-text" class:scrolling={moving !== null} bind:this={text}>{moving ?? idle}</span>
</span>

<style>
  .node-label-viewport { display: block; min-width: 0; width: 100%; overflow: hidden; text-align: left; }
  .node-label-text { display: block; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .node-label-text.scrolling { width: max-content; text-overflow: clip; }
</style>
