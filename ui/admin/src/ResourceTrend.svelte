<script lang="ts" generics="T extends Observation">
  import { trend, timeOf, type Observation, type Metric } from './resources';

  let { samples, metric, label, format, seconds, interval, ceiling, timeline }: {
    samples: T[];
    timeline?: Observation[];
    metric: Metric<T>;
    label: string;
    format: (value: number) => string;
    seconds: number;
    interval: number;
    ceiling?: number;
  } = $props();

  let width = $state(320);
  const plot = $derived(trend(samples, metric, seconds, interval, ceiling, width, timeline));
  let inspected = $state<number>();
  let focused = $state(false);
  const index = $derived(plot.points.findIndex(p => p.at === inspected));
  const current = $derived(index < 0 ? plot.points.length - 1 : index);
  const point = $derived(plot.points[current]);
  const reading = $derived(point && timeOf(point.at) + ' · ' + format(point.value));

  function inspect(event: PointerEvent & { currentTarget: HTMLInputElement }) {
    const box = event.currentTarget.getBoundingClientRect();
    if (!box.width || !plot.points.length) return;
    const x = 320 * (event.clientX - box.left) / box.width;
    inspected = plot.points.reduce((a, b) => Math.abs(a.x - x) < Math.abs(b.x - x) ? a : b).at;
  }
</script>

<div class="res-plot" bind:clientWidth={width}>
  <svg viewBox="0 0 320 50" preserveAspectRatio="none" aria-hidden="true">
    <path d="M0,3H320M0,25H320M0,47H320" stroke="var(--line)" stroke-dasharray="2 3"/>
    {#if point}
      <path d={plot.fill} fill="currentColor" fill-opacity=".09" />
      <path d={plot.line} fill="none" stroke="currentColor" stroke-width="1.8"
        stroke-linecap="round" stroke-linejoin="round" vector-effect="non-scaling-stroke" />
      <circle cx={point.x} cy={point.y} r="2.8" fill="currentColor" />
    {/if}
  </svg>
  {#if point}
    <input type="range" aria-label={label} min="0" max={plot.points.length - 1}
      value={current} aria-valuetext={reading}
      onpointermove={inspect} onpointerleave={() => inspected = undefined}
      oninput={e => inspected = plot.points[e.currentTarget.valueAsNumber]?.at}
      onfocus={() => focused = true}
      onblur={() => { focused = false; inspected = undefined; }} />
    {#if focused || index >= 0}
      <span aria-hidden="true" class:right={point.x < 160}>{reading}</span>
    {/if}
  {/if}
</div>

<style>
  .res-plot {
    position: relative;
    height: 48px;
    color: var(--resource-tone, var(--green));
    margin: 5px 3px;
  }
  svg, input {
    position: absolute;
    inset: 0;
    margin: 0;
    width: 100%;
    height: 100%;
  }
  svg { overflow: visible; }
  input { opacity: 0; cursor: crosshair; }
  .res-plot:focus-within { outline: 2px solid currentColor; outline-offset: 3px; }
  span {
    position: absolute;
    top: 0;
    left: 0;
    background: var(--ink);
    color: white;
    padding: 3px 7px;
    font-size: 12px;
    border-radius: 4px;
    pointer-events: none;
  }
  .right { left: auto; right: 0; }
</style>
