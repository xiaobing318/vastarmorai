import { materialReadTimeoutMs } from '../src/materials';

// Stall exactly one GET, ignoring its signal like a late proxy or a buffered response.
// Only advance its deadline. Other timers, including the polling interval, stay real.
export async function stallRead(route, phase, start) {
  const {fetch, setTimeout} = window;
  const held = Promise.withResolvers();
  let timeout, expire, signal;
  window.setTimeout = (callback, ms, ...args) => {
    if (ms === materialReadTimeoutMs) timeout = callback;
    return setTimeout(callback, ms, ...args);
  };
  window.fetch = async (url, options) => {
    if (options.method !== 'GET' || !new URL(url, location.href).pathname.endsWith('/materials-sync/' + route))
      return fetch(url, options);
    if (signal) throw Error('Overlapping reads for ' + route);
    signal = options.signal;
    expire = timeout;
    if (phase === 'headers') await held.promise;
    return {ok: true, status: 200, json: () => held.promise};
  };
  try {
    await start();
    if (!expire || !signal || signal.aborted) throw Error('Missing deadline or interrupted read for ' + route);
  } finally {
    window.setTimeout = setTimeout;
    window.fetch = fetch;
  }
  return {
    signal,
    release: held.resolve,
    async timeout() {
      expire();
      await new Promise(resolve => setTimeout(resolve, 0));
      if (!signal.aborted) throw Error('Unbounded GET ' + route);
    },
  };
}
