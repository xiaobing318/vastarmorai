// These fixtures contain synthetic values only. The browser never contacts an external document.
export function sheetFixture({ status, response, candidate, expect }) {
  const manual = [
    {sheetId: 'row', origin: 'manual', title: 'row.csv', entryId: 'row', counts: {pending: 4, automatic: 0, restricted: 0}},
    {sheetId: 'other', origin: 'manual', title: 'missing.csv', entryId: 'other', counts: {pending: 0, automatic: 0, restricted: 1}},
  ];
  const website = Array.from({length: 21}, (_, i) => ({
    sheetId: 'sheet-' + i, origin: 'official', title: candidate.title + ' ' + (i + 1), path: candidate.path,
    counts: {pending: 0, automatic: 1, restricted: 30}, restricted: true,
  }));
  const sheet = website[0];
  const items = Array.from({length: 56}, (_, i) => ({
    itemId: 'fact-' + i, location: 'P' + (i + 1), text: candidate.text, basis: candidate.basis,
    proof: candidate.proof, scope: candidate.scope, condition: candidate.condition, state: 'pending',
    choices: ['accept', 'original', 'guide'], original: {text: '<b id="untrusted-original">样例原文 ' + i + '</b>'},
  }));
  Object.assign(items[0], {state: 'automatic', choices: ['original', 'guide'], original: {visual: true, sha256: candidate.sha256}});
  Object.assign(items[3], {state: 'restricted', choices: [], reason: '文件无法解析'});
  items[4].proof = {...candidate.proof, decision: 'conflict'};
  let receipt;
  const batches = [];
  const binding = () => ({version: status.version, revision: status.revision, epoch: 7});
  return {
    batches, sheet, split: false, rejectFirst: false, failNext: false, aborts: 0, lookups: 0,
    async serve(path, params, body) {
      if (!body && !path.includes('operations')) {
        const n = Number(params.get('page')), size = Number(params.get('pageSize'));
        expect(n >= 1 && size === 20 && params.get('version') === String(status.version) &&
          params.get('revision') === status.revision, 'Wrong sheet revision or page');
        const page = rows => ({...binding(), total: rows.length, items: rows.slice((n - 1) * size, n * size)});
        if (path === '/review-sheets') {
          const visible = params.get('origin') === 'manual' ? manual : website;
          const state = params.get('state');
          return response(page(visible.filter(item => state === 'all' || item.counts[state])));
        }
        if (path === '/review-sheets/row') return response({...manual[0], ...page(items.slice(5, 9)), snapshot: 'manual'});
        expect(path === '/review-sheets/sheet-0', 'Wrong source document');
        return response({...sheet, ...page(items), snapshot: this.split && n === 2 ? 'changed' : 'one'});
      }
      if (path === '/review-sheets/stage') {
        const {operationId, sheetId, seq, last} = body;
        expect(body.version === status.version && body.revision === status.revision && body.epoch === 7 &&
          body.snapshot === 'one' && sheetId === sheet.sheetId, 'Stage lost the document binding');
        if (this.rejectFirst && seq === 0) {
          this.rejectFirst = false;
          return response({error: 'invalid_fields'}, 400);
        }
        if (!seq) batches.push([]);
        const chunks = batches.at(-1);
        expect(chunks.length === seq && body.items.length <= 50 && new TextEncoder().encode(JSON.stringify(body)).length <= 32768,
          'Duplicate, oversized or out-of-order chunk');
        chunks.push(body);
        receipt = {operationId, sheetId, seq, state: last ? 'staged' : 'staging', digest: last ? 'digest' : undefined};
        if (!seq && !this.failNext) throw Error('lost stage acknowledgement');
        return response(receipt);
      }
      if (path === '/review-sheets/commit') {
        expect(body.operationId === receipt.operationId && body.digest === 'digest' && Object.keys(body).length === 2,
          'Wrong staged digest or operation');
        if (this.failNext) {
          this.failNext = false;
          receipt = {operationId: body.operationId, sheetId: sheet.sheetId, state: 'failed'};
          return response(receipt);
        }
        candidate.status = 'approved';
        receipt = {operationId: body.operationId, sheetId: sheet.sheetId, state: 'processing'};
        throw Error('lost commit acknowledgement');
      }
      if (path === '/review-sheets/operations/' + receipt.operationId + '/abort') {
        expect(body && !Object.keys(body).length && ['staged', 'failed'].includes(receipt.state), 'Invalid abort');
        if (receipt.state === 'failed') {
          this.aborts++;
          if (this.aborts === 1) {
            this.offline = true;
            throw Error('failed to send acknowledgement');
          }
          receipt.state = 'aborted';
          if (this.aborts === 2) throw Error('lost acknowledgement after closing failure');
        }
        receipt.state = 'aborted';
        return response(receipt);
      }
      this.lookups++;
      if (this.offline) throw Error('offline');
      if (path !== '/review-sheets/operations/' + receipt?.operationId) return response({error: 'review_missing'}, 404);
      expect(!body, 'Wrong receipt lookup');
      const reply = {...receipt};
      if (receipt.state === 'processing') Object.assign(receipt, {state: 'done', accepted: 51, original: 1, guided: 1});
      return response(reply);
    },
  };
}
