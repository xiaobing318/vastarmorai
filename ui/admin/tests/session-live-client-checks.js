import { watchLiveDetail } from '../src/session-live';
import { watchArchive } from '../src/session-archive-reader';
import { ApiError } from '../src/api';

export async function checkActiveArchive(expect) {
  // A writer advances the revision between every strict pair of pages.
  const frames = [], calls = [], seeds = [];
  let selected = 'tail';
  const capture = Promise.withResolvers();
  const complete = Promise.withResolvers();
  const state = { id:'multi', epoch:1, currNode:'tail', syncState:'committed', coverage:null, manifestDigest:'eight' };
  const node = id => ({ id, parent:null, role:'user', preview:id, labelTruncated:false });
  const archive = watchArchive(async path => {
    const url = new URL(path, location.origin);
    calls.push(url);
    if (url.pathname.endsWith('/view')) {
      const id = url.searchParams.get('selected') ?? 'tail';
      return { ...state, revision:id === 'tail' ? 7 : 9, selectedId:id, nodes:[node(id)],
        nextCursor:null, messages:[{ id, role:'user', content:'Readable before entire index arrives' }], originals:[], consumed:1 };
    }
    if (url.pathname.endsWith('/tree')) {
      const cursor = url.searchParams.get('cursor'), snapshot = url.searchParams.get('snapshot');
      if (cursor && !snapshot) throw new ApiError(409, 'stale_revision', '');
      if (cursor) {
        await capture.promise;
        return { ...state, revision:8, nodes:[node('tail')], nextCursor:null };
      }
      return { ...state, revision:snapshot ? 8 : 7, nodes:[node(snapshot ? 'new' : 'old')], nextCursor:'page2' };
    }
    throw Error('Unexpected archive read: ' + path);
  }, 'multi', {
    selected:() => selected, seed(view) { seeds.push(view); }, status() {}, error(error) { complete.reject(error); },
    view(tree, seed, done) { frames.push({ tree, seed }); if (done) complete.resolve(); },
  });
  try {
    for (let attempt=0; calls.length < 5 && attempt<100; attempt++) await new Promise(resolve => setTimeout(resolve,5));
    expect(frames.length === 1 && frames[0].seed.messages[0].content.includes('Readable'),
      'Conflicting pages lost the first viewport: ' + JSON.stringify({ frames:frames.length, paths:calls.map(url => url.href) }));
    capture.resolve();
    await complete.promise;
    expect(frames.length === 2 && frames[1].tree.nodes.map(n => n.id).join() === 'new,tail' && frames[1].seed === null,
      'Fixed snapshot fallback mixed revisions or left the active conversation unreadable');
    selected = 'new';
    await archive.recover();
    expect(frames.length === 2 && seeds.at(-1).revision === 9 && seeds.at(-1).messages[0].id === 'new',
      'A selected historical reply could not recover independently of the published tree revision');
  } finally { capture.resolve(); archive.stop(); }
}

export async function checkLiveSubscriptions(expect) {
  const requests = [];
  let renders = new Map();
  let graph = [], gap = false, removedIds;
  const client = watchLiveDetail((path, _method, _body, signal) => {
    const deferred = Promise.withResolvers();
    requests.push({ ...deferred, url: new URL(path, location.origin), signal });
    return deferred.promise;
  }, 'live-qa', {
    structure(nodes, _current, removed) { graph = nodes; removedIds = removed; }, bodies(records) { renders = records; },
    connection(value) { gap = value; }, error() { gap = true; }, committed() {},
  });
  const node = (id, parent) => ({ id, parent, generation:1, status:'streaming', role:'assistant',
    type:'text', preview:id, labelTruncated:false });
  const nodes = [node('one', null), node('two', 'one')];
  const piece = (id, content, offset, status = 'streaming') => ({ id, content, contentOffset:offset,
    reasoningContent:'', reasoningOffset:0, generation:1, status });
  const reply = (reset, cursor, body, more = false) =>
    ({ nodes:reset ? nodes : [], reset, cursor, currNode:'two', body, more });
  async function next(id, cursor) {
    for (let attempt = 0; !requests.length && attempt < 100; attempt++)
      await new Promise(resolve => setTimeout(resolve, 5));
    const request = requests.shift();
    expect(request && request.url.searchParams.get('message') === id &&
      request.url.searchParams.get('cursor') === cursor, 'Expected ' + id + '/' + cursor + ' but received ' + request?.url);
    return request;
  }
  try {
    (await next(null,null)).resolve(reply(true,'x',null));
    const old = await next(null,'x');
    const topologyRemoved = removedIds;
    expect(graph.map(n => n.id).join() === 'one,two', 'A live shell could not show incoming nodes');
    client.select('one');
    const start = await next('one',null);
    expect(old.signal.aborted, 'Changing the selection kept the old wait alive');
    old.resolve(reply(false,'ignored',null));
    start.resolve(reply(true,'a',piece('one','before',0),true));
    const secondPage = await next('one','a');
    expect(!renders.has('one'), 'A half-read snapshot became visible');
    secondPage.resolve(reply(false,'b',piece('one','🌱',6)));
    const timeout = await next('one','b');
    expect(renders.get('one')?.content === 'before🌱', 'Late subscriber did not obtain the entire prior reply');
    const lastRender = renders;
    timeout.resolve({ ...reply(false,'idle',piece('one','',8)), nodes:[{ ...nodes[0], preview:'new prefix' }] });
    const wait = await next('one','idle');
    expect(renders === lastRender && removedIds === topologyRemoved,
      'An idle body or preview-only update rebuilt the reader or invalidated the graph topology');
    wait.resolve(reply(false,'c',piece('one','\ud83d',8)));
    const emoji = await next('one','c');
    expect(renders.get('one')?.content === 'before🌱', 'Painted a dangling high surrogate');
    emoji.resolve(reply(false,'d',piece('one','\udcaf',9)));
    const late = await next('one','d');
    expect(renders.get('one')?.content === 'before🌱💯', 'Split UTF-16 surrogate was not reconstructed');
    client.select('two');
    const newWait = await next('two',null);
    late.resolve(reply(false,'late',piece('one','old',10)));
    newWait.resolve(reply(true,'z',piece('two','branch two',0)));
    const dropped = await next('two','z');
    expect(renders.get('two')?.content === 'branch two' && renders.get('one')?.content === 'before🌱💯',
      'A discarded response replaced the new selection');
    dropped.resolve({ ...reply(true,'gap',null), nodes:[] });
    const resume = await next('two','gap');
    expect(gap && renders.get('two')?.content === 'branch two', 'Lost gateway cache erased a trusted preview');
    resume.resolve(reply(true,'restart',piece('two','',0)));
    const prefix = await next('two','restart');
    expect(gap && renders.get('two')?.content === 'branch two', 'Empty restarted stream replaced trusted text');
    prefix.resolve(reply(false,'short',piece('two','branch',0)));
    const catchup = await next('two','short');
    expect(gap && renders.get('two')?.content === 'branch two', 'Replay behind the last frame showed a shorter answer');
    catchup.resolve(reply(false,'same',piece('two',' two',6)));
    const more = await next('two','same');
    expect(!gap && renders.get('two')?.content === 'branch two', 'Matching replay was still marked as missing');
    more.resolve(reply(false,'caught',piece('two',' complete',10)));
    const finished = await next('two','caught');
    expect(renders.get('two')?.content === 'branch two complete', 'New suffix did not appear when replay caught up');
    const finalNode = { ...nodes[1], status:'archived', sha256:'accepted-final' };
    finished.resolve({ ...reply(false,'finished',{ ...piece('two','',19,'archived'), sha256:'accepted-final' }), nodes:[finalNode] });
    const idle = await next('two','finished');
    client.archived({ id:'two', _archiveSHA256:'accepted-final' });
    expect(!renders.has('two'), 'Confirmed archive did not take over the synthetic live record');
    idle.resolve(reply(false,'expired',{ ...piece('two','',19,'archived'), sha256:'accepted-final' }));
    const eviction = await next('two','expired');
    eviction.resolve({ ...reply(true,'after-expiry',null), nodes:[] });
    const remove = await next('two','after-expiry');
    expect(!gap && !renders.has('two'), 'An idle frame or cache expiry revived an already confirmed record');
    remove.resolve({ ...reply(true,'deleted',null), nodes:[nodes[0]], removed:['two'] });
    const replaced = await next('two','deleted');
    expect(!renders.has('two') && !graph.some(item => item.id === 'two'), 'Authoritative deletion retained the live message');
    const previousNode = { ...nodes[1], generation:2, status:'finishing', sha256:'old-answer' };
    replaced.resolve({ ...reply(true,'prior', { ...piece('two','answer A',0,'finishing'), generation:2, sha256:'old-answer' }),
      nodes:[previousNode] });
    const newGeneration = await next('two','prior');
    expect(renders.get('two')?.content === 'answer A', 'Newly reopened message did not show its current text');
    const newNode = { ...nodes[1], generation:3 };
    newGeneration.resolve({ ...reply(true,'newgen',{ ...piece('two','',0), generation:3 }), nodes:[newNode] });
    const newContent = await next('two','newgen');
    client.archived({ id:'two', _archiveSHA256:'old-answer' });
    newContent.resolve(reply(false,'answerB',{ ...piece('two','answer B',0), generation:3 }));
    const stageOne = await next('two','answerB');
    expect(renders.get('two')?.content === 'answer B', 'An older final archive suppressed the next generation');
    const ancestor = { ...nodes[0], generation:4, role:'user', preview:'' };
    const oldGraph = graph;
    stageOne.resolve({ ...reply(true,'part1',null,true), nodes:[ancestor], structureMore:true });
    const stageTwo = await next('two','part1');
    expect(graph === oldGraph && graph.some(node => node.id === 'two'), 'A partially delivered index replaced the graph');
    stageTwo.resolve({ ...reply(false,'part2',null), nodes:[newNode], structureMore:false });
    const changePreview = await next('two','part2');
    client.visible(['one','two']);
    const emptyParent = await next('one',null);
    emptyParent.resolve({ ...reply(true,'empty-parent', { ...piece('one','',0), generation:4 }), nodes:[ancestor] });
    await new Promise(resolve => setTimeout(resolve,15));
    expect(!requests.length, 'An empty in-progress ancestor spun a snapshot-read loop');
    changePreview.resolve({ ...reply(false,'has-parent',null), nodes:[{ ...ancestor, preview:'first question' }] });
    const parentText = await next('one',null);
    parentText.resolve({ ...reply(true,'parent',{ ...piece('one','first question',0), generation:4 }), nodes:[ancestor] });
    const oldGeneration = await next('two','has-parent');
    expect(renders.get('one')?.content === 'first question' && renders.get('two')?.content === 'answer B',
      'First user text was missed after its empty start snapshot');
    oldGeneration.resolve({ ...reply(true,'stale-writer',piece('two','stale generation one',0)), nodes:[nodes[1]] });
    await next('two','stale-writer');
    expect(renders.get('two')?.content === 'answer B', 'A restarted gateway replayed an obsolete writer into the current message');
  } finally {
    client.stop();
  }
}
