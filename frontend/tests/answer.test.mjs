import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import ts from 'typescript';
const source = fs.readFileSync(new URL('../src/lib/api.ts', import.meta.url), 'utf8')
  .replace('import { getAuthToken } from "@/lib/authToken";', 'const getAuthToken = async () => null;')
  .replace('import { layoutGraph } from "@/lib/layout";', 'const layoutGraph = (nodes, edges) => ({nodes, edges});')
  .replaceAll('import.meta.env', '({})');
const js = ts.transpileModule(source, {compilerOptions: {module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022}}).outputText;
const api = await import('data:text/javascript;base64,' + Buffer.from(js).toString('base64'));
const response = (events) => new Response(events.map(e => JSON.stringify(e) + '\n').join(''));
test('every stream reaches the server and incomplete streams are rejected', async () => {
  let calls = 0;
  globalThis.fetch = async () => { calls++; return response([{type:'token',text:'saved'}, {type:'done'}]); };
  assert.deepEqual(await api.streamAnswer('q', 'abc', () => {}), { text: 'saved', saved: false });
  assert.deepEqual(await api.streamAnswer('q', 'abc', () => {}), { text: 'saved', saved: false });
  assert.equal(calls, 2);
  await api.streamAnswer('q', 'xyz', () => {});
  assert.equal(calls, 3);
  globalThis.fetch = async () => { calls++; return response([{type:'token',text:'partial'}]); };
  await assert.rejects(api.streamAnswer('broken', 'ctx', () => {}), /before completion/);
  await assert.rejects(api.streamAnswer('broken', 'ctx', () => {}), /before completion/);
  assert.equal(calls, 5);
  globalThis.fetch = async () => response([{type:'token',text:'partial'}, {type:'error',text:'failed'}]);
  await assert.rejects(api.streamAnswer('error', 'ctx', () => {}), /failed/);
});
test('answer save targets the existing trace and surfaces storage failure', async () => {
  globalThis.fetch = async (url, init) => {
    assert.ok(url.endsWith('/api/traces/id%2Fone/answer'));
    assert.equal(init.method, 'PUT');
    assert.deepEqual(JSON.parse(init.body), {answer:'final'});
    return new Response('{}', {status:500});
  };
  await assert.rejects(api.saveTraceAnswer('id/one','final'));
});
test('a streamed answer can report that its trace is already saved', async () => {
  globalThis.fetch = async (url, init) => {
    assert.ok(url.endsWith('/api/answer/stream'));
    assert.equal(JSON.parse(init.body).trace_id, 'existing-trace');
    return response([{type:'token',text:'final'}, {type:'done',saved:true}]);
  };
  assert.deepEqual(await api.streamAnswer('q', 'ctx', () => {}, 'existing-trace'), { text: 'final', saved: true });
});

test('saved evidence is visible before a subgraph failure', async () => {
  const run = {
    query: 'What changed?',
    answer: 'A saved answer.',
    response: {
      results: [{id: 'issue:12', label: 'Saved issue', type: 'ISSUE', documents: [], page_content: 'Evidence'}],
      trace_log: { execution_path: { linked_seeds: [], vector_seeds: [], graph_hops: [] } },
      context: '',
    },
  };
  let preview;
  globalThis.fetch = async () => {
    assert.equal(preview.graph.nodes[0].label, 'Saved issue');
    return new Response('{}', {status: 503});
  };
  await assert.rejects(api.traceFromDemoRun(run, trace => { preview = trace; }), /503/);
  assert.equal(preview?.query, run.query);
  assert.equal(preview.graph.nodes[0].label, 'Saved issue');
});

test('abort signals reach graph retrieval and the answer stream', async () => {
  const controller = new AbortController();
  const paths = [];
  globalThis.fetch = async (url, { signal }) => {
    paths.push(url);
    assert.equal(signal, controller.signal);
    signal.throwIfAborted();
    throw new DOMException('Stopped', 'AbortError');
  };
  await assert.rejects(api.runTraceQuery('q', undefined, undefined, controller.signal), {name: 'AbortError'});
  await assert.rejects(api.streamAnswer('q', 'context', () => {}, undefined, controller.signal), {name: 'AbortError'});
  assert.equal(paths.length, 2);
});

test('saved history can render without fetching its unavailable graph', async () => {
  globalThis.fetch = async () => { assert.fail('unexpected graph request'); };
  const record = {
    id: 'saved', query: 'What changed?',
    graph_payload: { results: [{ id: 'issue:12', label: 'Saved issue', type: 'ISSUE', documents: [], page_content: 'Evidence' }] },
    execution_plan: { execution_path: { linked_seeds: [], vector_seeds: [], graph_hops: [] } },
  };
  let preview;
  await api.hydrateTraceFromLog(record, trace => { preview = trace; }, false);
  assert.equal(preview.traceId, 'saved');
  assert.equal(preview.graph.nodes[0].label, 'Saved issue');
});
