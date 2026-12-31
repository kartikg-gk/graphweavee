import { getAuthToken } from "@/lib/authToken";
import { layoutGraph } from "@/lib/layout";
import type {
  EntityType,
  TraceEdge,
  TraceNode,
  TraceState,
} from "@/types/trace";

export const API_BASE: string = import.meta.env.VITE_API_BASE ?? "http://localhost:8000";
const API_KEY: string | undefined = import.meta.env.VITE_API_KEY;

export interface ApiDocument {
  doc_id: string | null;
  content: string | null;
  path: string | null;
}

export interface ApiResult {
  id: string;
  label: string | null;
  type: string | null;
  score_total: number;
  score_vector: number;
  score_graph: number;
  recency: number;
  age_days: number | null;
  documents: ApiDocument[];
  page_content: string;
}

export interface ApiGraphHop {
  from_id: string;
  to_id: string;
  confidence: number;
  relation: string;
}

export interface ApiTraceLog {
  intent: { alpha: number; beta: number; type: string };
  execution_path: {
    linked_seeds: string[];
    vector_seeds: string[];
    graph_hops: ApiGraphHop[];
  };
  recency: {
    enabled: boolean;
    floor: number;
    applied: { id: string; age_days: number; factor: number }[];
  };
  metrics: {
    graph_hits: number;
    vector_k: number;
    total_nodes_evaluated: number;
  };
}

export interface ApiTraceResponse {
  query: string;
  results: ApiResult[];
  trace_log: ApiTraceLog;
  context: string;
  trace_id?: string | null;
}

export interface ApiSubgraphNode {
  id: string;
  label: string | null;
  type: string | null;
  requested: boolean;
}

export interface ApiSubgraphEdge {
  source: string;
  target: string;
  confidence: number;
  relation: string;
}

export interface ApiSubgraph {
  nodes: ApiSubgraphNode[];
  edges: ApiSubgraphEdge[];
}

export interface Suggestion {
  query: string;
  entity: string;
  type: string;
}

export interface ApiGraph {
  id: string;
  label: string;
  active: boolean;
}

export interface ApiGraphsResponse {
  graphs: ApiGraph[];
  active: string | null;
}

export interface ApiGraphSwitchResponse {
  active: string;
  label: string;
  nodes: number;
}

export interface ApiHealthResponse {
  status: string;
  nodes: number;
}

export interface ApiSummaryResponse {
  summary: string;
  cached: boolean;
  error?: string;
}

export interface ApiAnswerResponse {
  answer: string;
  cached: boolean;
  error?: string;
}

export interface SessionSummary {
  id: string;
  user_id: string;
  title: string;
  created_at: string;
}

export interface TraceRecord {
  id: string;
  session_id: string;
  query: string;
  execution_plan: ApiTraceLog;
  graph_payload: ApiResult[] | Record<string, unknown>;
  created_at: string;
  graph_id?: string | null;
  answer: string | null;
  answer_status: "pending" | "complete";
}

async function headersFor(init: RequestInit): Promise<Headers> {
  const headers = new Headers(init.headers);
  if (init.body !== undefined) headers.set("Content-Type", "application/json");
  const token = await getAuthToken();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (API_KEY) headers.set("X-Graphrag-API-Key", API_KEY);
  return headers;
}

/** A failed API call, carrying the status so callers can tell "sign in" from "down". */
export class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
    this.name = "ApiError";
  }
}

function httpError(path: string, response: Response): ApiError {
  return new ApiError(`${path} → HTTP ${response.status} ${response.statusText}`, response.status);
}

async function rawRequest(path: string, init: RequestInit = {}): Promise<Response> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: await headersFor(init),
  });
  if (!response.ok) {
    const body = await response.json().catch(() => null) as { detail?: unknown } | null;
    if (typeof body?.detail === "string") throw new ApiError(body.detail, response.status);
    throw httpError(path, response);
  }
  return response;
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  return (await rawRequest(path, init)).json() as Promise<T>;
}

function post<T>(path: string, body: unknown, signal?: AbortSignal): Promise<T> {
  return request<T>(path, { method: "POST", body: JSON.stringify(body), signal });
}

export function fetchTrace(query: string, sessionId?: string, topK?: number, signal?: AbortSignal): Promise<ApiTraceResponse> {
  return post<ApiTraceResponse>("/api/trace", {
    query,
    ...(topK === undefined ? {} : { top_k: topK }),
    ...(sessionId === undefined ? {} : { session_id: sessionId }),
  }, signal);
}

export function fetchSubgraph(nodeIds: string[], signal?: AbortSignal): Promise<ApiSubgraph> {
  return post<ApiSubgraph>("/api/subgraph", { node_ids: nodeIds }, signal);
}

export async function fetchSuggestions(limit = 5): Promise<Suggestion[]> {
  try {
    const body = await request<{ suggestions: Suggestion[] }>(
      `/api/suggestions?limit=${encodeURIComponent(limit)}`,
    );
    return body.suggestions;
  } catch {
    return [];
  }
}

export function fetchGraphs(): Promise<ApiGraphsResponse> {
  return request<ApiGraphsResponse>("/api/graphs");
}

export function switchGraph(id: string): Promise<ApiGraphSwitchResponse> {
  return post<ApiGraphSwitchResponse>("/api/graphs/switch", { id });
}

export function fetchHealth(): Promise<ApiHealthResponse> {
  return request<ApiHealthResponse>("/api/health");
}

export interface OpenRouterStatus {
  enabled: boolean;
  connected: boolean;
}

export function openRouterStatus(): Promise<OpenRouterStatus> {
  return request("/api/openrouter");
}

export function connectOpenRouter(): Promise<{ authorization_url: string }> {
  return post("/api/openrouter/connect", {});
}

export function completeOpenRouter(code: string, state: string): Promise<{ connected: boolean }> {
  return post("/api/openrouter/complete", { code, state });
}

export async function disconnectOpenRouter(): Promise<void> {
  await rawRequest("/api/openrouter", { method: "DELETE" });
}

export function summarize(key: string, text: string): Promise<ApiSummaryResponse> {
  return post("/api/summarize", { key, text });
}

export function answer(query: string, context: string): Promise<ApiAnswerResponse> {
  return post("/api/answer", { query, context });
}

export async function streamAnswer(
  query: string,
  context: string,
  onToken: (text: string) => void,
  traceId?: string | null,
  signal?: AbortSignal,
): Promise<{ text: string; saved: boolean; record?: TraceRecord }> {
  const response = await rawRequest("/api/answer/stream", {
    method: "POST",
    signal,
    body: JSON.stringify({ query, context, stream_events: true, ...(traceId ? { trace_id: traceId } : {}) }),
  });
  if (!response.body) throw new Error("Answer stream is unavailable.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let cumulative = "";
  let pending = "";
  let completed = false;
  let saved = false;
  let record: TraceRecord | undefined;
  const consume = (line: string) => {
    if (!line) return;
    const event = JSON.parse(line) as { type: string; text?: string; saved?: boolean; record?: TraceRecord };
    if (event.type === "token") {
      cumulative += event.text ?? "";
      onToken(cumulative);
    } else if (event.type === "done") {
      completed = true;
      saved = event.saved === true;
      record = event.record;
    } else if (event.type === "error") throw new Error(event.text || "Answer generation failed.");
  };
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      pending += decoder.decode(value, { stream: true });
      const lines = pending.split("\n");
      pending = lines.pop() ?? "";
      for (const line of lines) consume(line);
    }
    consume(pending + decoder.decode());
  } finally {
    if (!completed) await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
  if (!completed || !cumulative.trim()) throw new Error("Answer stream ended before completion.");
  return { text: cumulative, saved, ...(record ? { record } : {}) };
}

export function saveTraceAnswer(traceId: string, answerText: string): Promise<TraceRecord> {
  return request<TraceRecord>(`/api/traces/${encodeURIComponent(traceId)}/answer`, {
    method: "PUT", body: JSON.stringify({ answer: answerText }),
  });
}

export function createSession(title: string, email?: string, sessionId?: string): Promise<SessionSummary> {
  return post<SessionSummary>("/api/sessions", {
    title,
    ...(sessionId === undefined ? {} : { session_id: sessionId }),
    ...(email === undefined ? {} : { email }),
  });
}

export function listSessions(): Promise<SessionSummary[]> {
  return request<SessionSummary[]>("/api/sessions");
}

export const TRACE_PAGE_SIZE = 20;

export async function fetchSessionTraces(sessionId: string, before?: string) {
  const params = new URLSearchParams({ limit: String(TRACE_PAGE_SIZE + 1) });
  if (before) params.set("before", before);
  const rows = await request<TraceRecord[]>(`/api/sessions/${encodeURIComponent(sessionId)}/traces?${params}`);
  const records = rows.slice(0, TRACE_PAGE_SIZE);
  return { records, next: rows.length > TRACE_PAGE_SIZE ? records[records.length - 1]?.id ?? null : null };
}

const KNOWN_TYPES: EntityType[] = [
  "PR", "Commit", "File", "Person", "Document", "Repo", "Ticket", "Service", "Library", "Team", "Tool",
];

export function normalizeType(type: string | null | undefined): EntityType {
  const wanted = (type ?? "").toLowerCase();
  return KNOWN_TYPES.find((known) => known.toLowerCase() === wanted) ?? "Document";
}

export function extractNodeIds(log: ApiTraceLog | null | undefined): string[] {
  if (!log) return [];
  const { vector_seeds, linked_seeds, graph_hops } = log.execution_path;
  const hops = graph_hops.flatMap(({ from_id, to_id }) => [from_id, to_id]);
  return Array.from(new Set([...vector_seeds, ...linked_seeds, ...hops]));
}

export function allTraceNodeIds(response: ApiTraceResponse): string[] {
  const ids = new Set(extractNodeIds(response.trace_log));
  for (const result of response.results) ids.add(result.id);
  return [...ids];
}

const SNIPPET_LIMIT = 240;

export function resultSnippet(result: ApiResult): string | undefined {
  const document = result.documents.find((item) => (item.content ?? "").trim() !== "");
  const text = (document?.content ?? result.page_content).trim();
  if (!text) return undefined;
  return text.length > SNIPPET_LIMIT ? `${text.slice(0, SNIPPET_LIMIT)}…` : text;
}

export function resultSummaryText(result: ApiResult): string | undefined {
  const document = result.documents.find((item) => (item.content ?? "").trim() !== "");
  return (document?.content ?? result.page_content).trim() || undefined;
}

export function resultSourceUrl(result: ApiResult): string | undefined {
  return result.documents.find((item) => /^https?:\/\//.test(item.path ?? ""))?.path ?? undefined;
}

const pairKey = (left: string, right: string) => `${left}\u0000${right}`;

export function adaptToTraceState(
  query: string,
  response: ApiTraceResponse,
  subgraph: ApiSubgraph,
): TraceState {
  const log = response.trace_log;
  const results = new Map(response.results.map((result) => [result.id, result]));
  const hops = log.execution_path.graph_hops;
  const linkedSeeds = new Set(log.execution_path.linked_seeds);
  const tracedIds = extractNodeIds(log);
  const emptyPath = tracedIds.length === 0;
  const active = new Set(emptyPath ? response.results.map((result) => result.id) : tracedIds);
  const resultData = (id: string) => {
    const result = results.get(id);
    if (!result) return { similarity: undefined, score: undefined, meta: {} };
    return {
      similarity: result.score_vector,
      score: result.score_total,
      meta: {
        snippet: resultSnippet(result), summaryText: resultSummaryText(result), scoreGraph: result.score_graph,
        sourceUrl: resultSourceUrl(result), recency: result.recency, ageDays: result.age_days,
        linkedSeed: linkedSeeds.has(id),
      },
    };
  };
  const nodes: TraceNode[] = subgraph.nodes.map((node) => {
    const result = results.get(node.id);
    const scored = resultData(node.id);
    const rawType = node.type ?? result?.type;
    return {
      id: node.id, label: node.label ?? result?.label ?? node.id, type: normalizeType(rawType),
      active: node.requested || active.has(node.id), position: { x: 0, y: 0 },
      similarity: scored.similarity, score: scored.score,
      meta: { subtitle: rawType ?? undefined, linkedSeed: linkedSeeds.has(node.id), ...scored.meta },
    };
  });
  const present = new Set(nodes.map((node) => node.id));
  for (const id of active) {
    if (present.has(id)) continue;
    const result = results.get(id);
    const scored = resultData(id);
    nodes.push({
      id, label: result?.label ?? id, type: normalizeType(result?.type), active: true,
      position: { x: 0, y: 0 }, similarity: scored.similarity, score: scored.score,
      meta: { subtitle: result?.type ?? "Inferred from trace", linkedSeed: linkedSeeds.has(id), ...scored.meta },
    });
    present.add(id);
  }
  const hopKeys = new Set(hops.map((hop) => pairKey(hop.from_id, hop.to_id)));
  const isTraced = (source: string, target: string) =>
    hopKeys.has(pairKey(source, target)) || hopKeys.has(pairKey(target, source));
  const edges: TraceEdge[] = subgraph.edges.map((edge, index) => ({
    id: `e-${edge.source}-${edge.target}-${index}`, source: edge.source, target: edge.target,
    confidence: edge.confidence, relation: edge.relation,
    active: isTraced(edge.source, edge.target) ||
      (emptyPath && active.has(edge.source) && active.has(edge.target)),
  }));
  const rendered = new Set(edges.map((edge) => pairKey(edge.source, edge.target)));
  hops.forEach((hop, index) => {
    const covered = rendered.has(pairKey(hop.from_id, hop.to_id)) ||
      rendered.has(pairKey(hop.to_id, hop.from_id));
    if (covered || !present.has(hop.from_id) || !present.has(hop.to_id)) return;
    edges.push({
      id: `hop-${hop.from_id}-${hop.to_id}-${index}`, source: hop.from_id, target: hop.to_id,
      confidence: hop.confidence, relation: hop.relation, active: true,
    });
    rendered.add(pairKey(hop.from_id, hop.to_id));
  });
  const connections = new Map<string, number>();
  for (const edge of edges) {
    connections.set(edge.source, (connections.get(edge.source) ?? 0) + 1);
    connections.set(edge.target, (connections.get(edge.target) ?? 0) + 1);
  }
  for (const node of nodes) node.meta = { ...node.meta, connections: connections.get(node.id) ?? 0 };

  return {
    id: response.trace_id ?? `trace_${Date.now().toString(36)}`,
    traceId: response.trace_id,
    query,
    graph: layoutGraph(nodes, edges),
    context: response.context,
  };
}

const EMPTY_SUBGRAPH: ApiSubgraph = { nodes: [], edges: [] };

/** A recorded run shown to visitors who are not signed in. */
export interface DemoRun {
  query: string;
  response: ApiTraceResponse;
  answer: string;
}

/** The recorded runs, loaded on first use so they stay out of the main bundle. */
export async function loadDemoRuns(): Promise<DemoRun[]> {
  const module = await import("./demoRuns.json");
  return (module.default as unknown as DemoRun[]).map((run) => ({
    ...run,
    response: { ...run.response, context: run.response.context ?? "" },
  }));
}

async function enrichRecordedTrace(
  query: string, response: ApiTraceResponse, onPreview: (trace: TraceState) => void, signal?: AbortSignal,
): Promise<TraceState> {
  const preview = adaptToTraceState(query, response, EMPTY_SUBGRAPH);
  onPreview(preview);
  const ids = allTraceNodeIds(response);
  if (ids.length === 0) return preview;
  return adaptToTraceState(query, response, await fetchSubgraph(ids, signal));
}

export function traceFromDemoRun(run: DemoRun, onPreview: (trace: TraceState) => void, signal?: AbortSignal): Promise<TraceState> {
  return enrichRecordedTrace(run.query, run.response, onPreview, signal);
}

// onContext runs as soon as the trace returns, before the subgraph request, so
// the answer can start streaming while the graph is still being fetched.
export async function runTraceQuery(
  query: string,
  sessionId?: string,
  onContext?: (context: string, traceId: string | null | undefined) => void,
  signal?: AbortSignal,
): Promise<TraceState> {
  const response = await fetchTrace(query, sessionId, undefined, signal);
  signal?.throwIfAborted();
  onContext?.(response.context, response.trace_id);
  const ids = allTraceNodeIds(response);
  const subgraph = ids.length === 0 ? EMPTY_SUBGRAPH : await fetchSubgraph(ids, signal);
  return adaptToTraceState(query, response, subgraph);
}

function historyResults(payload: TraceRecord["graph_payload"]): ApiResult[] {
  if (Array.isArray(payload)) return payload;
  const results = payload.results;
  return Array.isArray(results) ? (results as ApiResult[]) : [];
}

export async function hydrateTraceFromLog(record: TraceRecord, onPreview: (trace: TraceState) => void = () => {}, enrich = true): Promise<TraceState> {
  const response: ApiTraceResponse = {
    query: record.query,
    results: historyResults(record.graph_payload),
    trace_log: record.execution_plan,
    context: "",
    trace_id: record.id,
  };
  if (!enrich) {
    const preview = adaptToTraceState(record.query, response, EMPTY_SUBGRAPH);
    onPreview(preview);
    return preview;
  }
  return enrichRecordedTrace(record.query, response, onPreview);
}

