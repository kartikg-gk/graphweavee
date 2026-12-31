import {
  createContext, useCallback, useContext, useEffect, useMemo, useRef, useState,
  type ReactNode,
} from "react";
import { useNavigate } from "react-router-dom";
import { toast } from "sonner";

import {
  API_BASE, ApiError, createSession, loadDemoRuns, traceFromDemoRun, type DemoRun, fetchGraphs, fetchTrace, fetchSessionTraces, fetchSuggestions,
  hydrateTraceFromLog, listSessions, runTraceQuery, saveTraceAnswer, streamAnswer, switchGraph as switchGraphApi,
  type ApiGraph, type SessionSummary, type Suggestion, type TraceRecord,
} from "@/lib/api";
import type { CitationFocusRequest } from "@/components/graph/GraphWorkspace";
import type { TraceState } from "@/types/trace";

export interface HostIdentity { userId: string | null; email: string | null; ready: boolean }

// Shown before any question is asked: nothing drawn, nothing timed, an even split.
export const EMPTY_TRACE: TraceState = {
  id: "idle-trace",
  query: "",
  graph: { nodes: [], edges: [] },
};

export const LOCAL_PRESETS = [
  "Who corrected the authentication regression?",
  "Which files did PR #142 touch?",
  "What does the authentication runbook mention?",
] as const;

const RECENTS_KEY = "graphrag.recent.queries";
const ACTIVE_GRAPH_KEY = "graphrag.activeGraph";

function safeRead(key: string): string | null {
  try { return localStorage.getItem(key); } catch { return null; }
}

function safeWrite(key: string, value: string) {
  try { localStorage.setItem(key, value); } catch { /* storage is optional */ }
}

function safeRemove(key: string) {
  try { localStorage.removeItem(key); } catch { /* storage is optional */ }
}

function initialRecents(): string[] {
  try {
    const parsed: unknown = JSON.parse(safeRead(RECENTS_KEY) ?? "[]");
    return Array.isArray(parsed) && parsed.every((item) => typeof item === "string")
      ? [...new Set(parsed)].slice(0, 6)
      : [];
  } catch { return []; }
}

function initialTheme(): "dark" | "light" {
  return safeRead("graphrag.theme") === "light" ? "light" : "dark";
}

interface StudioContextValue {
  trace: TraceState;
  retrieving: boolean;
  answer: string | null;
  answerStreaming: boolean;
  suggestions: Suggestion[];
  suggestionQueries: string[];
  /** Signed out while asking needs an account: only recorded runs open. */
  demoMode: boolean;
  queryFailure: { query: string; message: string } | null;
  evidenceNotice: string | null;
  recents: string[];
  graphs: ApiGraph[];
  activeGraphId: string | null;
  graphsLoading: boolean;
  graphError: string | null;
  graphSwitching: boolean;
  identity: HostIdentity;
  historyEnabled: boolean;
  sessions: SessionSummary[];
  sessionsLoading: boolean;
  sessionsError: string | null;
  activeSessionId: string | null;
  activeTraces: TraceRecord[];
  tracesLoading: boolean;
  tracesError: string | null;
  citationFocus: CitationFocusRequest | null;
  theme: "dark" | "light";
  runQuery: (query: string) => Promise<void>;
  queryRunning: boolean;
  historyNotice: string | null;
  retrySave: (() => Promise<void>) | null;
  savingHistory: boolean;
  hasOlderTraces: boolean;
  loadOlderTraces: () => Promise<void>;
  stopQuery: () => void;
  openDemo: (run: DemoRun) => Promise<void>;
  focusCitation: (nodeId: string) => void;
  changeGraph: (id: string) => Promise<void>;
  newChat: () => void;
  loadSessionsNow: () => Promise<void>;
  selectSession: (id: string) => Promise<void>;
  selectTrace: (record: TraceRecord) => Promise<void>;
  refreshActiveTraces: () => Promise<void>;
  toggleTheme: () => void;
  apiBase: string;
}

const StudioContext = createContext<StudioContextValue | null>(null);

interface StudioProviderProps {
  children: ReactNode;
  identity?: HostIdentity;
  /** Asking needs an account; signed-out visitors get the recorded demo runs. */
  signInRequired?: boolean;
}

export function StudioProvider({ children, identity = { userId: null, email: null, ready: true }, signInRequired = false }: StudioProviderProps) {
  const navigate = useNavigate();
  const [trace, setTrace] = useState<TraceState>(EMPTY_TRACE);
  const [retrieving, setRetrieving] = useState(false);
  const retrievingRef = useRef(false);
  const [answer, setAnswer] = useState<string | null>(null);
  const [queryFailure, setQueryFailure] = useState<StudioContextValue["queryFailure"]>(null);
  const [evidenceNotice, setEvidenceNotice] = useState<string | null>(null);
  const [answerStreaming, setAnswerStreaming] = useState(false);
  const [suggestions, setSuggestions] = useState<Suggestion[]>([]);
  const [recents, setRecents] = useState<string[]>(initialRecents);
  const [graphs, setGraphs] = useState<ApiGraph[]>([]);
  const [activeGraphId, setActiveGraphId] = useState<string | null>(null);
  const [graphsLoading, setGraphsLoading] = useState(true);
  const [graphError, setGraphError] = useState<string | null>(null);
  const [graphSwitching, setGraphSwitching] = useState(false);
  const graphSwitchingRef = useRef(false);
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [sessionsLoading, setSessionsLoading] = useState(false);
  const [sessionsError, setSessionsError] = useState<string | null>(null);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const activeSessionRef = useRef<string | null>(null);
  const [olderCursor, setOlderCursor] = useState<string | null>(null);
  const [historyNotice, setHistoryNotice] = useState<string | null>(null);
  const [pendingSave, setPendingSave] = useState<{
    query: string; text: string; sessionId?: string; traceId?: string | null; graphId: string | null;
  } | null>(null);
  const [savingHistory, setSavingHistory] = useState(false);
  const saveInProgress = useRef(false);
  const [activeTraces, setActiveTraces] = useState<TraceRecord[]>([]);
  const [tracesLoading, setTracesLoading] = useState(false);
  const [tracesError, setTracesError] = useState<string | null>(null);
  const [citationFocus, setCitationFocus] = useState<CitationFocusRequest | null>(null);
  const [theme, setTheme] = useState<"dark" | "light">(initialTheme);
  const queryEpoch = useRef(0);
  const graphGeneration = useRef(0);
  const suggestionGeneration = useRef(0);
  const sessionGeneration = useRef(0);
  const traceGeneration = useRef(0);
  const historyEnabled = identity.ready && Boolean(identity.userId);
  const demoMode = signInRequired && identity.ready && !identity.userId;
  const [demoRuns, setDemoRuns] = useState<DemoRun[]>([]);
  useEffect(() => {
    if (!demoMode || demoRuns.length > 0) return;
    let cancelled = false;
    void loadDemoRuns().then((runs) => { if (!cancelled) setDemoRuns(runs); }).catch(() => undefined);
    return () => { cancelled = true; };
  }, [demoMode, demoRuns.length]);

  const queryController = useRef<AbortController | null>(null);
  const [queryRunning, setQueryRunning] = useState(false);
  const bumpEpoch = useCallback(() => {
    queryController.current?.abort();
    queryController.current = null;
    setQueryRunning(false);
    return ++queryEpoch.current;
  }, []);

  const stopQuery = useCallback(() => {
    if (!queryController.current) return;
    bumpEpoch();
    retrievingRef.current = false;
    setRetrieving(false);
    setAnswer(null);
    setAnswerStreaming(false);
    setEvidenceNotice("Request stopped.");
  }, [bumpEpoch]);

  useEffect(() => () => queryController.current?.abort(), []);

  useEffect(() => {
    activeSessionRef.current = activeSessionId;
  }, [activeSessionId]);

  useEffect(() => {
    bumpEpoch();
    ++sessionGeneration.current;
    ++traceGeneration.current;
    retrievingRef.current = false;
    activeSessionRef.current = null;
    setHistoryNotice(null);
    setPendingSave(null);
    setSessions([]);
    setActiveSessionId(null);
    setActiveTraces([]);
    setOlderCursor(null);
    setSessionsError(null);
    setTracesError(null);
    setSessionsLoading(false);
    setTracesLoading(false);
    setRetrieving(false);
    setAnswerStreaming(false);
    setAnswer(null);
    setCitationFocus(null);
  }, [bumpEpoch, identity.ready, identity.userId]);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    safeWrite("graphrag.theme", theme);
  }, [theme]);

  const loadSuggestionsNow = useCallback(async () => {
    const generation = ++suggestionGeneration.current;
    const next = await fetchSuggestions(6);
    if (generation === suggestionGeneration.current) setSuggestions(next);
  }, []);

  const refreshGraphs = useCallback(async (confirmedId?: string) => {
    const generation = ++graphGeneration.current;
    try {
      const response = await fetchGraphs();
      if (generation !== graphGeneration.current) return;
      const active = confirmedId && response.graphs.some((graph) => graph.id === confirmedId)
        ? confirmedId : response.active;
      setGraphs(response.graphs.map((graph) => ({ ...graph, active: graph.id === active })));
      setActiveGraphId(active);
      setGraphError(null);
    } catch (error) {
      if (generation !== graphGeneration.current) return;
      if (!confirmedId) setGraphError(error instanceof Error ? error.message : "Unable to load graphs");
    }
  }, []);

  useEffect(() => {
    const generation = ++graphGeneration.current;
    setGraphsLoading(true);
    void (async () => {
      try {
        const response = await fetchGraphs();
        if (generation !== graphGeneration.current) return;
        const ids = new Set(response.graphs.map((graph) => graph.id));
        const saved = safeRead(ACTIVE_GRAPH_KEY);
        let active = response.active;
        if (saved && !ids.has(saved)) safeRemove(ACTIVE_GRAPH_KEY);
        if (saved && ids.has(saved) && saved !== response.active) {
          try {
            const confirmed = await switchGraphApi(saved);
            if (generation !== graphGeneration.current) return;
            active = confirmed.active;
          } catch (error) {
            if (generation !== graphGeneration.current) return;
            console.error("[graphweave] Saved graph restore failed", error);
            setGraphError(error instanceof Error ? error.message : "Unable to restore saved graph");
            setGraphs(response.graphs.map((graph) => ({ ...graph, active: graph.id === response.active })));
            setActiveGraphId(response.active);
            return;
          }
        }
        setGraphs(response.graphs.map((graph) => ({ ...graph, active: graph.id === active })));
        setActiveGraphId(active);
        setGraphError(null);
      } catch (error) {
        if (generation === graphGeneration.current) {
          setGraphError(error instanceof Error ? error.message : "Unable to load graphs");
        }
      } finally {
        if (generation === graphGeneration.current) setGraphsLoading(false);
        void loadSuggestionsNow();
      }
    })();
  }, [loadSuggestionsNow]);

  const rememberRecent = useCallback((query: string) => {
    setRecents((current) => {
      const next = [query, ...current.filter((item) => item !== query)].slice(0, 6);
      safeWrite(RECENTS_KEY, JSON.stringify(next));
      return next;
    });
  }, []);

  const retrySave = useCallback(async () => {
    if (!pendingSave || saveInProgress.current) return;
    if (!pendingSave.traceId && pendingSave.graphId !== activeGraphId) {
      setHistoryNotice("Select the original graph to save this answer.");
      return;
    }
    const epoch = queryEpoch.current;
    saveInProgress.current = true;
    setSavingHistory(true);
    try {
      let sessionId = pendingSave.sessionId;
      let traceId = pendingSave.traceId;
      if (!traceId) {
        if (!sessionId) {
          const session = await createSession(pendingSave.query.slice(0, 30), identity.email ?? undefined);
          if (epoch !== queryEpoch.current) return;
          sessionId = session.id;
          setSessions((rows) => [session, ...rows]);
          setPendingSave({ ...pendingSave, sessionId });
        }
        const result = await fetchTrace(pendingSave.query, sessionId);
        if (epoch !== queryEpoch.current) return;
        traceId = result.trace_id;
        if (!traceId) throw new Error("History storage is still unavailable.");
        setPendingSave({ ...pendingSave, sessionId, traceId });
      }
      const record = await saveTraceAnswer(traceId, pendingSave.text);
      if (epoch !== queryEpoch.current) return;
      if (activeSessionRef.current === record.session_id) {
        setActiveTraces((rows) => [record, ...rows.filter((row) => row.id !== record.id)]);
      }
      setPendingSave(null);
      setHistoryNotice("Answer saved.");
    } catch {
      if (epoch === queryEpoch.current) setHistoryNotice("The answer is still unsaved. You can copy it or retry.");
    } finally {
      saveInProgress.current = false;
      setSavingHistory(false);
    }
  }, [activeGraphId, identity.email, pendingSave]);

  const runQuery = useCallback(async (rawQuery: string, recordedRun?: DemoRun) => {
    const query = rawQuery.trim();
    if (!query || retrievingRef.current || graphSwitchingRef.current) return;
    const epoch = bumpEpoch();
    const controller = new AbortController();
    queryController.current = controller;
    setQueryRunning(true);
    const finishQuery = () => {
      if (queryController.current !== controller) return;
      queryController.current = null;
      setQueryRunning(false);
    };
    retrievingRef.current = true;
    setRetrieving(true);
    setAnswer(null);
    setAnswerStreaming(false);
    setGraphSwitching(false);
    setCitationFocus(null);
    setQueryFailure(null);
    setEvidenceNotice(null);
    setHistoryNotice(null);
    setPendingSave(null);
    rememberRecent(query);

    if (demoMode || recordedRun) {
      // Signed out: a recorded run opens; anything else asks for an account.
      const demo = recordedRun ?? demoRuns.find((run) => run.query === query);
      try {
        if (!demo) {
          const message = "Sign in to ask your own questions. Until then, try one of the demo runs.";
          setQueryFailure({ query, message });
          toast("Sign in to ask your own questions", { action: { label: "Sign in", onClick: () => navigate("/sign-in") } });
          return;
        }
        const demoTrace = await traceFromDemoRun(demo, (preview) => {
          if (epoch !== queryEpoch.current) return;
          setTrace(preview);
          setAnswer(demo.answer);
        }, controller.signal);
        if (epoch !== queryEpoch.current) return;
        setTrace(demoTrace);
        setAnswer(demo.answer);
      } catch (error) {
        if (epoch !== queryEpoch.current) return;
        console.error("[graphweave] Demo run failed", error);
        setAnswer("Backend unreachable — the demo run could not load its graph.");
      } finally {
        finishQuery();
        if (epoch === queryEpoch.current) {
          retrievingRef.current = false;
          setRetrieving(false);
        }
      }
      return;
    }

    let sessionId = activeSessionRef.current ?? undefined;
    if (historyEnabled && !sessionId) {
      try {
        const created = await createSession(query.slice(0, 30) || "New chat", identity.email ?? undefined);
        if (epoch !== queryEpoch.current) return;
        sessionId = created.id;
        activeSessionRef.current = created.id;
        setActiveSessionId(created.id);
        setSessions((current) => [created, ...current.filter((item) => item.id !== created.id)]);
      } catch (error) {
        if (epoch === queryEpoch.current) {
          console.error("[graphweave] Session creation failed", error);
          setHistoryNotice("History unavailable. You can still copy your answer.");
        }
      }
      if (epoch !== queryEpoch.current) return;
    }

    // Stop updates from an answer stream when its trace fails.
    let abandoned = false;
    try {
      // The answer needs only the trace's context, not the subgraph, so it
      // starts streaming as soon as the trace returns.
      let answering: Promise<string> | null = null;
      const current = () => epoch === queryEpoch.current && !abandoned;
      const startAnswer = (context: string, traceId?: string | null) => {
        if (epoch !== queryEpoch.current || !context?.trim()) return;
        if (historyEnabled && !traceId) setHistoryNotice("History unavailable. You can still copy your answer.");
        setAnswer("");
        setAnswerStreaming(true);
        answering = streamAnswer(query, context, (text) => {
          if (current()) setAnswer(text);
        }, traceId, controller.signal)
          .then(async ({ text: completedAnswer, saved, record }) => {
            if (!current() || !historyEnabled) return completedAnswer;
            try {
              const stored = record ?? (traceId && !saved ? await saveTraceAnswer(traceId, completedAnswer) : undefined);
              if (!current()) return completedAnswer;
              if (stored && activeSessionRef.current === stored.session_id) {
                setActiveTraces((rows) => [stored, ...rows.filter((row) => row.id !== stored.id)]);
              }
              if (!saved && !stored) throw new Error("History unavailable");
            } catch {
              if (current()) {
                setPendingSave({ query, text: completedAnswer, sessionId, traceId, graphId: activeGraphId });
                setHistoryNotice("Answer could not be saved. Copy it or retry saving.");
              }
            }
            return completedAnswer;
          })
          .catch((error) => {
            if (current()) {
              console.error("[graphweave] Answer stream failed", error);
              setAnswer(null);
              const message = error instanceof Error ? error.message : "Answer generation stopped before completion.";
              setQueryFailure({ query, message });
              if (error instanceof ApiError && error.status === 428) {
                toast.error(message, { action: { label: "Settings", onClick: () => navigate("/settings") } });
              } else {
                toast.error(message);
              }
            }
            return "";
          })
          .finally(() => {
            if (current()) setAnswerStreaming(false);
          });
      };
      const nextTrace = await runTraceQuery(query, sessionId, startAnswer, controller.signal);
      if (epoch !== queryEpoch.current) return;
      setTrace(nextTrace);
      setRetrieving(false);
      retrievingRef.current = false;
      if (answering) await answering;
    } catch (error) {
      if (epoch !== queryEpoch.current) return;
      abandoned = true;
      controller.abort();
      setAnswerStreaming(false);
      if (error instanceof ApiError && error.status === 401) {
        // Not an outage: questions need an account when sign-in is on.
        const message = "Sign in to ask questions.";
        setQueryFailure({ query, message });
        setAnswer(null);
        setTrace(EMPTY_TRACE);
        toast(message, { action: { label: "Sign in", onClick: () => navigate("/sign-in") } });
        return;
      }
      console.error("[graphweave] Trace retrieval failed", error);
      setAnswer(null);
      setTrace(EMPTY_TRACE);
      const message = error instanceof Error ? error.message : "The query could not run.";
      setQueryFailure({ query, message });
    } finally {
      finishQuery();
      if (epoch === queryEpoch.current) {
        retrievingRef.current = false;
        setRetrieving(false);
      }
    }
  }, [activeGraphId, bumpEpoch, demoMode, demoRuns, historyEnabled, identity.email, navigate, rememberRecent]);

  const focusCitation = useCallback((nodeId: string) => {
    if (graphSwitchingRef.current) return;
    setCitationFocus((current) => ({ nodeId, nonce: (current?.nonce ?? 0) + 1 }));
    navigate("/");
  }, [navigate]);

  const changeGraph = useCallback(async (id: string) => {
    if (graphSwitchingRef.current || id === activeGraphId) return;
    if (!graphs.some((graph) => graph.id === id)) {
      setGraphError("Unknown graph selection.");
      return;
    }
    bumpEpoch();
    ++traceGeneration.current;
    retrievingRef.current = false;
    setRetrieving(false);
    setAnswerStreaming(false);
    setTracesLoading(false);
    setTracesError(null);
    graphSwitchingRef.current = true;
    setGraphSwitching(true);
    try {
      const confirmed = await switchGraphApi(id);
      setActiveGraphId(confirmed.active);
      setGraphs((current) => current.map((graph) => ({ ...graph, active: graph.id === confirmed.active })));
      safeWrite(ACTIVE_GRAPH_KEY, confirmed.active);
      setTrace(EMPTY_TRACE);
      setAnswer(null);
      setActiveTraces([]);
    setOlderCursor(null);
      setCitationFocus(null);
      setGraphError(null);
      toast.success(`Switched to ${confirmed.label}`);
      await Promise.all([refreshGraphs(confirmed.active), loadSuggestionsNow()]);
    } catch (error) {
      const message = error instanceof Error ? error.message : "Unable to switch graph";
      setGraphError(message);
      toast.error(message);
    } finally {
      graphSwitchingRef.current = false;
      setGraphSwitching(false);
    }
  }, [activeGraphId, bumpEpoch, graphs, loadSuggestionsNow, refreshGraphs]);

  const newChat = useCallback(() => {
    if (graphSwitchingRef.current) return;
    bumpEpoch();
    retrievingRef.current = false;
    activeSessionRef.current = null;
    setActiveSessionId(null);
    setActiveTraces([]);
    setOlderCursor(null);
    setQueryFailure(null);
    setEvidenceNotice(null);
    setTrace(EMPTY_TRACE);
    setAnswer(null);
    setRetrieving(false);
    setAnswerStreaming(false);
    setGraphSwitching(false);
    setCitationFocus(null);
    navigate("/");
  }, [bumpEpoch, navigate]);

  const loadSessionsNow = useCallback(async () => {
    if (!historyEnabled) return;
    const generation = ++sessionGeneration.current;
    setSessionsLoading(true);
    setSessionsError(null);
    try {
      const next = await listSessions();
      if (generation !== sessionGeneration.current) return;
      setSessions([...next].sort((a, b) => b.created_at.localeCompare(a.created_at)));
    } catch (error) {
      if (generation === sessionGeneration.current) setSessionsError(error instanceof Error ? error.message : "Unable to load sessions");
    } finally {
      if (generation === sessionGeneration.current) setSessionsLoading(false);
    }
  }, [historyEnabled, identity.ready, identity.userId]);

  useEffect(() => { void loadSessionsNow(); }, [loadSessionsNow]);

  const hydrateRecord = useCallback(async (record: TraceRecord, epoch: number) => {
    setQueryFailure(null);
    setEvidenceNotice(null);
    try {
      // A saved trace can still be read after its original graph is removed.
      const matchingGraph = !record.graph_id || record.graph_id === activeGraphId;
      const hydrated = await hydrateTraceFromLog(record, (preview) => {
        if (epoch !== queryEpoch.current) return;
        setTrace(preview);
        setAnswer(record.answer_status === "complete" ? record.answer : null);
        navigate("/");
      }, matchingGraph);
      if (!matchingGraph && epoch === queryEpoch.current) {
        setEvidenceNotice("Saved evidence is shown. Select the original graph to load any additional details.");
      }
      if (epoch !== queryEpoch.current) return;
      setTrace(hydrated);
      setAnswer(record.answer_status === "complete" ? record.answer : null);
      navigate("/");
    } catch (error) {
      if (epoch !== queryEpoch.current) return;
      console.error("[graphweave] History hydration failed", error);
      setEvidenceNotice("Saved evidence is shown. Extra graph details could not load.");
    } finally {
      if (epoch === queryEpoch.current) {
        retrievingRef.current = false;
        setRetrieving(false);
      }
    }
  }, [activeGraphId, navigate]);

  const selectSession = useCallback(async (id: string) => {
    if (graphSwitchingRef.current || !historyEnabled || !sessions.some((session) => session.id === id)) return;
    const epoch = bumpEpoch();
    ++traceGeneration.current;
    activeSessionRef.current = id;
    setActiveSessionId(id);
    setActiveTraces([]);
    setOlderCursor(null);
    setAnswer(null);
    setAnswerStreaming(false);
    setGraphSwitching(false);
    setCitationFocus(null);
    setTracesLoading(true);
    setTracesError(null);
    retrievingRef.current = true;
    setRetrieving(true);
    try {
      const { records, next } = await fetchSessionTraces(id);
      if (epoch !== queryEpoch.current) return;
      setOlderCursor(next);
      setActiveTraces(records);
      setTracesLoading(false);
      if (records.length === 0) {
        setTrace(EMPTY_TRACE);
        setRetrieving(false);
        retrievingRef.current = false;
        navigate("/");
        return;
      }
      await hydrateRecord(records[0], epoch);
    } catch (error) {
      if (epoch !== queryEpoch.current) return;
      setTracesError(error instanceof Error ? error.message : "Unable to load traces");
      setRetrieving(false);
      retrievingRef.current = false;
    } finally {
      if (epoch === queryEpoch.current) setTracesLoading(false);
    }
  }, [bumpEpoch, historyEnabled, hydrateRecord, navigate, sessions]);

  const selectTrace = useCallback(async (record: TraceRecord) => {
    if (graphSwitchingRef.current) return;
    const epoch = bumpEpoch();
    setAnswer(null);
    setAnswerStreaming(false);
    setGraphSwitching(false);
    setCitationFocus(null);
    retrievingRef.current = true;
    setRetrieving(true);
    await hydrateRecord(record, epoch);
  }, [bumpEpoch, hydrateRecord]);

  const loadTracePage = useCallback(async (before?: string) => {
    if (graphSwitchingRef.current) return;
    const sessionId = activeSessionRef.current;
    if (!historyEnabled || !sessionId) return;
    const generation = ++traceGeneration.current;
    setTracesLoading(true);
    setTracesError(null);
    try {
      const { records, next } = await fetchSessionTraces(sessionId, before);
      if (generation !== traceGeneration.current || sessionId !== activeSessionRef.current) return;
      setOlderCursor(next);
      setActiveTraces((rows) => before ? [...rows, ...records.filter((record) => !rows.some((row) => row.id === record.id))] : records);
    } catch (error) {
      if (generation === traceGeneration.current) setTracesError(error instanceof Error ? error.message : "Unable to load traces");
    } finally {
      if (generation === traceGeneration.current) setTracesLoading(false);
    }
  }, [historyEnabled]);

  const refreshActiveTraces = useCallback(() => loadTracePage(), [loadTracePage]);
  const loadOlderTraces = useCallback(async () => {
    if (olderCursor && !tracesLoading) await loadTracePage(olderCursor);
  }, [loadTracePage, olderCursor, tracesLoading]);

  const suggestionQueries = demoMode
    ? demoRuns.map((run) => run.query)
    : suggestions.length > 0
    ? suggestions.slice(0, 3).map((item) => item.query)
    : [...LOCAL_PRESETS];

  const value = useMemo<StudioContextValue>(() => ({
    trace, retrieving, answer, answerStreaming, suggestions, suggestionQueries, recents,
    graphs, activeGraphId, graphsLoading, graphError, graphSwitching,
    identity, historyEnabled, demoMode, queryFailure, evidenceNotice, sessions, sessionsLoading, sessionsError,
    activeSessionId, activeTraces, tracesLoading, tracesError, citationFocus, theme,
    historyNotice, retrySave: pendingSave ? retrySave : null, savingHistory,
    hasOlderTraces: Boolean(olderCursor), loadOlderTraces,
    runQuery, queryRunning, stopQuery, openDemo: (run) => runQuery(run.query, run),
    focusCitation, changeGraph, newChat, loadSessionsNow, selectSession,
    selectTrace, refreshActiveTraces, toggleTheme: () => setTheme((current) => current === "dark" ? "light" : "dark"),
    apiBase: API_BASE,
  }), [
    activeGraphId, activeSessionId, activeTraces, answer, answerStreaming, changeGraph,
    citationFocus, evidenceNotice, focusCitation, graphError, graphSwitching, graphs, graphsLoading,
    historyEnabled, historyNotice, identity, loadOlderTraces, loadSessionsNow, olderCursor, pendingSave, retrySave, savingHistory, newChat, recents, refreshActiveTraces,
    queryFailure, queryRunning, retrieving, runQuery, stopQuery, selectSession, selectTrace, sessions, sessionsError,
    sessionsLoading, suggestionQueries, suggestions, demoMode, theme, trace, tracesError, tracesLoading,
  ]);

  return <StudioContext.Provider value={value}>{children}</StudioContext.Provider>;
}

export function useStudio() {
  const value = useContext(StudioContext);
  if (!value) throw new Error("useStudio must be used inside StudioProvider");
  return value;
}
