import { useEffect, useRef, useState } from "react";
import { Link, useNavigate } from "react-router-dom";

import { useAuthUi } from "@/contexts/AuthUiContext";
import { useStudio } from "@/contexts/StudioContext";
import {
  completeOpenRouter, connectOpenRouter, disconnectOpenRouter, loadDemoRuns,
  openRouterStatus, type DemoRun, type OpenRouterStatus,
} from "@/lib/api";

const errorText = (error: unknown, fallback: string) =>
  error instanceof Error ? error.message : fallback;

function Connection({ userId }: { userId: string | null }) {
  const authUi = useAuthUi();
  const [status, setStatus] = useState<OpenRouterStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  const handled = useRef(false);

  useEffect(() => {
    if (!userId || handled.current) return;
    handled.current = true;
    const url = new URL(window.location.href);
    const code = url.searchParams.get("code");
    const state = url.searchParams.get("state");
    const cancelled = url.searchParams.has("error");
    if (code || state || cancelled) {
      for (const name of ["code", "state", "error", "error_description"]) url.searchParams.delete(name);
      window.history.replaceState(window.history.state, "", url);
    }
    if (cancelled) setError("OpenRouter authorization was cancelled.");
    if ((code || state) && !(code && state)) setError("OpenRouter authorization was incomplete. Try connecting again.");
    const load = async () => {
      setBusy(true);
      try {
        if (code && state && !cancelled) {
          await completeOpenRouter(code, state);
          setMessage("OpenRouter connected.");
        }
      } catch (failure) {
        setError(errorText(failure, "OpenRouter could not connect."));
      }
      try {
        setStatus(await openRouterStatus());
      } catch (failure) {
        setError(errorText(failure, "Could not load the connection."));
      } finally {
        setBusy(false);
      }
    };
    void load();
  }, [userId]);

  const connect = async () => {
    setBusy(true);
    setError("");
    try {
      const { authorization_url } = await connectOpenRouter();
      const target = new URL(authorization_url);
      if (target.origin !== "https://openrouter.ai" || target.pathname !== "/auth") {
        throw new Error("Unexpected OpenRouter authorization URL.");
      }
      window.location.assign(target);
    } catch (failure) {
      setError(errorText(failure, "OpenRouter could not connect."));
      setBusy(false);
    }
  };

  const disconnect = async () => {
    setBusy(true);
    setError("");
    try {
      await disconnectOpenRouter();
      setStatus({ enabled: true, connected: false });
      setMessage("OpenRouter disconnected. Saved history is available.");
    } catch (failure) {
      setError(errorText(failure, "OpenRouter could not disconnect."));
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="space-y-3 border-t border-line p-5 text-sm" aria-labelledby="openrouter-title">
      <h2 id="openrouter-title" className="text-base font-semibold text-ink">Connect OpenRouter</h2>
      <p className="text-ink-dim">Approve GraphWeave in OpenRouter to create a key for this connection. Model requests use your OpenRouter credits.</p>
      <div className="flex flex-wrap items-center gap-3">
        {!userId ? (authUi.enabled ? <Link className="page-action" to="/sign-in">Sign in to connect</Link>
          : <span className="text-ink-muted">GraphWeave sign-in is required to connect.</span>)
          : status?.enabled ? (
            <button type="button" className="page-action" disabled={busy}
              onClick={() => void (status.connected ? disconnect() : connect())}>
              {status.connected ? "Disconnect OpenRouter" : "Connect OpenRouter"}
            </button>
          ) : null}
        <a className="text-blue underline underline-offset-4" href="https://openrouter.ai/settings/keys"
          target="_blank" rel="noreferrer">Create or manage keys in OpenRouter</a>
      </div>
      {busy ? <p role="status" className="text-ink-muted">Checking connection…</p> : null}
      {status?.enabled === false ? <p className="text-ink-muted">Connections are unavailable on this deployment.</p> : null}
      {message || status?.connected ? <p role="status" className="text-ink-dim">{message || "Connected to OpenRouter"}</p> : null}
      {status?.connected ? <Link className="inline-block underline" to="/">Back to your question</Link> : null}
      {error ? <p role="alert" className="text-red">{error}</p> : null}
    </section>
  );
}

export function OpenRouterSettings() {
  const { identity, openDemo, retrieving, graphSwitching } = useStudio();
  const navigate = useNavigate();
  const [runs, setRuns] = useState<DemoRun[] | null>(null);
  const [demoError, setDemoError] = useState(false);
  useEffect(() => {
    let current = true;
    void loadDemoRuns().then((items) => { if (current) setRuns(items); })
      .catch(() => { if (current) setDemoError(true); });
    return () => { current = false; };
  }, []);

  return (
    <>
      {identity.ready ? <Connection key={identity.userId ?? "guest"} userId={identity.userId} /> : null}
      <section className="space-y-3 border-t border-line p-5" aria-labelledby="openrouter-demo-title">
        <h2 id="openrouter-demo-title" className="text-base font-semibold text-ink">How it works</h2>
        <p className="text-sm text-ink-dim">Explore recorded GraphWeave runs without using OpenRouter credits.</p>
        {demoError ? <p role="alert" className="text-sm text-red">Could not load the recorded runs.</p>
          : runs === null ? <p role="status" className="text-sm text-ink-muted">Loading demo runs…</p>
          : runs.map((run) => (
            <details className="rounded-sm border border-line bg-paper p-3" key={run.query}>
              <summary className="cursor-pointer text-sm font-medium text-ink">{run.query}</summary>
              <p className="my-3 text-sm leading-6 text-ink-dim">{run.answer}</p>
              <button type="button" className="page-action" disabled={retrieving || graphSwitching}
                onClick={() => { navigate("/"); void openDemo(run); }}>Open demo trace</button>
            </details>
          ))}
      </section>
    </>
  );
}
