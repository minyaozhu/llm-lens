import { useCallback, useRef, useState, type FormEvent } from "react";
import { createRun, exportRun, trackToken, type Cell, type ModelKey, type Run, type SteerFeature, type Track } from "./api";
import { CellDetail } from "./components/CellDetail";
import { LogitLens, type TrackMode } from "./components/LogitLens";
import { PromptBar } from "./components/PromptBar";
import { SaeTab } from "./components/SaeTab";
import { AttentionTab } from "./components/AttentionTab";
import { SteeringDrawer } from "./components/SteeringDrawer";
import { scale } from "./color";

type Tab = "pred" | "sae" | "att";

export default function App() {
  const [run, setRun] = useState<Run | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<Cell | null>(null);
  const [hover, setHover] = useState<Cell | null>(null);
  const [trackInput, setTrackInput] = useState("");
  const [track, setTrack] = useState<Track | null>(null);
  const [trackMode, setTrackMode] = useState<TrackMode>("prob");
  const [elapsed, setElapsed] = useState<number | null>(null);
  const [tab, setTab] = useState<Tab>("sae");
  const [steer, setSteer] = useState<SteerFeature[]>([]);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [runPrompt, setRunPrompt] = useState("");
  const onAddSteer = useCallback((f: SteerFeature) => {
    setSteer((s) => (s.some((x) => x.layer === f.layer && x.id === f.id) ? s : [...s, { ...f, strength: 0.5 }]));
    setDrawerOpen(true);
  }, []);

  const trackRef = useRef(trackInput);
  trackRef.current = trackInput;

  const onRun = useCallback(async (prompt: string, gen: number, model: ModelKey) => {
    setBusy(true);
    setError(null);
    const t0 = performance.now();
    try {
      const r = await createRun(prompt, gen, model);
      setRunPrompt(prompt);
      // Keep tracking the same token across runs.
      const tr = trackRef.current ? await trackToken(r.run_id, trackRef.current).catch(() => null) : null;
      setRun(r);
      setSelected({ layer: r.n_layers - 1, pos: r.n_prompt - 1 });
      setTrack(tr);
      setElapsed(performance.now() - t0);
    } catch (e) {
      setError(String((e as Error).message ?? e));
    } finally {
      setBusy(false);
    }
  }, []);

  const onTrack = async (e: FormEvent) => {
    e.preventDefault();
    if (!run) return;
    if (!trackInput) {
      setTrack(null);
      return;
    }
    try {
      setTrack(await trackToken(run.run_id, trackInput));
      setError(null);
    } catch (err) {
      setError(String((err as Error).message ?? err));
    }
  };

  const onSelect = useCallback((c: Cell) => setSelected(c), []);
  const onHover = useCallback((c: Cell | null) => setHover(c), []);
  const inspectCell = hover ?? selected;

  return (
    <div className="app">
      <header className="app-header">
        <h1>
          LLM Lens <span className="muted">· Gemma-2-2B internal state</span>
        </h1>
      </header>

      <PromptBar busy={busy} onRun={onRun} />
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}

      {!run && !busy && <p className="empty">Pick an example or type a prompt and press Analyze.</p>}

      {run && (
        <main className="workspace">
          <section className="lens-panel" aria-label="Logit lens">
            <div className="lens-toolbar">
              <form className="track-form" onSubmit={onTrack}>
                <label>
                  Track token
                  <input value={trackInput} onChange={(e) => setTrackInput(e.target.value)} placeholder='e.g. " Paris"' title="Leading spaces matter: ' Paris' and 'Paris' are different tokens" />
                </label>
                <button type="submit">Track</button>
                {track && (
                  <>
                    <fieldset className="seg">
                      <legend className="sr-only">Color by</legend>
                      <label>
                        <input type="radio" name="tm" checked={trackMode === "prob"} onChange={() => setTrackMode("prob")} /> prob
                      </label>
                      <label>
                        <input type="radio" name="tm" checked={trackMode === "rank"} onChange={() => setTrackMode("rank")} /> rank
                      </label>
                    </fieldset>
                    <span className="muted">
                      tracking <code>{JSON.stringify(track.token_text)}</code>
                      {track.multi_token && " (first sub-token only)"}
                    </span>
                    <button
                      type="button"
                      className="link"
                      onClick={() => {
                        setTrack(null);
                        setTrackInput("");
                      }}
                    >
                      clear
                    </button>
                  </>
                )}
              </form>
              <div className="legend" aria-hidden="true">
                <span>{track && trackMode === "rank" ? "rank 10k+" : "0%"}</span>
                <span className="legend-bar" style={{ background: `linear-gradient(to right, ${[0, 0.25, 0.5, 0.75, 1].map(scale).join(",")})` }} />
                <span>{track && trackMode === "rank" ? "#1" : "100%"}</span>
                {elapsed !== null && <span className="muted"> · {run.tokens.length} tokens in {(elapsed / 1000).toFixed(2)}s</span>}
              </div>
              <div className="run-meta">
                  <span className={`badge ${run.model === "it" ? "global" : "local"}`}>{run.model === "it" ? "gemma-2-2b-it · chat" : "gemma-2-2b · base"}</span>
                  <button type="button" className="chip" onClick={() => exportRun(run.run_id).catch((e) => setError(String(e.message ?? e)))} title="Download tokens + logit-lens grid as JSON">
                    Export JSON
                  </button>
              </div>
            </div>
            <LogitLens run={run} selected={selected} track={track} trackMode={trackMode} onSelect={onSelect} onHover={onHover} />
            <div className="inspector-strip" aria-live="off">
              {inspectCell && <CellDetail run={run} cell={inspectCell} track={track} compact />}
            </div>
          </section>

          <aside className="sidebar" aria-label="Selected cell">
            <div className="tabs" role="tablist">
              <button role="tab" id="tab-pred" aria-controls="panel" aria-selected={tab === "pred"} className={`tab${tab === "pred" ? " active" : ""}`} onClick={() => setTab("pred")}>
                Prediction
              </button>
              <button role="tab" id="tab-sae" aria-controls="panel" aria-selected={tab === "sae"} className={`tab${tab === "sae" ? " active" : ""}`} onClick={() => setTab("sae")}>
                SAE features
              </button>
              <button role="tab" id="tab-att" aria-controls="panel" aria-selected={tab === "att"} className={`tab${tab === "att" ? " active" : ""}`} onClick={() => setTab("att")}>
                Attention
              </button>
            </div>
            <div id="panel" role="tabpanel" aria-labelledby={`tab-${tab}`} className="tab-panel">
              {!selected && <p className="muted">Click a cell.</p>}
              {selected && tab === "pred" && <CellDetail run={run} cell={selected} track={track} />}
              {selected && tab === "sae" && <SaeTab run={run} cell={selected} steer={steer} onAddSteer={onAddSteer} />}
              {selected && tab === "att" && <AttentionTab run={run} cell={selected} />}
            </div>
          </aside>
        </main>
      )}
      {run && (
        <SteeringDrawer prompt={runPrompt} model={run.model} features={steer} onChange={setSteer} open={drawerOpen} onToggle={setDrawerOpen} />
      )}
    </div>
  );
}
