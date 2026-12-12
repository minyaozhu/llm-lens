import { useState } from "react";
import { steer, type ModelKey, type SteerFeature, type SteerResult } from "../api";

type Props = {
  prompt: string;
  model: ModelKey;
  features: SteerFeature[];
  onChange: (f: SteerFeature[]) => void;
  open: boolean;
  onToggle: (open: boolean) => void;
};

const MAX = 2;

/** Bottom drawer: steering list with relative-strength sliders and baseline vs steered generations. */
export function SteeringDrawer({ prompt, model, features, onChange, open, onToggle }: Props) {
  const [gen, setGen] = useState(32);
  const [busy, setBusy] = useState(false);
  const [res, setRes] = useState<SteerResult | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const update = (i: number, patch: Partial<SteerFeature>) => onChange(features.map((f, j) => (j === i ? { ...f, ...patch } : f)));

  const run = async () => {
    setBusy(true);
    setErr(null);
    try {
      setRes(await steer(prompt, model, gen, features));
    } catch (e) {
      setErr(String((e as Error).message ?? e));
    } finally {
      setBusy(false);
    }
  };

  const active = features.filter((f) => f.strength !== 0).length;

  return (
    <section className={`steer-drawer${open ? " open" : ""}`} aria-label="Feature steering">
      <header className="steer-head">
        <button type="button" className="steer-toggle" aria-expanded={open} aria-controls="steer-body" onClick={() => onToggle(!open)}>
          {open ? "▾" : "▸"} Steering <span className="muted">({features.length} feature{features.length === 1 ? "" : "s"}, {active} active)</span>
        </button>
        {!open && features.length === 0 && <span className="small muted">Add features with “+” in the SAE features tab.</span>}
      </header>

      {open && (
        <div id="steer-body" className="steer-body">
          <div className="steer-controls">
            {features.length === 0 && <p className="muted small">No features yet. Select a cell, open “SAE features”, and click “+” on a feature.</p>}
            <ul className="steer-list">
              {features.map((f, i) => (
                <li key={`${f.layer}:${f.id}`}>
                  <div className="steer-label" title={f.label ?? ""}>
                    <strong>
                      L{f.layer} #{f.id}
                    </strong>{" "}
                    <span className="muted">{f.label ?? "no label"}</span>
                  </div>
                  <label className="steer-slider">
                    <span className="sr-only">Strength for L{f.layer} #{f.id}</span>
                    <input type="range" min={-MAX} max={MAX} step={0.05} value={f.strength} onChange={(e) => update(i, { strength: Number(e.target.value) })} />
                    <output className={f.strength > 0 ? "pos" : f.strength < 0 ? "neg" : ""}>
                      {f.strength > 0 ? "+" : ""}
                      {f.strength.toFixed(2)}×
                    </output>
                  </label>
                  <button type="button" className="link small" onClick={() => update(i, { strength: 0 })}>
                    reset
                  </button>
                  <button type="button" className="link" aria-label={`Remove L${f.layer} #${f.id}`} onClick={() => onChange(features.filter((_, j) => j !== i))}>
                    ×
                  </button>
                </li>
              ))}
            </ul>
            <div className="steer-actions">
              <label className="small">
                Generate <input type="number" min={1} max={128} value={gen} onChange={(e) => setGen(Math.max(1, Math.min(128, Number(e.target.value) || 1)))} /> tokens
              </label>
              <button type="button" onClick={run} disabled={busy || !prompt}>
                {busy ? "Generating…" : "Generate baseline vs steered"}
              </button>
            </div>
            <p className="small muted">
              Strength = multiple of the layer's average residual-stream norm on this prompt (≈0.3–1× is usually enough; large values break fluency). Greedy decoding, same prompt as the
              current run{model === "it" ? " (chat template)" : ""}.
            </p>
            {err && <p className="error">{err}</p>}
          </div>

          <div className="steer-outputs" aria-live="polite">
            <div className="steer-out">
              <h3>Baseline</h3>
              <p>{res ? <><span className="muted">{prompt.length > 80 ? "…" + prompt.slice(-80) : prompt}</span>{res.baseline}</> : <span className="muted">—</span>}</p>
            </div>
            <div className="steer-out steered">
              <h3>
                Steered
                {res && res.applied.length > 0 && (
                  <span className="muted small">
                    {" "}
                    · {res.applied.filter((a) => a.abs_strength !== 0).map((a) => `L${a.layer}#${a.id} ${a.abs_strength > 0 ? "+" : ""}${a.abs_strength.toFixed(0)}`).join(", ") || "no active features"}
                  </span>
                )}
              </h3>
              <p>{res ? <><span className="muted">{prompt.length > 80 ? "…" + prompt.slice(-80) : prompt}</span>{res.steered}</> : <span className="muted">—</span>}</p>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
