import { useEffect, useRef, useState } from "react";
import { getFeatureActs, getSae, showToken, type Cell, type FeatureActs, type Run, type SaeResult, type SteerFeature } from "../api";

type Props = {
  run: Run;
  cell: Cell;
  steer: SteerFeature[];
  onAddSteer: (f: SteerFeature) => void;
};

function useAsync<T>(key: string | null, load: (signal: AbortSignal) => Promise<T>, cache: Map<string, T>) {
  const [state, setState] = useState<{ key: string | null; data: T | null; error: string | null; loading: boolean }>({
    key: null,
    data: null,
    error: null,
    loading: false,
  });
  useEffect(() => {
    if (!key) return;
    const hit = cache.get(key);
    if (hit) {
      setState({ key, data: hit, error: null, loading: false });
      return;
    }
    const ac = new AbortController();
    setState((s) => ({ ...s, key, loading: true, error: null }));
    load(ac.signal)
      .then((d) => {
        cache.set(key, d);
        setState({ key, data: d, error: null, loading: false });
      })
      .catch((e) => {
        if (!ac.signal.aborted) setState({ key, data: null, error: String(e.message ?? e), loading: false });
      });
    return () => ac.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  return state;
}

/** Top SAE features at the selected (token, layer), with per-token highlighting for a chosen feature. */
export function SaeTab({ run, cell, steer, onAddSteer }: Props) {
  const saeCache = useRef(new Map<string, SaeResult>()).current;
  const actsCache = useRef(new Map<string, FeatureActs>()).current;
  const [focus, setFocus] = useState<{ layer: number; id: number } | null>(null);

  const saeKey = `${run.run_id}:${cell.layer}:${cell.pos}`;
  const sae = useAsync(saeKey, (s) => getSae(run.run_id, cell.layer, cell.pos, s), saeCache);

  // Reset feature focus when the run or layer changes (feature ids are per-layer).
  useEffect(() => setFocus(null), [run.run_id, cell.layer]);

  const actsKey = focus ? `${run.run_id}:${focus.layer}:${focus.id}` : null;
  const acts = useAsync(actsKey, (s) => getFeatureActs(run.run_id, focus!.layer, focus!.id, s), actsCache);

  const data = sae.key === saeKey ? sae.data : null;
  const maxAct = data?.features[0]?.act ?? 1;

  return (
    <div className="sae-tab">
      <div className="cell-head">
        <strong>L{cell.layer}</strong> · pos {cell.pos} · <code>{showToken(run.tokens[cell.pos]?.text ?? "")}</code>
        <span className="muted"> · Gemma Scope res 16k</span>
      </div>

      {sae.loading && !data && <p className="muted">Loading features… (first request waits for the SAEs to finish loading)</p>}
      {sae.error && <p className="error">{sae.error}</p>}
      {data?.is_bos && (
        <p className="warn small">
          ⚠ &lt;bos&gt; has a huge-norm residual that SAEs reconstruct poorly; its features are not meaningful.
        </p>
      )}

      {data && (
        <ol className="feature-list">
          {data.features.map((f) => {
            const isFocus = focus?.layer === cell.layer && focus.id === f.id;
            const queued = steer.some((s) => s.layer === cell.layer && s.id === f.id);
            return (
              <li key={f.id} className={isFocus ? "focus" : ""}>
                <button
                  type="button"
                  className="feature-main"
                  aria-pressed={isFocus}
                  onClick={() => setFocus(isFocus ? null : { layer: cell.layer, id: f.id })}
                  title="Highlight where this feature fires in the text"
                >
                  <span className="feature-label">{f.label ?? <em className="muted">no label</em>}</span>
                  <span className="feature-bar" style={{ width: `${(f.act / maxAct) * 100}%` }} />
                  <span className="feature-meta">
                    #{f.id} · {f.act.toFixed(1)}
                  </span>
                </button>
                <a className="icon-btn" href={f.url} target="_blank" rel="noreferrer" aria-label={`Open feature ${f.id} on Neuronpedia`} title="Open on Neuronpedia">
                  ↗
                </a>
                <button
                  type="button"
                  className="icon-btn"
                  disabled={queued}
                  aria-label={`Add feature ${f.id} to steering`}
                  title={queued ? "Already in steering list" : "Add to steering"}
                  onClick={() => onAddSteer({ layer: cell.layer, id: f.id, label: f.label, strength: 0 })}
                >
                  {queued ? "✓" : "+"}
                </button>
              </li>
            );
          })}
        </ol>
      )}

      {focus && (
        <section className="feature-text" aria-label="Feature activation across the text">
          <div className="small muted">
            Feature <strong>L{focus.layer} #{focus.id}</strong> across the text
            {acts.data && acts.key === actsKey && (
              <> · max {Math.max(...acts.data.acts.slice(1)).toFixed(1)} (excl. &lt;bos&gt;)</>
            )}
          </div>
          {acts.error && <p className="error">{acts.error}</p>}
          <p className="token-flow">
            {run.tokens.map((t, p) => {
              const a = acts.key === actsKey && acts.data ? acts.data.acts[p] : 0;
              // Normalize colours by the max over real tokens: <bos> often has huge, meaningless activations.
              const m = acts.data ? Math.max(1e-6, ...acts.data.acts.slice(1)) : 1;
              const alpha = p === 0 ? 0 : a > 0 ? 0.15 + 0.85 * Math.min(1, a / m) : 0;
              return (
                <span
                  key={p}
                  className={`tok-span${p === cell.pos ? " cur" : ""}`}
                  style={{ background: alpha ? `rgb(255 140 50 / ${alpha})` : undefined }}
                  title={`pos ${p}: ${a.toFixed(2)}`}
                >
                  {t.text === "<bos>" ? "⟨bos⟩" : t.text.replace(/\n/g, "⏎\n")}
                </span>
              );
            })}
          </p>
        </section>
      )}

      {data && (
        <footer className="sae-footer small muted">
          L0 {data.stats.l0} active / {data.stats.d_sae} · token recon cos {data.stats.cosine.toFixed(3)} · rel err {(data.stats.rel_error * 100).toFixed(1)}%
          {data.stats.run_var_explained !== null && <> · layer var. explained {(data.stats.run_var_explained * 100).toFixed(1)}%</>}
        </footer>
      )}
    </div>
  );
}
