import { useEffect, useRef, useState, type MouseEvent } from "react";
import { getHeadMatrix, showToken, type HeadMatrix, type Run } from "../api";
import { scale } from "../color";

type Props = { run: Run; layer: number; head: number; query: number; onClose: () => void };

const MAX_PX = 560;

/** Modal <dialog> with the full query x key attention pattern of one head, drawn on a canvas. */
export function HeadModal({ run, layer, head, query, onClose }: Props) {
  const dlg = useRef<HTMLDialogElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [m, setM] = useState<HeadMatrix | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [hover, setHover] = useState<{ q: number; k: number } | null>(null);
  const [skipBos, setSkipBos] = useState(true);

  const T = run.tokens.length;
  const cell = Math.max(2, Math.min(36, Math.floor(MAX_PX / T)));
  const size = cell * T;
  const showLabels = cell >= 12;

  useEffect(() => {
    dlg.current?.showModal();
  }, []);

  useEffect(() => {
    const ac = new AbortController();
    getHeadMatrix(run.run_id, layer, head, ac.signal)
      .then(setM)
      .catch((e) => !ac.signal.aborted && setErr(String(e.message ?? e)));
    return () => ac.abort();
  }, [run.run_id, layer, head]);

  useEffect(() => {
    const c = canvas.current;
    if (!c || !m) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = size * dpr;
    c.height = size * dpr;
    const ctx = c.getContext("2d")!;
    ctx.scale(dpr, dpr);
    ctx.fillStyle = "#0b0d12";
    ctx.fillRect(0, 0, size, size);
    m.rows.forEach((row, q) => {
      const mx = Math.max(1e-6, ...(skipBos ? row.slice(1) : row));
      row.forEach((v, k) => {
        if (skipBos && k === 0) {
          ctx.fillStyle = "#222";
        } else {
          ctx.fillStyle = scale(Math.min(1, v / mx));
        }
        ctx.fillRect(k * cell, q * cell, cell, cell);
      });
    });
    // highlight the selected query row
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(0.75, query * cell + 0.75, (query + 1) * cell - 1.5, cell - 1.5);
  }, [m, size, cell, query, skipBos]);

  const onMove = (e: MouseEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const k = Math.floor((e.clientX - r.left) / cell);
    const q = Math.floor((e.clientY - r.top) / cell);
    setHover(q >= 0 && q < T && k >= 0 && k <= q ? { q, k } : null);
  };

  const tok = (i: number) => showToken(run.tokens[i]?.text ?? "");

  return (
    <dialog
      ref={dlg}
      className="head-modal"
      aria-labelledby="head-modal-title"
      {...({ closedby: "any" } as object)}
      onClose={onClose}
      onClick={(e) => {
        // fallback light-dismiss for browsers without closedby
        if (e.target === dlg.current) dlg.current?.close();
      }}
    >
      <header className="head-modal-head">
        <h2 id="head-modal-title">
          L{layer} H{head} <span className="muted">· {run.layer_types[layer] === "full_attention" ? "global" : "local"} · rows = query, cols = key</span>
        </h2>
        <form method="dialog">
          <button type="submit" aria-label="Close">✕ Close</button>
        </form>
      </header>
      <label className="small">
        <input type="checkbox" checked={skipBos} onChange={(e) => setSkipBos(e.target.checked)} /> Per-row colours ignoring &lt;bos&gt;
      </label>
      {err && <p className="error">{err}</p>}
      {!m && !err && <p className="muted">Loading…</p>}
      <div className="head-matrix" style={{ gridTemplateColumns: showLabels ? `auto ${size}px` : `${size}px` }}>
        {showLabels && (
          <div className="row-labels" style={{ gridRow: 1 }}>
            {run.tokens.map((_, i) => (
              <div key={i} style={{ height: cell, lineHeight: `${cell}px` }} className={i === query ? "cur" : ""}>
                {tok(i)}
              </div>
            ))}
          </div>
        )}
        <canvas ref={canvas} style={{ width: size, height: size }} onMouseMove={onMove} onMouseLeave={() => setHover(null)} role="img" aria-label={`Attention pattern for layer ${layer} head ${head}`} />
        {showLabels && (
          <div className="col-labels" style={{ gridColumn: 2, width: size }}>
            {run.tokens.map((_, i) => (
              <div key={i} style={{ width: cell }}>
                <span>{tok(i)}</span>
              </div>
            ))}
          </div>
        )}
      </div>
      <p className="small hover-readout" aria-live="polite">
        {hover && m
          ? `query ${hover.q} ${tok(hover.q)} → key ${hover.k} ${tok(hover.k)}: ${(m.rows[hover.q][hover.k] * 100).toFixed(1)}%`
          : "Hover the matrix to read weights. The white outline marks the selected query token."}
      </p>
    </dialog>
  );
}
