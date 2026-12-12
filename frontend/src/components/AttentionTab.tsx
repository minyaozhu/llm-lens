import { useRef, useState } from "react";
import { getAttention, showToken, type AttentionResult, type Cell, type Run } from "../api";
import { useAsync } from "../hooks/useAsync";
import { HeadModal } from "./HeadModal";

type Props = { run: Run; cell: Cell };

/** For the selected (token, layer): where that token attends, one row per head. */
export function AttentionTab({ run, cell }: Props) {
  const cache = useRef(new Map<string, AttentionResult>()).current;
  const key = `${run.run_id}:${cell.layer}:${cell.pos}`;
  const att = useAsync(key, (s) => getAttention(run.run_id, cell.layer, cell.pos, s), cache);
  const [skipBos, setSkipBos] = useState(true);
  const [openHead, setOpenHead] = useState<number | null>(null);

  const data = att.key === key ? att.data : null;
  const isGlobal = run.layer_types[cell.layer] === "full_attention";

  return (
    <div className="att-tab">
      <div className="cell-head">
        <strong>L{cell.layer}</strong> <span className={`badge ${isGlobal ? "global" : "local"}`}>{isGlobal ? "global" : "local · window 4096"}</span> · query pos {cell.pos}{" "}
        <code>{showToken(run.tokens[cell.pos]?.text ?? "")}</code>
      </div>
      <label className="small">
        <input type="checkbox" checked={skipBos} onChange={(e) => setSkipBos(e.target.checked)} /> Rescale colours ignoring &lt;bos&gt; (attention sink)
      </label>

      {att.loading && !data && <p className="muted">Loading…</p>}
      {att.error && <p className="error">{att.error}</p>}

      {data && (
        <ol className="head-list">
          {data.heads.map((h) => {
            const w = h.weights;
            const scaleMax = Math.max(1e-6, ...(skipBos ? w.slice(1) : w));
            const top = h.top.find((t) => !(skipBos && t.pos === 0)) ?? h.top[0];
            return (
              <li key={h.head} className="head-row">
                <div className="head-meta">
                  <button type="button" className="head-btn" onClick={() => setOpenHead(h.head)} title="Open full attention pattern for this head">
                    H{h.head} ⤢
                  </button>
                  <span className="small muted">
                    bos {(h.bos * 100).toFixed(0)}% · prev {(h.prev * 100).toFixed(0)}% · top <code>{showToken(run.tokens[top.pos]?.text ?? "")}</code>@{top.pos} {(top.w * 100).toFixed(0)}%
                  </span>
                </div>
                <p className="token-flow att-flow">
                  {run.tokens.slice(0, cell.pos + 1).map((t, p) => {
                    const v = w[p] ?? 0;
                    const a = skipBos && p === 0 ? 0 : Math.min(1, v / scaleMax);
                    return (
                      <span
                        key={p}
                        className={`tok-span${p === cell.pos ? " cur" : ""}`}
                        style={{ background: a > 0.02 ? `rgb(80 160 255 / ${0.1 + 0.9 * a})` : undefined }}
                        title={`→ pos ${p} ${JSON.stringify(t.text)}: ${(v * 100).toFixed(1)}%`}
                      >
                        {t.text === "<bos>" ? "⟨bos⟩" : t.text.replace(/\n/g, "⏎\n")}
                      </span>
                    );
                  })}
                </p>
              </li>
            );
          })}
        </ol>
      )}

      {openHead !== null && <HeadModal run={run} layer={cell.layer} head={openHead} query={cell.pos} onClose={() => setOpenHead(null)} />}
    </div>
  );
}
