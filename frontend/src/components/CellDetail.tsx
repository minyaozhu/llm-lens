import { showToken, type Cell, type Run, type Track } from "../api";
import { scale } from "../color";

type Props = { run: Run; cell: Cell; track: Track | null; compact?: boolean };

/** Top-5 predictions (+ tracked token stats) for one (layer, position) cell. */
export function CellDetail({ run, cell, track, compact }: Props) {
  const { layer, pos } = cell;
  const ids = run.lens.ids[layer][pos];
  const probs = run.lens.probs[layer][pos];
  const input = run.tokens[pos]?.text ?? "";
  const next = run.tokens[pos + 1]?.text;
  return (
    <div className={`cell-detail${compact ? " compact" : ""}`}>
      <div className="cell-head">
        <strong>L{layer}</strong> <span className="muted">({run.layer_types[layer] === "full_attention" ? "global" : "local"} attn)</span> · pos {pos} · input{" "}
        <code>{showToken(input)}</code>
        {next !== undefined && (
          <>
            {" "}
            → actual next <code>{showToken(next)}</code>
          </>
        )}
        <span className="muted"> · entropy {run.lens.entropy[layer][pos].toFixed(2)} nats</span>
      </div>
      <ol className="top5">
        {ids.map((id, i) => (
          <li key={i}>
            <code className="tok">{showToken(run.vocab[String(id)] ?? "?")}</code>
            <span className="bar" style={{ width: `${Math.max(1, probs[i] * 100)}%`, background: scale(probs[i]) }} />
            <span className="pct">{(probs[i] * 100).toFixed(1)}%</span>
          </li>
        ))}
      </ol>
      {track && (
        <div className="track-stat">
          tracked <code>{showToken(track.token_text)}</code>: {(track.probs[layer][pos] * 100).toFixed(2)}% · rank #{track.ranks[layer][pos] + 1}
        </div>
      )}
    </div>
  );
}
