import { memo, useCallback, useEffect, useRef, type KeyboardEvent } from "react";
import { showToken, type Cell, type Run, type Track } from "../api";
import { rankToT, scale, textOn } from "../color";

export type TrackMode = "prob" | "rank";

type Props = {
  run: Run;
  selected: Cell | null;
  track: Track | null;
  trackMode: TrackMode;
  onSelect: (c: Cell) => void;
  onHover: (c: Cell | null) => void;
};

/**
 * Logit-lens heatmap: rows = layers (final layer on top), columns = token positions.
 * Each cell shows the top-1 lens prediction coloured by probability (or, in track
 * mode, the tracked token's probability / rank). Implemented as an ARIA grid with a
 * roving tabindex so arrow keys move between cells.
 */
function LogitLensImpl({ run, selected, track, trackMode, onSelect, onHover }: Props) {
  const gridRef = useRef<HTMLDivElement>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const { n_layers, tokens, lens, vocab, n_prompt } = run;
  useEffect(() => {
    scrollRef.current?.scrollTo({ left: 0, top: 0 });
  }, [run.run_id]);
  const T = tokens.length;
  const layers = Array.from({ length: n_layers }, (_, i) => n_layers - 1 - i);
  const active = selected ?? { layer: n_layers - 1, pos: T - 1 };

  const focusCell = useCallback((c: Cell) => {
    const el = gridRef.current?.querySelector<HTMLElement>(`[data-l="${c.layer}"][data-p="${c.pos}"]`);
    el?.focus();
    el?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, []);

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.altKey || e.ctrlKey || e.metaKey || e.defaultPrevented) return;
    const t = e.target as HTMLElement;
    if (!t.dataset.l) return;
    const cur = { layer: Number(t.dataset.l), pos: Number(t.dataset.p) };
    let next: Cell | null = null;
    if (e.key === "ArrowUp" && cur.layer < n_layers - 1) next = { ...cur, layer: cur.layer + 1 };
    if (e.key === "ArrowDown" && cur.layer > 0) next = { ...cur, layer: cur.layer - 1 };
    if (e.key === "ArrowLeft" && cur.pos > 0) next = { ...cur, pos: cur.pos - 1 };
    if (e.key === "ArrowRight" && cur.pos < T - 1) next = { ...cur, pos: cur.pos + 1 };
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      onSelect(cur);
      return;
    }
    if (!next) return; // let the browser scroll natively
    e.preventDefault();
    onSelect(next);
    focusCell(next);
  };

  return (
    <div className="lens-scroll" ref={scrollRef}>
      <div
        ref={gridRef}
        className="lens-grid"
        role="grid"
        aria-label="Logit lens: top prediction per layer and token"
        aria-rowcount={n_layers + 2}
        aria-colcount={T + 1}
        style={{ gridTemplateColumns: `3.5rem repeat(${T}, var(--cell-w))` }}
        onKeyDown={onKeyDown}
        onMouseLeave={() => onHover(null)}
      >
        <div role="row" className="lens-row">
          <div role="columnheader" className="lens-corner top">
            next
          </div>
          {tokens.map((_, p) => (
            <div role="columnheader" key={p} className="lens-next" title="Actual next token in the text">
              {p + 1 < T ? showToken(tokens[p + 1].text) : ""}
            </div>
          ))}
        </div>
        {layers.map((l) => (
          <div role="row" className="lens-row" key={l}>
            <div role="rowheader" className={`lens-layer ${run.layer_types[l] === "full_attention" ? "global" : ""}`}>
              L{l}
            </div>
            {tokens.map((_, p) => {
              const topId = lens.ids[l][p][0];
              const prob = lens.probs[l][p][0];
              let t = prob;
              let label = showToken(vocab[String(topId)] ?? "?");
              if (track) {
                t = trackMode === "prob" ? track.probs[l][p] : rankToT(track.ranks[l][p]);
                label = trackMode === "prob" ? `${(track.probs[l][p] * 100).toFixed(track.probs[l][p] < 0.1 ? 1 : 0)}%` : `#${track.ranks[l][p] + 1}`;
              }
              const isSel = selected?.layer === l && selected?.pos === p;
              const isActive = active.layer === l && active.pos === p;
              return (
                <div
                  role="gridcell"
                  key={p}
                  data-l={l}
                  data-p={p}
                  tabIndex={isActive ? 0 : -1}
                  aria-selected={isSel}
                  className={`lens-cell${isSel ? " sel" : ""}${p >= n_prompt ? " gen" : ""}`}
                  style={{ background: scale(t), color: textOn(t) }}
                  onClick={() => onSelect({ layer: l, pos: p })}
                  onMouseEnter={() => onHover({ layer: l, pos: p })}
                  onFocus={() => onHover({ layer: l, pos: p })}
                >
                  {label}
                </div>
              );
            })}
          </div>
        ))}
        <div role="row" className="lens-row">
          <div role="rowheader" className="lens-corner bottom">
            input
          </div>
          {tokens.map((tok, p) => (
            <div role="columnheader" key={p} className={`lens-input${p >= n_prompt ? " gen" : ""}`} title={`position ${p}`}>
              {showToken(tok.text)}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

export const LogitLens = memo(LogitLensImpl);
