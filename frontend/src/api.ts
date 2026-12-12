export type TokenInfo = { id: number; text: string };

export type LensGrid = {
  ids: number[][][]; // [layer][pos][k]
  probs: number[][][];
  entropy: number[][];
};

export type Run = {
  run_id: string;
  model: string;
  n_layers: number;
  n_heads: number;
  layer_types: string[];
  n_prompt: number;
  tokens: TokenInfo[];
  lens: LensGrid;
  vocab: Record<string, string>;
};

export type Track = {
  token_id: number;
  token_text: string;
  multi_token: boolean;
  probs: number[][]; // [layer][pos]
  ranks: number[][];
};

export type Cell = { layer: number; pos: number };

async function asJson<T>(r: Response): Promise<T> {
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try {
      const body = await r.json();
      if (body?.detail) msg = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* not JSON */
    }
    throw new Error(msg);
  }
  return r.json() as Promise<T>;
}

export async function createRun(prompt: string, genTokens: number): Promise<Run> {
  const r = await fetch("/api/runs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt, gen_tokens: genTokens, model: "base" }),
  });
  return asJson<Run>(r);
}

export async function trackToken(runId: string, token: string): Promise<Track> {
  const r = await fetch(`/api/runs/${runId}/track?token=${encodeURIComponent(token)}`);
  return asJson<Track>(r);
}

/** Make whitespace visible in token labels. */
export function showToken(t: string): string {
  return t.replace(/\n/g, "⏎").replace(/\t/g, "⇥").replace(/^ /, "·").replace(/ /g, "·") || "∅";
}
