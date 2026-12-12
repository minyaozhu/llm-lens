export type TokenInfo = { id: number; text: string };

export type LensGrid = {
  ids: number[][][]; // [layer][pos][k]
  probs: number[][][];
  entropy: number[][];
};

export type ModelKey = "base" | "it";

export type Run = {
  run_id: string;
  model: ModelKey;
  chat: boolean;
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

export async function createRun(prompt: string, genTokens: number, model: ModelKey = "base"): Promise<Run> {
  const r = await fetch("/api/runs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt, gen_tokens: genTokens, model }),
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

export type SaeFeature = { id: number; act: number; label: string | null; url: string };

export type SaeResult = {
  layer: number;
  pos: number;
  is_bos: boolean;
  features: SaeFeature[];
  stats: { l0: number; d_sae: number; cosine: number; rel_error: number; run_var_explained: number | null };
};

export type FeatureActs = { layer: number; feature: number; label: string | null; url: string; acts: number[]; max: number };

export type SteerFeature = { layer: number; id: number; label: string | null; strength: number };

export type HeadRow = {
  head: number;
  weights: number[]; // sources 0..pos
  bos: number;
  self: number;
  prev: number;
  entropy: number;
  top: { pos: number; w: number }[];
};
export type AttentionResult = { layer: number; pos: number; layer_type: string; heads: HeadRow[] };
export type HeadMatrix = { layer: number; head: number; rows: number[][] };

export async function getAttention(runId: string, layer: number, pos: number, signal?: AbortSignal): Promise<AttentionResult> {
  return asJson<AttentionResult>(await fetch(`/api/runs/${runId}/attention?layer=${layer}&pos=${pos}`, { signal }));
}

export async function getHeadMatrix(runId: string, layer: number, head: number, signal?: AbortSignal): Promise<HeadMatrix> {
  return asJson<HeadMatrix>(await fetch(`/api/runs/${runId}/attention/head?layer=${layer}&head=${head}`, { signal }));
}

export async function getSae(runId: string, layer: number, pos: number, signal?: AbortSignal): Promise<SaeResult> {
  return asJson<SaeResult>(await fetch(`/api/runs/${runId}/sae?layer=${layer}&pos=${pos}`, { signal }));
}

export async function getFeatureActs(runId: string, layer: number, id: number, signal?: AbortSignal): Promise<FeatureActs> {
  return asJson<FeatureActs>(await fetch(`/api/runs/${runId}/sae/feature?layer=${layer}&id=${id}`, { signal }));
}

export type SteerResult = {
  model: ModelKey;
  chat: boolean;
  baseline: string;
  steered: string;
  applied: { layer: number; id: number; abs_strength: number }[];
  layer_norms: Record<string, number>;
};

export async function steer(prompt: string, model: ModelKey, genTokens: number, features: SteerFeature[]): Promise<SteerResult> {
  const r = await fetch("/api/steer", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt, model, gen_tokens: genTokens, features: features.map((f) => ({ layer: f.layer, id: f.id, strength: f.strength })) }),
  });
  return asJson<SteerResult>(r);
}

/** Download the run as a JSON file. */
export async function exportRun(runId: string): Promise<void> {
  const data = await asJson<unknown>(await fetch(`/api/runs/${runId}/export`));
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 1)], { type: "application/json" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = `llm-lens-run-${runId}.json`;
  a.click();
  URL.revokeObjectURL(url);
}
