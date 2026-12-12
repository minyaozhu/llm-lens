// Perceptual "viridis"-like scale, t in [0,1].
const STOPS: [number, number, number][] = [
  [68, 1, 84],
  [59, 82, 139],
  [33, 145, 140],
  [94, 201, 98],
  [253, 231, 37],
];

export function scale(t: number): string {
  const x = Math.min(1, Math.max(0, t)) * (STOPS.length - 1);
  const i = Math.min(STOPS.length - 2, Math.floor(x));
  const f = x - i;
  const [a, b] = [STOPS[i], STOPS[i + 1]];
  const c = a.map((v, j) => Math.round(v + (b[j] - v) * f));
  return `rgb(${c[0]} ${c[1]} ${c[2]})`;
}

/** Text color that stays readable on scale(t). */
export function textOn(t: number): string {
  return t > 0.55 ? "#111" : "#f5f5f5";
}

/** Map a rank (0 = top) to [0,1], log-scaled: rank 0 -> 1, rank >= 10k -> 0. */
export function rankToT(rank: number): number {
  return 1 - Math.min(1, Math.log10(rank + 1) / 4);
}
