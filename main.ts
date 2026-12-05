// Undervisited Radar: rank eligible games by estimated breakout probability.
// An ensemble of regularised logistic models fitted on the public practice
// snapshots (leave-one-snapshot-out validated), using recent level, growth
// slope, spike shape, favourites share, session length, age, and snapshot
// context (platform drift and median growth). Deterministic, offline.

import { readdirSync, readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { join } from "node:path";

// Each row: intercept followed by one weight per feature (see features()).
const MODELS: number[][] = [
  [-13.810735, -0.185091, 0.35812, 0.220303, -2.0138, 1.297048, 0.02646, 0.300535, 18.429623, 0.554219, -0.198859, -1.137104, 0.101032, 1.323129, -0.125471, -0.203914, 4.020538, 1.831135, 2.371727, 1.744492, -2.436168, -0.331167, 3.200795, 0.940599, 0.223561, 0.763226, 0.0, 39.101948, 0.0, 0.0, 0.164689, -4.209645],
  [-14.251508, -0.185311, 0.370343, 0.235362, 0.258318, 1.221656, 0.039329, 0.317601, 15.754609, 0.422298, -0.187186, -1.276464, 0.104672, 1.307636, -0.120403, -0.199834, 3.99401, 1.764622, 2.421311, 1.802178, -2.171832, -0.341673, 0.0, 0.0, 0.272898, 1.413596, 1.790097, 36.924208, -0.199858, 2.700559, 0.166313, 0.0],
  [-16.684496, -0.358385, 0.509308, 0.214233, -5.06555, 1.695838, 0.031284, 0.442591, 24.538787, 0.828265, -0.265079, -1.213922, 0.258174, 2.517166, -0.3161, -0.369086, 4.265493, 1.693701, 4.565827, 3.769895, -2.1509, -0.409071, 3.361397, 0.872916, 0.472473, 1.363351, 1.751935, 40.818748, -0.319304, 4.893186, 0.310183, -7.656797],
  [-13.273088, -0.130829, 0.308233, 0.209581, -1.272861, 1.150166, 0.036294, 0.22195, 15.644427, 0.439973, -0.171444, -1.081819, 0.066942, 1.002006, -0.075023, -0.141419, 3.759724, 1.792959, 1.722084, 1.132265, -2.334584, -0.286793, 2.9011, 0.953323, 0.16029, 1.262386, 2.168372, 34.689483, -0.074155, 2.093489, 0.117921, -2.617372],
];

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

function num(v: unknown, fallback = 0): number {
  return typeof v === "number" && Number.isFinite(v) ? v : fallback;
}

function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function slope(d: number[]): number {
  const n = d.length;
  if (n < 2) return 0;
  const mx = (n - 1) / 2;
  const ys = d.map((v) => Math.log(Math.max(v, 0) + 30));
  const my = ys.reduce((a, b) => a + b, 0) / n;
  let numSum = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    numSum += (i - mx) * (ys[i] - my);
    den += (i - mx) * (i - mx);
  }
  return den === 0 ? 0 : numSum / den;
}

function features(g: Game, drift: number, candFrac: number, medSlope: number): number[] {
  const d = g.daily_visits;
  const last = d[d.length - 1] ?? 0;
  const last3 = d.slice(-3);
  const last7 = d.slice(-7);
  const m3 = last3.reduce((a, b) => a + b, 0) / Math.max(last3.length, 1);
  const med3 = median(last3);
  const m7 = last7.reduce((a, b) => a + b, 0) / Math.max(last7.length, 1);
  const prev4arr = d.slice(-7, -3);
  const prev4 = prev4arr.length ? prev4arr.reduce((a, b) => a + b, 0) / prev4arr.length : m3;
  const first7arr = d.slice(0, 7);
  const first7 = first7arr.reduce((a, b) => a + b, 0) / Math.max(first7arr.length, 1);
  const sl = slope(d);
  const fav = g.favorites / Math.max(g.visits, 1);
  const sess = Math.min(g.avg_session_min, 40);
  const age = Math.max(g.days_since_release, 1);
  const medPrev = Math.max(median(d.slice(-8, -1)), 1);
  const spike = Math.max(0, Math.log((last + 1) / medPrev) - 0.7);
  const cap = Math.min(Math.max(sl * 0.8 + drift, -0.03), 0.16);
  let proj = 0;
  for (let t = 1; t <= 30; t++) proj += Math.exp(cap * t);
  proj *= Math.max(med3, 1);
  const need = Math.max(100000 - g.visits, 1);
  return [
    Math.log1p(med3),
    Math.log1p(m3),
    Math.log1p(m7),
    sl,
    slope(last7),
    Math.log((m3 + 20) / (prev4 + 20)),
    Math.log((m7 + 20) / (first7 + 20)),
    fav,
    sess / 10,
    Math.log(age),
    g.visits / 25000,
    Math.log1p(g.visits),
    d.filter((v) => v > 0).length / 14,
    spike,
    Math.max(...d, 0) / (m7 + 20),
    last / (Math.max(...d, 0) + 1),
    last7.filter((v) => v > 300).length / 7,
    age <= 2 ? 1 : 0,
    age >= 3 && age <= 4 ? 1 : 0,
    age >= 5 && age <= 9 ? 1 : 0,
    Math.log1p(med3) * (age <= 4 ? 1 : 0),
    sl * fav * 10,
    (sl * sess) / 10,
    Math.log((proj + 1) / need),
    drift * 7,
    candFrac,
    medSlope,
    Math.log1p(med3) * drift * 7,
    sl * drift * 7,
    Math.log(need / 30 / Math.max(med3, 1)),
    (fav * sess) / 10,
  ];
}

function probability(g: Game, drift: number, candFrac: number, medSlope: number): number {
  const x = features(g, drift, candFrac, medSlope);
  let total = 0;
  for (const model of MODELS) {
    let z = model[0];
    for (let i = 0; i < x.length; i++) z += model[i + 1] * x[i];
    total += 1 / (1 + Math.exp(-z));
  }
  return total / MODELS.length;
}

export function rankedIds(snapshot: unknown): string[] {
  try {
    const gamesRaw = (snapshot as { games?: unknown })?.games;
    if (!Array.isArray(gamesRaw)) return [];
    const games: Game[] = [];
    for (const raw of gamesRaw) {
      if (!raw || typeof raw !== "object") continue;
      const r = raw as Record<string, unknown>;
      if (typeof r.id !== "string" || !Array.isArray(r.daily_visits)) continue;
      const daily = r.daily_visits.map((v) => Math.max(num(v), 0));
      if (daily.length === 0) continue;
      games.push({
        id: r.id,
        visits: num(r.visits),
        favorites: num(r.favorites),
        avg_session_min: num(r.avg_session_min),
        days_since_release: num(r.days_since_release, 1),
        daily_visits: daily,
      });
    }
    const eligible = games.filter((g) => g.visits < 25000);
    if (eligible.length === 0) return [];

    // Platform drift from established games: second half vs first half.
    const established = games.filter((g) => g.visits >= 25000);
    let drift = 0;
    if (established.length > 0) {
      let first = 0;
      let second = 0;
      let half = 7;
      for (const g of established) {
        const d = g.daily_visits;
        half = Math.max(Math.floor(d.length / 2), 1);
        first += d.slice(0, half).reduce((a, b) => a + b, 0);
        second += d.slice(half).reduce((a, b) => a + b, 0);
      }
      drift = Math.log((second + 1) / (first + 1)) / half;
    }
    const candFrac =
      eligible.filter((g) => g.daily_visits.slice(-3).reduce((a, b) => a + b, 0) / 3 > 400).length /
      eligible.length;
    const medSlope = median(eligible.map((g) => slope(g.daily_visits)));

    const scored = eligible
      .map((g) => ({ id: g.id, p: probability(g, drift, candFrac, medSlope) }))
      .sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));

    // Week-shape policy, chosen by leave-one-snapshot-out validation:
    // a viral-looking week (median game growing fast, platform drifting up)
    // has more breakouts than picks, so fill the list; a weak week
    // (platform drifting down, median game flat) may have none, so only a
    // very strong candidate is named; otherwise name confident picks only.
    const viralLike = medSlope >= 0.04 && drift >= 0.01;
    const weakWeek = drift < -0.004 && medSlope < 0.012;
    const threshold = viralLike ? 0.03 : weakWeek ? 0.4 : 0.18;
    return scored.filter((s) => s.p >= threshold).slice(0, 10).map((s) => s.id);
  } catch {
    return [];
  }
}

function answerFor(text: string): string {
  let ranked: string[] = [];
  try {
    ranked = rankedIds(JSON.parse(text.replace(/^\uFEFF/, "")));
  } catch {
    ranked = [];
  }
  return JSON.stringify({ ranked }) + "\n";
}

function main(): void {
  const [inArg, outArg] = process.argv.slice(2);
  if (inArg && outArg) {
    writeFileSync(outArg, answerFor(readFileSync(inArg, "utf8")));
    return;
  }
  const pairs: Array<[string, string]> = [
    ["/input", "/output"],
    ["input", "output"],
  ];
  if (process.env.MAKEFUN_INPUT_DIR && process.env.MAKEFUN_OUTPUT_DIR) {
    pairs.unshift([process.env.MAKEFUN_INPUT_DIR, process.env.MAKEFUN_OUTPUT_DIR]);
  }
  for (const [inDir, outDir] of pairs) {
    if (!existsSync(inDir)) continue;
    const names = readdirSync(inDir).filter((n) => n.endsWith(".in")).sort();
    if (names.length === 0) continue;
    mkdirSync(outDir, { recursive: true });
    for (const name of names) {
      const out = join(outDir, name.slice(0, -3) + ".out");
      writeFileSync(out, answerFor(readFileSync(join(inDir, name), "utf8")));
    }
    return;
  }
  // Fallback for local use: stdin to stdout.
  let text = "";
  process.stdin.setEncoding("utf8");
  process.stdin.on("data", (chunk) => (text += chunk));
  process.stdin.on("end", () => process.stdout.write(answerFor(text)));
}

main();
