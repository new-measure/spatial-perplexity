import type { Coordinates } from "./parse.js";
import type { Place } from "./places.js";

/** Great-circle distance on a sphere of radius 6,371 km. */
export function haversineMeters(a: Coordinates, b: Coordinates): number {
  const rad = Math.PI / 180;
  const dLat = (b.latitude - a.latitude) * rad, dLon = (b.longitude - a.longitude) * rad;
  const h = Math.sin(dLat / 2) ** 2 + Math.cos(a.latitude * rad) * Math.cos(b.latitude * rad) * Math.sin(dLon / 2) ** 2;
  return 12_742_000 * Math.asin(Math.sqrt(h));
}

export const THRESHOLDS = { within250m: 250, within500m: 500, within1km: 1_000, within2km: 2_000 } as const;
export type ThresholdKey = keyof typeof THRESHOLDS;
export const HEADLINE: ThresholdKey = "within250m";
/** Human-readable distance of the headline threshold, e.g. "250 m". */
export const HEADLINE_LABEL = THRESHOLDS[HEADLINE] >= 1_000 ? `${THRESHOLDS[HEADLINE] / 1_000} km` : `${THRESHOLDS[HEADLINE]} m`;

/** Spatial log-likelihood scorer version; bump if the density model or constants change. */
export const SCORER_VERSION = "student-t2-v1";
/** Floor on effective 50% radius (metres) to absorb Google Places building/campus centroid noise. */
export const MIN_RADIUS_50_METERS = 25;
/** Total US area (km^2) used as the uniform reference baseline for bitsSaved. */
export const US_AREA_KM2 = 9_833_520;
/** Earth surface area (km^2, sphere radius 6,371 km) used as fallback NLL for invalid replies. */
export const EARTH_AREA_KM2 = 4 * Math.PI * 6_371 * 6_371;
export const US_BASELINE_NLL_BITS = Math.log2(US_AREA_KM2);
export const INVALID_NLL_BITS = Math.log2(EARTH_AREA_KM2);

/**
 * 2D isotropic Student-t (df = 2) negative log-likelihood in bits/km^2:
 *   p(d; r) = 1 / (pi * r^2 * (1 + (d/r)^2)^2), where r = max(radius50Meters, MIN_RADIUS_50_METERS).
 * The integral over d <= r is exactly 0.5, so r is the exact 50% confidence radius.
 */
export function studentT2NllBits(errorMeters: number, radius50Meters: number): number {
  const rKm = Math.max(radius50Meters, MIN_RADIUS_50_METERS) / 1_000;
  const dKm = errorMeters / 1_000;
  return Math.log2(Math.PI * rKm * rKm) + 2 * Math.log2(1 + (dKm / rKm) ** 2);
}

/** Spatial perplexity: effective uncertainty radius (metres) for a mean NLL in bits/km^2. */
export function effectiveRadiusMeters(meanNllBits: number): number {
  return (2 ** (meanNllBits / 2) / Math.sqrt(Math.PI)) * 1_000;
}

/** 95% normal confidence interval for a sample mean; null when empty. */
export function meanCi95(values: number[], z = 1.96): [number, number] | null {
  const n = values.length;
  if (n === 0) return null;
  const mean = values.reduce((s, x) => s + x, 0) / n;
  if (n === 1) return [mean, mean];
  const variance = values.reduce((s, x) => s + (x - mean) ** 2, 0) / (n - 1);
  const margin = z * Math.sqrt(variance / n);
  return [mean - margin, mean + margin];
}

/** Wilson score 95% interval for a pass rate; [0, 1] when there are no results. */
export function wilsonInterval(passed: number, total: number, z = 1.96): [number, number] {
  if (total === 0) return [0, 1];
  const p = passed / total, denominator = 1 + z * z / total;
  const centre = (p + z * z / (2 * total)) / denominator;
  const margin = z * Math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator;
  return [Math.max(0, centre - margin), Math.min(1, centre + margin)];
}

export interface Summary {
  places: number;
  invalid: number;
  /** Lower median of valid errors (element floor((n-1)/2) after sorting); null if none are valid. */
  medianErrorMeters: number | null;
  within250m: number;
  within500m: number;
  within1km: number;
  within2km: number;
  ci95: Record<ThresholdKey, [number, number]>;
  /** Mean 2D Student-t (df = 2) NLL in bits/km^2 over all places; invalid answers receive INVALID_NLL_BITS. Lower is better. */
  meanNllBits: number | null;
  nllBitsCi95: [number, number] | null;
  /** Mean bits saved over uniform US area (US_BASELINE_NLL_BITS - meanNllBits). Higher is better. */
  meanBitsSaved: number | null;
  bitsSavedCi95: [number, number] | null;
  /** Spatial perplexity: effective uncertainty radius in metres. Lower is better. */
  effectiveRadiusMeters: number | null;
  effectiveRadiusCi95Meters: [number, number] | null;
  /** Share of valid answers with errorMeters <= max(radius50Meters, MIN_RADIUS_50_METERS) (ideal = 0.50). */
  coverage50: number | null;
  coverage50Ci95: [number, number] | null;
  /** Lower median of self-reported radius50Meters over valid answers. */
  medianRadius50Meters: number | null;
}

/**
 * Summarizes predictions over a set of places. Threshold shares and mean NLL are computed over
 * all places (invalid answers count as misses and receive INVALID_NLL_BITS). Medians and 50%
 * coverage use valid answers only; `invalid` reports how many were excluded.
 */
export function summarize(
  answers: { errorMeters: number | null; radius50Meters?: number | null; nllBits?: number | null }[],
): Summary {
  const validErrors = answers.flatMap((a) => a.errorMeters === null ? [] : [a.errorMeters]).sort((a, b) => a - b);
  const n = answers.length;
  const hits = (m: number) => validErrors.filter((e) => e <= m).length;
  const shares = {} as Record<ThresholdKey, number>, ci95 = {} as Record<ThresholdKey, [number, number]>;
  for (const [key, meters] of Object.entries(THRESHOLDS) as [ThresholdKey, number][]) {
    shares[key] = n ? hits(meters) / n : 0;
    ci95[key] = wilsonInterval(hits(meters), n);
  }
  const base = {
    places: n,
    invalid: n - validErrors.length,
    medianErrorMeters: validErrors.length ? validErrors[Math.floor((validErrors.length - 1) / 2)] : null,
    ...shares,
    ci95,
  };
  if (n === 0) {
    return {
      ...base,
      meanNllBits: null, nllBitsCi95: null,
      meanBitsSaved: null, bitsSavedCi95: null,
      effectiveRadiusMeters: null, effectiveRadiusCi95Meters: null,
      coverage50: null, coverage50Ci95: null,
      medianRadius50Meters: null,
    };
  }
  const nlls = answers.map((a) => a.nllBits ?? INVALID_NLL_BITS);
  const meanNllBits = nlls.reduce((s, x) => s + x, 0) / n;
  const nllBitsCi95 = meanCi95(nlls)!;
  const meanBitsSaved = US_BASELINE_NLL_BITS - meanNllBits;
  const bitsSavedCi95: [number, number] = [US_BASELINE_NLL_BITS - nllBitsCi95[1], US_BASELINE_NLL_BITS - nllBitsCi95[0]];
  const effRadius = effectiveRadiusMeters(meanNllBits);
  const effectiveRadiusCi95Meters: [number, number] = [effectiveRadiusMeters(nllBitsCi95[0]), effectiveRadiusMeters(nllBitsCi95[1])];

  const valid = answers.filter((a) => a.errorMeters !== null && typeof a.radius50Meters === "number");
  const hits50 = valid.filter((a) => a.errorMeters! <= Math.max(a.radius50Meters!, MIN_RADIUS_50_METERS)).length;
  const radii = valid.map((a) => a.radius50Meters!).sort((a, b) => a - b);
  return {
    ...base,
    meanNllBits,
    nllBitsCi95,
    meanBitsSaved,
    bitsSavedCi95,
    effectiveRadiusMeters: effRadius,
    effectiveRadiusCi95Meters,
    coverage50: valid.length ? hits50 / valid.length : null,
    coverage50Ci95: valid.length ? wilsonInterval(hits50, valid.length) : null,
    medianRadius50Meters: radii.length ? radii[Math.floor((radii.length - 1) / 2)] : null,
  };
}

export function summarizeByState(
  places: Place[],
  answers: Map<string, Parameters<typeof summarize>[0][number]>,
): Record<string, Summary> {
  const groups = new Map<string, Parameters<typeof summarize>[0][number][]>();
  for (const p of places) {
    const a = answers.get(p.id);
    if (a) groups.set(p.state_code, [...(groups.get(p.state_code) ?? []), a]);
  }
  return Object.fromEntries([...groups].map(([state, list]) => [state, summarize(list)]));
}
