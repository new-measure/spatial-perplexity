export interface Coordinates {
  latitude: number;
  longitude: number;
}

export interface Prediction extends Coordinates {
  radius50Meters: number;
}

/** Parser version; bump if the reply parsing rules change. */
export const PARSER_VERSION = "last-valid-radius50-v1";

/** The flat {...} objects in a reply, parsed, last first. Objects that are not valid JSON are skipped. */
function objectsLastFirst(text: string): Record<string, unknown>[] {
  const out: Record<string, unknown>[] = [];
  for (const raw of (text.match(/\{[^{}]*\}/g) ?? []).reverse()) {
    try {
      const value = JSON.parse(raw);
      if (value && typeof value === "object" && !Array.isArray(value)) out.push(value as Record<string, unknown>);
    } catch {
      continue;
    }
  }
  return out;
}

function asCoordinates(value: Record<string, unknown>): Coordinates | null {
  if (typeof value.latitude === "boolean" || typeof value.longitude === "boolean") return null;
  if (value.latitude === null || value.longitude === null || value.latitude === "" || value.longitude === "") return null;
  const latitude = Number(value.latitude), longitude = Number(value.longitude);
  if (!Number.isFinite(latitude) || !Number.isFinite(longitude) || Math.abs(latitude) > 90 || Math.abs(longitude) > 180) return null;
  return { latitude, longitude };
}

function asPrediction(value: Record<string, unknown>): Prediction | null {
  const c = asCoordinates(value);
  if (!c) return null;
  const raw = value.radius_50_meters;
  if (typeof raw === "boolean" || raw === null || raw === undefined || (typeof raw === "string" && !raw.trim())) return null;
  const radius50Meters = Number(raw);
  if (!Number.isFinite(radius50Meters) || radius50Meters <= 0) return null;
  return { ...c, radius50Meters };
}

/**
 * Every flat {...} object in the reply is tried from last to first; the last one with valid
 * "latitude", "longitude", and a positive finite "radius_50_meters" counts. This handles a
 * reply that gives an answer, then a correction. Numeric strings are accepted; null, empty,
 * boolean, non-positive, and out-of-range values are not.
 */
export function parsePrediction(text: string): Prediction | null {
  for (const value of objectsLastFirst(text)) {
    const p = asPrediction(value);
    if (p) return p;
  }
  return null;
}
