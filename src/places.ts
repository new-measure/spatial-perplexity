import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

/** One benchmark item. Coordinates are the reference answer and are never shown to the model. */
export interface Place {
  id: string;
  google_place_id: string;
  name: string;
  address: string;
  city: string;
  state: string;
  state_code: string;
  latitude: number;
  longitude: number;
}

export const PLACES_PATH = fileURLToPath(new URL("../data/places.jsonl", import.meta.url));
export const EXPECTED_PLACES = 1_000;
export const EXPECTED_STATES = 50;
export const PLACES_PER_STATE = 20;

export interface LoadedPlaces {
  places: Place[];
  /** SHA-256 of the places.jsonl file bytes. */
  sha256: string;
}

export function loadPlaces(path = PLACES_PATH): LoadedPlaces {
  const text = readFileSync(path, "utf8");
  const places = text.split("\n").filter((line) => line.trim()).map((line, i) => {
    try {
      return JSON.parse(line) as Place;
    } catch {
      throw new Error(`${path}: line ${i + 1} is not valid JSON`);
    }
  });
  const problems = validatePlaces(places);
  if (problems.length) throw new Error(`${path} failed validation:\n- ${problems.slice(0, 20).join("\n- ")}`);
  return { places, sha256: createHash("sha256").update(text).digest("hex") };
}

/** Returns a list of problems; empty when the dataset is intact. */
export function validatePlaces(places: Place[]): string[] {
  const problems: string[] = [];
  if (places.length !== EXPECTED_PLACES) problems.push(`expected ${EXPECTED_PLACES} places, found ${places.length}`);
  const ids = new Set<string>(), googleIds = new Set<string>(), perState = new Map<string, number>();
  for (const p of places) {
    const where = p.id ?? "(missing id)";
    for (const key of ["id", "google_place_id", "name", "address", "city", "state", "state_code"] as const) {
      if (typeof p[key] !== "string" || !p[key].trim()) problems.push(`${where}: missing ${key}`);
    }
    if (!Number.isFinite(p.latitude) || Math.abs(p.latitude) > 90) problems.push(`${where}: invalid latitude`);
    if (!Number.isFinite(p.longitude) || Math.abs(p.longitude) > 180) problems.push(`${where}: invalid longitude`);
    if (!/^\d/.test(p.address ?? "")) problems.push(`${where}: address has no street number`);
    if (ids.has(p.id)) problems.push(`${where}: duplicate id`);
    if (googleIds.has(p.google_place_id)) problems.push(`${where}: duplicate google_place_id`);
    ids.add(p.id);
    googleIds.add(p.google_place_id);
    perState.set(p.state_code, (perState.get(p.state_code) ?? 0) + 1);
  }
  if (perState.size !== EXPECTED_STATES) problems.push(`expected ${EXPECTED_STATES} states, found ${perState.size}`);
  for (const [state, n] of perState) if (n !== PLACES_PER_STATE) problems.push(`${state}: ${n} places, expected ${PLACES_PER_STATE}`);
  return problems;
}
