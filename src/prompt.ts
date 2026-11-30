import { createHash } from "node:crypto";
import type { Place } from "./places.js";

/**
 * System prompt for the benchmark. Prompt text is frozen: any change alters promptSha256
 * and makes new runs incomparable with published results. The test suite pins this hash.
 */
export const SYSTEM_PROMPT = `You locate real places from memory and estimate your uncertainty.
You have no tools and cannot access maps or the internet.
Return exactly one JSON object with only the keys "latitude", "longitude" (decimal degrees, WGS84), and "radius_50_meters" (a positive number in metres: the radius around your coordinates that you think has a 50% chance of containing the place).
Both location accuracy and radius calibration are scored by log-likelihood, so give your honest best estimate and honest uncertainty. Do not include markdown, explanations, or additional fields.`;

/** Removes Open Location Codes (Plus Codes), which would encode the answer. */
export function stripPlusCodes(text: string): string {
  return text.replace(/\b[23456789CFGHJMPQRVWX0]{2,8}\+[23456789CFGHJMPQRVWX]{2,7}\b/gi, "")
    .replace(/\s+/g, " ").replace(/(?:\s*,\s*)+/g, ", ").replace(/^[,\s]+|[,\s]+$/g, "");
}

/** User prompt for one place, sent in a fresh session. */
export function buildPrompt(place: Pick<Place, "name" | "address" | "state">): string {
  return `Place: ${stripPlusCodes(place.name)}
Address: ${stripPlusCodes(place.address)}
State: ${place.state}
Country: United States

Give the latitude and longitude of this place and your 50% confidence radius in metres.
Return a JSON object containing only "latitude", "longitude" (in decimal degrees), and "radius_50_meters" (in metres).`;
}

/** SHA-256 over the system prompt and every user prompt, in dataset order. */
export function promptSha256(places: Place[]): string {
  return createHash("sha256").update(JSON.stringify([SYSTEM_PROMPT, places.map((p) => buildPrompt(p))])).digest("hex");
}
