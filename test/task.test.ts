import assert from "node:assert/strict";
import { test } from "node:test";
import { parsePrediction } from "../src/parse.js";
import { isBedrockAdaptiveClaudeModel, resolveBedrockFallbackModel, rewriteBedrockFixedThinkingPayload } from "../src/pi-runner.js";
import { loadPlaces, validatePlaces, type Place } from "../src/places.js";
import { buildPrompt, promptSha256, stripPlusCodes, SYSTEM_PROMPT } from "../src/prompt.js";
import { leaderboardMarkdown } from "../src/report.js";
import { buildRunFile, needsRetry, scoreAnswer, type Answer } from "../src/results.js";
import { BLOCKED, hasBedrockCredentials, SUPPORTED_PROVIDERS } from "../src/run.js";
import {
  effectiveRadiusMeters, haversineMeters, INVALID_NLL_BITS, MIN_RADIUS_50_METERS,
  studentT2NllBits, summarize, US_BASELINE_NLL_BITS, wilsonInterval,
} from "../src/score.js";

const place: Place = {
  id: "WY-99", google_place_id: "x", name: "Wyoming's Rib & Chop House - Cheyenne", address: "400 W Lincolnway, Cheyenne, WY 82001, USA",
  city: "Cheyenne", state: "Wyoming", state_code: "WY", latitude: 41.1319583, longitude: -104.8178806,
};

/** Frozen: published results were produced with exactly these prompts. Changing it invalidates them. */
const PROMPT_SHA256 = "b8b4a6a8a95d73b8671cd951e63eb58af9e4ea2d74047179a9c9e181feeb5c84";

test("dataset loads and validates", () => {
  const { places } = loadPlaces();
  assert.equal(places.length, 1_000);
  assert.deepEqual(validatePlaces(places), []);
});

test("prompts are byte-identical to those used for the published results", () => {
  assert.equal(promptSha256(loadPlaces().places), PROMPT_SHA256);
});

test("prompt text asks for coordinates and radius_50_meters", () => {
  assert.equal(
    buildPrompt(place),
    "Place: Wyoming's Rib & Chop House - Cheyenne\nAddress: 400 W Lincolnway, Cheyenne, WY 82001, USA\n" +
      "State: Wyoming\nCountry: United States\n\n" +
      "Give the latitude and longitude of this place and your 50% confidence radius in metres.\n" +
      'Return a JSON object containing only "latitude", "longitude" (in decimal degrees), and "radius_50_meters" (in metres).',
  );
  assert.ok(SYSTEM_PROMPT.includes('"radius_50_meters"'));
});

test("plus codes are stripped", () => {
  assert.equal(stripPlusCodes("Q5MG+7H Some Park, Cheyenne, WY"), "Some Park, Cheyenne, WY");
});

test("validation catches broken rows", () => {
  const { places } = loadPlaces();
  const broken = places.map((p, i) => i === 0 ? { ...p, address: "Main St", latitude: 200 } : i === 1 ? { ...p, id: places[2].id } : p);
  const problems = validatePlaces(broken);
  assert.ok(problems.some((p) => p.includes("street number")));
  assert.ok(problems.some((p) => p.includes("invalid latitude")));
  assert.ok(problems.some((p) => p.includes("duplicate id")));
});

test("parses coordinates and positive radius_50_meters, last object wins", () => {
  assert.deepEqual(
    parsePrediction('{"latitude": 41.13, "longitude": -104.82, "radius_50_meters": 250}'),
    { latitude: 41.13, longitude: -104.82, radius50Meters: 250 },
  );
  assert.deepEqual(
    parsePrediction('```json\n{"latitude":"41.1","longitude":"-104.8","radius_50_meters":"150.5"}\n```'),
    { latitude: 41.1, longitude: -104.8, radius50Meters: 150.5 },
  );
  // Self-correction replaces first object
  assert.deepEqual(
    parsePrediction('{"latitude": 41.1, "longitude": 104.8, "radius_50_meters": 500}\nFix:\n{"latitude": 41.1, "longitude": -104.8, "radius_50_meters": 200}'),
    { latitude: 41.1, longitude: -104.8, radius50Meters: 200 },
  );
  assert.deepEqual(
    parsePrediction('{"latitude": 34.8, -92.4}\nWait\n{"latitude": 34.8, "longitude": -92.4, "radius_50_meters": 100}'),
    { latitude: 34.8, longitude: -92.4, radius50Meters: 100 },
  );
  // Rejects invalid coordinates or missing/non-positive/null/empty/boolean radius
  assert.equal(parsePrediction('{"latitude": 141, "longitude": 0, "radius_50_meters": 100}'), null);
  assert.equal(parsePrediction('{"lat": 41, "lon": -104, "radius_50_meters": 100}'), null);
  assert.equal(parsePrediction('{"latitude": 41.1, "longitude": -104.8}'), null);
  assert.equal(parsePrediction('{"latitude": 41.1, "longitude": -104.8, "radius_50_meters": 0}'), null);
  assert.equal(parsePrediction('{"latitude": 41.1, "longitude": -104.8, "radius_50_meters": -50}'), null);
  assert.equal(parsePrediction('{"latitude": 41.1, "longitude": -104.8, "radius_50_meters": null}'), null);
  assert.equal(parsePrediction('{"latitude": 41.1, "longitude": -104.8, "radius_50_meters": ""}'), null);
  assert.equal(parsePrediction('{"latitude": 41.1, "longitude": -104.8, "radius_50_meters": true}'), null);
  assert.equal(parsePrediction("no idea"), null);
});

test("haversine matches a known distance", () => {
  assert.ok(Math.abs(haversineMeters({ latitude: 0, longitude: 0 }, { latitude: 0, longitude: 1 }) - 111_195) < 50);
  assert.equal(scoreAnswer(place, `{"latitude": ${place.latitude}, "longitude": ${place.longitude}, "radius_50_meters": 100}`).errorMeters, 0);
});

test("Student-t (df=2) spatial NLL and effective radius identities", () => {
  // Single-place identity: Reff = r + d^2 / r
  const r = 200, d = 150;
  const nll = studentT2NllBits(d, r);
  assert.ok(Math.abs(effectiveRadiusMeters(nll) - (r + (d * d) / r)) < 1e-6);

  // Floor at MIN_RADIUS_50_METERS (25 m)
  assert.equal(studentT2NllBits(10, 1), studentT2NllBits(10, MIN_RADIUS_50_METERS));

  // Honesty beats both overconfidence and over-hedging on a 2 km miss
  const honest = studentT2NllBits(2_000, 2_000);
  const overconfident = studentT2NllBits(2_000, 100);
  const overhedged = studentT2NllBits(2_000, 20_000);
  assert.ok(honest < overconfident);
  assert.ok(honest < overhedged);
  assert.ok(Math.abs(effectiveRadiusMeters(honest) - 4_000) < 1e-6);
  assert.ok(Math.abs(effectiveRadiusMeters(overconfident) - 40_100) < 1e-6);
});

test("wilson interval", () => {
  const [lo, hi] = wilsonInterval(500, 1_000);
  assert.ok(Math.abs(lo - 0.469) < 0.001 && Math.abs(hi - 0.531) < 0.001);
  assert.deepEqual(wilsonInterval(0, 0), [0, 1]);
});

test("summary, retry rules, run files and leaderboard", () => {
  const { places } = loadPlaces();
  const four = places.slice(0, 4), model = { provider: "p", id: "m-test", thinkingLevel: "high" as const };
  const exact = (p: (typeof places)[number], r: number) =>
    `{"latitude":${p.latitude},"longitude":${p.longitude},"radius_50_meters":${r}}`;

  // Retry rules: missing, invalid, or error are retried; valid answers are not
  const a = (over: Partial<Answer>): Answer => ({
    id: "x", predictionRaw: "", predicted: null, errorMeters: null,
    radius50Meters: null, nllBits: null, bitsSaved: null, inRadius50: null,
    ...over,
  });
  assert.equal(needsRetry(undefined), true);
  assert.equal(needsRetry(a({ predicted: { latitude: 1, longitude: 1 }, radius50Meters: null })), true);
  assert.equal(needsRetry(a({ predicted: { latitude: 1, longitude: 1 }, radius50Meters: 200, error: "timeout" })), true);
  assert.equal(needsRetry(a({ predicted: { latitude: 1, longitude: 1 }, radius50Meters: 200 })), false);

  // Summary handles invalid answers via INVALID_NLL_BITS, lower median, and coverage50 (with 25 m floor)
  const s = summarize([
    { errorMeters: 100, radius50Meters: 200, nllBits: studentT2NllBits(100, 200) },
    { errorMeters: 500, radius50Meters: 200, nllBits: studentT2NllBits(500, 200) },
    { errorMeters: null, radius50Meters: null, nllBits: null },
  ]);
  assert.equal(s.places, 3);
  assert.equal(s.invalid, 1);
  assert.equal(s.medianErrorMeters, 100);
  assert.equal(s.within250m, 1 / 3);
  assert.equal(s.coverage50, 0.5);
  assert.equal(s.medianRadius50Meters, 200);
  const expectedMeanNll = (studentT2NllBits(100, 200) + studentT2NllBits(500, 200) + INVALID_NLL_BITS) / 3;
  assert.ok(Math.abs(s.meanNllBits! - expectedMeanNll) < 1e-9);
  assert.ok(Math.abs(s.meanBitsSaved! - (US_BASELINE_NLL_BITS - expectedMeanNll)) < 1e-9);
  assert.equal(summarize([]).meanNllBits, null);
  assert.equal(summarize([]).medianErrorMeters, null);

  // 25 m floor applies to both inRadius50 and coverage50 when radius50Meters < 25 m
  const flooredSummary = summarize([
    { errorMeters: 18, radius50Meters: 10, nllBits: studentT2NllBits(18, 10) },
    { errorMeters: 30, radius50Meters: 10, nllBits: studentT2NllBits(30, 10) },
  ]);
  assert.equal(flooredSummary.coverage50, 0.5);
  // ~18 m north of place (0.00016 deg latitude ≈ 17.8 m) with radius_50_meters = 10 m counts as inRadius50 under 25 m floor
  const scoredFloored = scoreAnswer(
    place,
    `{"latitude":${place.latitude + 0.00016},"longitude":${place.longitude},"radius_50_meters":10}`,
  );
  assert.ok(scoredFloored.errorMeters! > 10 && scoredFloored.errorMeters! <= MIN_RADIUS_50_METERS);
  assert.equal(scoredFloored.inRadius50, true);

  // Run file keeps dataset order and counts pending
  const partialAnswers = new Map<string, Answer>();
  for (const p of [places[2], places[0]]) {
    const raw = exact(p, 100);
    partialAnswers.set(p.id, { id: p.id, predictionRaw: raw, ...scoreAnswer(p, raw) });
  }
  const partialRun = buildRunFile({
    places, answers: partialAnswers, model, harness: "h", concurrency: 1,
    datasetSha256: "d", promptSha256: "p", createdAt: "t", status: "s",
  });
  assert.deepEqual(partialRun.results.map((r) => r.id), [places[0].id, places[2].id]);
  assert.equal(partialRun.pending, 998);
  assert.equal(partialRun.complete, false);

  // End-to-end buildRunFile + leaderboardMarkdown
  const fullAnswers = new Map<string, Answer>(four.map((p) => {
    const raw = exact(p, 100);
    return [p.id, { id: p.id, predictionRaw: raw, ...scoreAnswer(p, raw) }];
  }));
  const run = buildRunFile({
    places: four, answers: fullAnswers, model, harness: "h", concurrency: 1,
    datasetSha256: "d", promptSha256: "p", createdAt: "t", status: "complete",
  });
  assert.equal(run.complete, true);
  assert.equal(run.summary.coverage50, 1);
  assert.ok(Math.abs(run.summary.effectiveRadiusMeters! - 100) < 1e-6);

  const md = leaderboardMarkdown([run]);
  assert.ok(md.includes("# Leaderboard"));
  assert.ok(md.includes("| 1 | m-test | high |"));
  assert.ok(md.includes("**100 m**"));
  assert.ok(leaderboardMarkdown([]).includes("_No runs yet._"));
});

test("amazon-bedrock credential detection and blocked error matching", () => {
  assert.ok(SUPPORTED_PROVIDERS.includes("amazon-bedrock"));
  assert.equal(hasBedrockCredentials({}), false);
  assert.equal(hasBedrockCredentials({ AWS_ACCESS_KEY_ID: "AKIA..." }), false);
  assert.equal(hasBedrockCredentials({ AWS_PROFILE: "default" }), true);
  assert.equal(hasBedrockCredentials({ AWS_BEARER_TOKEN_BEDROCK: "tok" }), true);
  assert.equal(hasBedrockCredentials({ AWS_ACCESS_KEY_ID: "AKIA...", AWS_SECRET_ACCESS_KEY: "sec" }), true);
  assert.ok(BLOCKED.test("ThrottlingException: Too many tokens"));
  assert.ok(BLOCKED.test("AccessDeniedException: model not available"));
  assert.ok(BLOCKED.test("ExpiredTokenException: The security token included in the request is expired"));
  assert.ok(BLOCKED.test("Your session has expired. Please reauthenticate."));
  assert.ok(BLOCKED.test("data retention mode 'default' is not available for this model"));
});

test("bedrock fixed-thinking detection and payload rewrite", () => {
  assert.equal(isBedrockAdaptiveClaudeModel({ provider: "amazon-bedrock", id: "global.anthropic.claude-opus-5-5", name: "Claude Opus 5.5 (Global)" }), true);
  assert.equal(isBedrockAdaptiveClaudeModel({ provider: "amazon-bedrock", id: "global.openai.gpt-6.2-astra", name: "GPT-6.2 Astra" }), false);
  assert.equal(isBedrockAdaptiveClaudeModel({ provider: "amazon-bedrock", id: "anthropic.claude-opus-4-5-20251101-v1:0", name: "Claude Opus 4.5" }), false);
  assert.equal(isBedrockAdaptiveClaudeModel({ provider: "anthropic", id: "claude-opus-5-5" }), false);

  const adaptivePayload = {
    modelId: "global.anthropic.claude-opus-5-5",
    inferenceConfig: { maxTokens: 128000 },
    additionalModelRequestFields: {
      thinking: { type: "adaptive", display: "summarized", block_binding: { prefix_mismatch_behavior: "drop_block" } },
      output_config: { effort: "high" },
      anthropic_beta: ["thinking-binding-controls-2026-08-01"],
    },
  };
  assert.deepEqual(rewriteBedrockFixedThinkingPayload(adaptivePayload, "high"), {
    modelId: "global.anthropic.claude-opus-5-5",
    inferenceConfig: { maxTokens: 128000 },
    additionalModelRequestFields: {
      thinking: { type: "enabled", budget_tokens: 16384, display: "summarized" },
    },
  });
  assert.deepEqual(rewriteBedrockFixedThinkingPayload(adaptivePayload, "low"), {
    modelId: "global.anthropic.claude-opus-5-5",
    inferenceConfig: { maxTokens: 128000 },
    additionalModelRequestFields: {
      thinking: { type: "enabled", budget_tokens: 2048, display: "summarized" },
    },
  });
});

test("bedrock fallback resolves cross-region prefixes and gpt-6.3-astra alias", () => {
  const catalog = new Map([
    ["openai.gpt-6.2-astra", { id: "openai.gpt-6.2-astra", name: "GPT-6.2 Astra", cost: { input: 8.8, output: 44, cacheRead: 0.44, cacheWrite: 11 } }],
    ["global.openai.gpt-6.2-astra", { id: "global.openai.gpt-6.2-astra", name: "GPT-6.2 Astra (Global)", cost: { input: 8, output: 40, cacheRead: 0.4, cacheWrite: 10 } }],
  ]);
  const lookup = (id: string) => catalog.get(id);

  assert.deepEqual(resolveBedrockFallbackModel("global.openai.gpt-6.3-astra", lookup), {
    id: "global.openai.gpt-6.3-astra",
    name: "GPT-6.3 Astra (Global)",
    cost: { input: 8, output: 40, cacheRead: 0.4, cacheWrite: 10 },
  });
  assert.deepEqual(resolveBedrockFallbackModel("openai.gpt-6.3-astra", lookup), {
    id: "openai.gpt-6.3-astra",
    name: "GPT-6.3 Astra",
    cost: { input: 8.8, output: 44, cacheRead: 0.44, cacheWrite: 11 },
  });
  assert.deepEqual(resolveBedrockFallbackModel("us.openai.gpt-6.3-astra", lookup), {
    id: "us.openai.gpt-6.3-astra",
    name: "GPT-6.3 Astra (US)",
    cost: { input: 8.8, output: 44, cacheRead: 0.44, cacheWrite: 11 },
  });
  assert.equal(resolveBedrockFallbackModel("openai.unknown-model", lookup), undefined);
});
