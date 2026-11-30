import type { CallUsage, ThinkingLevel } from "./pi-runner.js";
import { parsePrediction, PARSER_VERSION, type Coordinates } from "./parse.js";
import type { Place } from "./places.js";
import { SYSTEM_PROMPT } from "./prompt.js";
import {
  haversineMeters, MIN_RADIUS_50_METERS, SCORER_VERSION, studentT2NllBits,
  summarize, summarizeByState, US_BASELINE_NLL_BITS, type Summary,
} from "./score.js";

export const TASK = "spatial-perplexity";
export const TASK_VERSION = 1;

export interface Answer {
  /** Place id from data/places.jsonl. */
  id: string;
  /** The model's final reply, verbatim. Everything else is derived from it. */
  predictionRaw: string;
  predicted: Coordinates | null;
  errorMeters: number | null;
  radius50Meters: number | null;
  nllBits: number | null;
  bitsSaved: number | null;
  inRadius50: boolean | null;
  usage?: CallUsage | null;
  /** Reasoning text returned by the provider, verbatim, when there was any. May be a provider-written summary. */
  reasoning?: string;
  /** Provider/transport error; the place is retried on resume. */
  error?: string;
}

export interface ModelInfo {
  provider: string;
  id: string;
  thinkingLevel: ThinkingLevel;
  /** Present only when the run used --fixed-thinking: thinking on for every call with the level's token budget. */
  fixedThinking?: true;
  /** Present only when an OpenRouter run was pinned to one upstream host with --openrouter-only (no fallbacks). */
  openrouterOnly?: string;
}

export interface UsageTotals {
  callsWithUsage: number;
  inputTokens: number;
  outputTokens: number;
  costUsd: number;
  costUsdPerCall: number | null;
  /** Calls whose provider reported a reasoning-token split, and the reasoning tokens over those calls. */
  callsWithReasoningTokens?: number;
  reasoningTokens?: number;
  /** Calls that returned reasoning text (stored per place as `reasoning`). */
  callsWithReasoningText?: number;
}

export interface RunFile {
  task: typeof TASK;
  taskVersion: number;
  scorer: string;
  createdAt: string;
  updatedAt: string;
  status: string;
  complete: boolean;
  model: ModelInfo;
  harness: string;
  concurrency: number | null;
  datasetSha256: string;
  promptSha256: string;
  parser: string;
  systemPrompt: string;
  expectedTotal: number;
  completed: number;
  /** Places still to attempt: unanswered, invalid, or a provider error. */
  pending: number;
  usage: UsageTotals;
  results: Answer[];
  summary: Summary;
  byState: Record<string, Summary>;
}

/** Parses a raw reply and computes its spatial error and Student-t log-likelihood. */
export function scoreAnswer(
  place: Place,
  predictionRaw: string,
): Pick<Answer, "predicted" | "errorMeters" | "radius50Meters" | "nllBits" | "bitsSaved" | "inRadius50"> {
  const parsed = parsePrediction(predictionRaw);
  if (!parsed) {
    return { predicted: null, errorMeters: null, radius50Meters: null, nllBits: null, bitsSaved: null, inRadius50: null };
  }
  const predicted: Coordinates = { latitude: parsed.latitude, longitude: parsed.longitude };
  const errorMeters = haversineMeters(place, predicted);
  const nllBits = studentT2NllBits(errorMeters, parsed.radius50Meters);
  return {
    predicted,
    errorMeters,
    radius50Meters: parsed.radius50Meters,
    nllBits,
    bitsSaved: US_BASELINE_NLL_BITS - nllBits,
    inRadius50: errorMeters <= Math.max(parsed.radius50Meters, MIN_RADIUS_50_METERS),
  };
}

/** True when the place should be (re)attempted: no answer, an unparseable reply, or a provider error. */
export function needsRetry(answer: Answer | undefined): boolean {
  if (!answer || answer.error) return true;
  return answer.predicted === null || typeof answer.radius50Meters !== "number";
}

export function totalUsage(answers: Answer[]): UsageTotals {
  const tracked = answers.filter((a) => a.usage);
  const sum = (k: "input" | "output" | "costUsd") => tracked.reduce((s, a) => s + a.usage![k], 0);
  const split = tracked.filter((a) => typeof a.usage!.reasoning === "number");
  const traced = answers.filter((a) => a.reasoning).length;
  return {
    callsWithUsage: tracked.length, inputTokens: sum("input"), outputTokens: sum("output"), costUsd: sum("costUsd"),
    costUsdPerCall: tracked.length ? sum("costUsd") / tracked.length : null,
    ...(split.length ? { callsWithReasoningTokens: split.length, reasoningTokens: split.reduce((s, a) => s + a.usage!.reasoning!, 0) } : {}),
    ...(traced ? { callsWithReasoningText: traced } : {}),
  };
}

/** Assembles a run file with answers in dataset order and freshly computed summaries. */
export function buildRunFile(input: {
  places: Place[];
  answers: Map<string, Answer>;
  model: ModelInfo;
  harness: string;
  concurrency: number | null;
  datasetSha256: string;
  promptSha256: string;
  createdAt: string;
  status: string;
}): RunFile {
  const ordered = input.places.flatMap((p) => input.answers.has(p.id) ? [input.answers.get(p.id)!] : []);
  const pending = input.places.filter((p) => needsRetry(input.answers.get(p.id))).length;
  return {
    task: TASK,
    taskVersion: TASK_VERSION,
    scorer: SCORER_VERSION,
    createdAt: input.createdAt,
    updatedAt: new Date().toISOString(),
    status: input.status,
    complete: pending === 0,
    model: input.model,
    harness: input.harness,
    concurrency: input.concurrency,
    datasetSha256: input.datasetSha256,
    promptSha256: input.promptSha256,
    parser: PARSER_VERSION,
    systemPrompt: SYSTEM_PROMPT,
    expectedTotal: input.places.length,
    completed: ordered.length,
    pending,
    usage: totalUsage(ordered),
    results: ordered,
    summary: summarize(ordered),
    byState: summarizeByState(input.places, input.answers),
  };
}
