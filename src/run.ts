import { mkdir, open, readFile, rename, rm, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { createPredictor, type ThinkingLevel } from "./pi-runner.js";
import type { Place } from "./places.js";
import { buildPrompt, SYSTEM_PROMPT } from "./prompt.js";
import { HEADLINE, HEADLINE_LABEL } from "./score.js";
import { buildRunFile, needsRetry, scoreAnswer, type Answer, type ModelInfo, type RunFile } from "./results.js";

/** Provider -> environment variable holding its API key. No other credential source is used. */
export const KEY_ENV: Record<string, string> = {
  openai: "OPENAI_API_KEY",
  anthropic: "ANTHROPIC_API_KEY",
  google: "GEMINI_API_KEY",
  openrouter: "OPENROUTER_API_KEY",
  deepseek: "DEEPSEEK_API_KEY",
  sarvam: "SARVAM_API_KEY",
};
/** Providers authenticated via ambient environment credentials instead of a single API-key env var. */
export const AMBIENT_PROVIDERS = new Set(["amazon-bedrock"]);
export const SUPPORTED_PROVIDERS = [...Object.keys(KEY_ENV), ...AMBIENT_PROVIDERS];
/** Errors that mean "stop and resume later" rather than "record an invalid answer". */
export const BLOCKED = /usage_limit_reached|usage limit|quota|rate.?limit|too many requests|429|401|403|invalid.?api.?key|billing|throttl|access.?denied|expired.?token|unrecognized.?client|invalid.?security.?token|data retention mode|session has expired|reauthenticate/i;
export const HARNESS = "@earendil-works/pi-coding-agent 1.6.0, fresh in-memory session per place, no tools";

/** True when any AWS credential source supported by Pi's amazon-bedrock provider is set in env. */
export function hasBedrockCredentials(env: NodeJS.ProcessEnv = process.env): boolean {
  return Boolean(
    env.AWS_BEARER_TOKEN_BEDROCK ||
    env.AWS_PROFILE ||
    (env.AWS_ACCESS_KEY_ID && env.AWS_SECRET_ACCESS_KEY) ||
    env.AWS_CONTAINER_CREDENTIALS_RELATIVE_URI ||
    env.AWS_CONTAINER_CREDENTIALS_FULL_URI ||
    env.AWS_WEB_IDENTITY_TOKEN_FILE,
  );
}

export async function runModel(options: {
  places: Place[];
  datasetSha256: string;
  promptSha256: string;
  outputPath: string;
  provider: string;
  modelId: string;
  thinkingLevel: ThinkingLevel;
  fixedThinking?: boolean;
  openrouterOnly?: string;
  concurrency: number;
  /** Only attempt the first N places (dataset order). The file stays incomplete. */
  limit?: number;
}): Promise<RunFile> {
  const { places, outputPath } = options;
  let apiKey: string | undefined;
  if (AMBIENT_PROVIDERS.has(options.provider)) {
    if (!hasBedrockCredentials()) {
      throw new Error("Set AWS_PROFILE, AWS_BEARER_TOKEN_BEDROCK, or AWS_ACCESS_KEY_ID + AWS_SECRET_ACCESS_KEY (and optionally AWS_REGION) in the environment or .env");
    }
  } else {
    const keyEnv = KEY_ENV[options.provider];
    if (!keyEnv) throw new Error(`Unsupported provider "${options.provider}"; use one of ${SUPPORTED_PROVIDERS.join(", ")}`);
    apiKey = process.env[keyEnv];
    if (!apiKey) throw new Error(`Set ${keyEnv} in the environment or .env`);
  }
  const model: ModelInfo = {
    provider: options.provider,
    id: options.modelId,
    thinkingLevel: options.thinkingLevel,
    ...(options.fixedThinking ? { fixedThinking: true as const } : {}),
    ...(options.openrouterOnly ? { openrouterOnly: options.openrouterOnly } : {}),
  };

  const answers = new Map<string, Answer>();
  let createdAt = new Date().toISOString();
  try {
    const previous = JSON.parse(await readFile(outputPath, "utf8")) as RunFile;
    if (previous.datasetSha256 !== options.datasetSha256 || previous.promptSha256 !== options.promptSha256 ||
        JSON.stringify(previous.model) !== JSON.stringify(model)) {
      throw new Error(`Cannot resume ${outputPath}: dataset, prompts, or model differ. Use a new output path.`);
    }
    createdAt = previous.createdAt;
    for (const a of previous.results) answers.set(a.id, a);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
  }

  await mkdir(dirname(outputPath), { recursive: true });
  const lockPath = `${outputPath}.lock`;
  const lock = await open(lockPath, "wx").catch(() => { throw new Error(`${lockPath} exists: another run is writing this file`); });
  await lock.writeFile(`${process.pid}\n`);
  await lock.close();

  let latest: RunFile | undefined;
  let writing = Promise.resolve();
  const checkpoint = (status: string): Promise<void> => (writing = writing.then(async () => {
    latest = buildRunFile({
      places, answers, model, harness: HARNESS, concurrency: options.concurrency,
      datasetSha256: options.datasetSha256, promptSha256: options.promptSha256, createdAt, status,
    });
    await writeFile(`${outputPath}.tmp`, JSON.stringify(latest, null, 2) + "\n");
    await rename(`${outputPath}.tmp`, outputPath);
  }));

  try {
    const scope = options.limit ? places.slice(0, options.limit) : places;
    const todo = scope.filter((p) => needsRetry(answers.get(p.id)));
    console.log(`${options.provider}/${options.modelId}, thinking=${options.thinkingLevel}${options.fixedThinking ? " (fixed budget)" : ""}${options.openrouterOnly ? `, host=${options.openrouterOnly}` : ""}, concurrency=${options.concurrency}. ` +
      `Kept ${scope.length - todo.length}; pending ${todo.length}${options.limit ? ` (limit ${options.limit})` : ""}.`);
    await checkpoint(todo.length ? "running" : scope.length < places.length ? `partial: first ${scope.length} places done (--limit)` : "complete");
    if (!todo.length) return latest!;

    const predictor = await createPredictor({
      provider: options.provider, modelId: options.modelId, apiKey,
      thinkingLevel: options.thinkingLevel, fixedThinking: options.fixedThinking,
      openrouterOnly: options.openrouterOnly, systemPrompt: SYSTEM_PROMPT, cwd: process.cwd(),
    });
    let next = 0, done = 0, blocked = false;
    async function worker(): Promise<void> {
      while (!blocked) {
        const place = todo[next++];
        if (!place) return;
        let predictionRaw = "", error: string | undefined, usage: Answer["usage"] = null, reasoning: string | null = null;
        try {
          ({ text: predictionRaw, usage, reasoning } = await predictor.predict(buildPrompt(place)));
        } catch (cause) {
          error = cause instanceof Error ? cause.message : String(cause);
        }
        if (error && BLOCKED.test(error)) {
          blocked = true;
          console.error(`BLOCKED: ${error}`);
          return;
        }
        answers.set(place.id, {
          id: place.id,
          predictionRaw,
          ...scoreAnswer(place, predictionRaw),
          usage,
          ...(reasoning ? { reasoning } : {}),
          ...(error ? { error } : {}),
        });
        if (++done % 100 === 0) {
          await checkpoint("running");
          console.log(`PROGRESS ${answers.size}/${places.length}: ${progressLine(latest!)}`);
        }
      }
    }
    await Promise.all(Array.from({ length: Math.min(options.concurrency, todo.length) }, worker));
    const stillPending = scope.filter((p) => needsRetry(answers.get(p.id))).length;
    await checkpoint(blocked ? "paused: provider quota, rate or auth limit; rerun to resume"
      : stillPending ? "finished with invalid or unattempted answers; rerun to retry"
      : scope.length < places.length ? `partial: first ${scope.length} places done (--limit); rerun without --limit to finish` : "complete");
    if (blocked) process.exitCode = 2;
    return latest!;
  } finally {
    await writing;
    await rm(lockPath, { force: true });
  }
}

/** One-line progress summary for a run. */
export function progressLine(run: RunFile): string {
  const pct = (x: number) => `${(x * 100).toFixed(1)}%`;
  const s = run.summary;
  const nll = s.meanNllBits === null ? "–" : `${s.meanNllBits.toFixed(2)} bits/km²`;
  const reff = s.effectiveRadiusMeters === null ? "–" : `${Math.round(s.effectiveRadiusMeters)} m`;
  const cov = s.coverage50 === null ? "–" : pct(s.coverage50);
  return `mean NLL ${nll}, Reff ${reff}, cov50 ${cov}, within ${HEADLINE_LABEL} ${pct(s[HEADLINE])}, invalid ${s.invalid}`;
}
