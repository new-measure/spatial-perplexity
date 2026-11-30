import "dotenv/config";
import { readFileSync, renameSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { THINKING_LEVELS, type ThinkingLevel } from "./pi-runner.js";
import { loadPlaces } from "./places.js";
import { promptSha256 } from "./prompt.js";
import { leaderboardMarkdown, loadRuns } from "./report.js";
import { buildRunFile, scoreAnswer, type Answer, type RunFile } from "./results.js";
import { progressLine, runModel } from "./run.js";

const USAGE = `Usage:
  npm run validate
  npm run run-model -- results/<name>.json --model <provider>/<model-id>
                       [--thinking high] [--fixed-thinking] [--openrouter-only <host>]
                       [--concurrency 20] [--limit N]
  npm run score -- results/<name>.json ... [--write]
  npm run report [-- --output LEADERBOARD.md]

Providers: openai, anthropic, google, openrouter, deepseek, sarvam (OPENAI_API_KEY, GEMINI_API_KEY, ...), amazon-bedrock (AWS_PROFILE / AWS_BEARER_TOKEN_BEDROCK / AWS_ACCESS_KEY_ID + AWS_SECRET_ACCESS_KEY, optional AWS_REGION).
Thinking: ${THINKING_LEVELS.join(", ")}.`;

function takeFlag(args: string[], name: string): string | undefined {
  const i = args.indexOf(name);
  if (i < 0) return undefined;
  const value = args.splice(i, 2)[1];
  if (value === undefined) throw new Error(`${name} requires a value`);
  return value;
}

function takeSwitch(args: string[], name: string): boolean {
  const i = args.indexOf(name);
  if (i >= 0) args.splice(i, 1);
  return i >= 0;
}

async function main(): Promise<void> {
  const [command, ...args] = process.argv.slice(2);
  const { places, sha256 } = loadPlaces();
  const promptHash = promptSha256(places);

  if (command === "validate") {
    console.log(`OK: ${places.length} places, ${new Set(places.map((p) => p.state_code)).size} states`);
    console.log(`datasetSha256 ${sha256}`);
    console.log(`promptSha256  ${promptHash}`);
    return;
  }

  if (command === "run") {
    const modelArg = takeFlag(args, "--model");
    const thinking = (takeFlag(args, "--thinking") ?? "high") as ThinkingLevel;
    const concurrency = Number(takeFlag(args, "--concurrency") ?? "20");
    const limitArg = takeFlag(args, "--limit");
    const fixedThinking = takeSwitch(args, "--fixed-thinking");
    const openrouterOnly = takeFlag(args, "--openrouter-only");
    const [output, ...extra] = args;
    if (!output?.endsWith(".json") || extra.length || !modelArg?.includes("/")) throw new Error(USAGE);
    // Split at the first "/" only: OpenRouter ids contain their own slash (openrouter/deepseek/...).
    const slash = modelArg.indexOf("/");
    if (!THINKING_LEVELS.includes(thinking)) throw new Error(`--thinking must be one of ${THINKING_LEVELS.join(", ")}`);
    if (!Number.isInteger(concurrency) || concurrency < 1 || concurrency > 100) throw new Error("--concurrency must be 1–100");
    const limit = limitArg === undefined ? undefined : Number(limitArg);
    if (limit !== undefined && (!Number.isInteger(limit) || limit < 1)) throw new Error("--limit must be a positive integer");
    const run = await runModel({
      places,
      datasetSha256: sha256,
      promptSha256: promptHash,
      outputPath: resolve(output),
      provider: modelArg.slice(0, slash),
      modelId: modelArg.slice(slash + 1),
      thinkingLevel: thinking,
      fixedThinking,
      openrouterOnly,
      concurrency,
      limit,
    });
    console.log(`${run.status}: ${run.completed}/${run.expectedTotal} attempted; over attempted places ${progressLine(run)}; ` +
      `cost $${run.usage.costUsd.toFixed(2)} over ${run.usage.callsWithUsage} calls`);
    return;
  }

  if (command === "score") {
    const write = takeSwitch(args, "--write");
    if (!args.length) throw new Error(USAGE);
    const byId = new Map(places.map((p) => [p.id, p]));
    for (const path of args) {
      const run = JSON.parse(readFileSync(path, "utf8")) as RunFile;
      if (run.datasetSha256 !== sha256 || run.promptSha256 !== promptHash) {
        console.warn(`${path}: WARNING dataset or prompt hash differs from this repo`);
      }
      const answers = new Map<string, Answer>();
      let changed = 0;
      for (const a of run.results) {
        const place = byId.get(a.id);
        if (!place) throw new Error(`${path}: unknown place id ${a.id}`);
        const rescored: Answer = { ...a, ...scoreAnswer(place, a.predictionRaw) };
        if (JSON.stringify(rescored.predicted) !== JSON.stringify(a.predicted) || rescored.errorMeters !== a.errorMeters ||
            rescored.radius50Meters !== a.radius50Meters || rescored.nllBits !== a.nllBits ||
            rescored.bitsSaved !== a.bitsSaved || rescored.inRadius50 !== a.inRadius50) changed++;
        answers.set(a.id, rescored);
      }
      const rebuilt = buildRunFile({
        places, answers, model: run.model, harness: run.harness, concurrency: run.concurrency,
        datasetSha256: run.datasetSha256, promptSha256: run.promptSha256, createdAt: run.createdAt, status: run.status,
      });
      const before = JSON.stringify(run.summary), after = JSON.stringify(rebuilt.summary);
      console.log(`${path}: ${changed} answers changed, summary ${before === after ? "unchanged" : "CHANGED"}; ${progressLine(rebuilt)}`);
      if (write && (changed || before !== after)) {
        writeFileSync(`${path}.tmp`, JSON.stringify({ ...rebuilt, updatedAt: run.updatedAt, status: run.status }, null, 2) + "\n");
        renameSync(`${path}.tmp`, path);
      }
    }
    return;
  }

  if (command === "report") {
    const output = takeFlag(args, "--output") ?? "LEADERBOARD.md";
    const { runs, skipped } = loadRuns(resolve("results"), sha256, promptHash);
    for (const s of skipped) console.warn(`skipped ${s}`);
    writeFileSync(output, leaderboardMarkdown(runs));
    console.log(`Wrote ${output}: ${runs.length} models`);
    return;
  }

  throw new Error(USAGE);
}

main().catch((error) => {
  console.error(error instanceof Error ? error.message : error);
  process.exitCode = 1;
});
