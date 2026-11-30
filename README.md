# Spatial Perplexity

Can a language model place a real business or landmark on the map from memory — and know how uncertain it is?

The benchmark gives a model, with **no tools and no internet**, the name and full street address of a real US place and
asks for its latitude, longitude, and a 50% confidence radius (`radius_50_meters`). Both spatial accuracy and
uncertainty calibration are scored together using a strictly proper 2D Student-$t$ ($\nu = 2$) spatial log-likelihood.

- **1,000 places**: 20 in the largest city of each of the 50 US states.
- Every place has a street number and at least 200 Google reviews. See [`DATASHEET.md`](DATASHEET.md).
- **Headline metric**: mean negative log-likelihood (**Mean NLL**, bits/km², lower is better) and its equivalent
  **Effective radius** (spatial perplexity, in metres).
- **Research post**: [Spatial Perplexity: Metric to track frontier progress](https://newmeasure.ai/research/spatial-perplexity).
- **Current results**: [`LEADERBOARD.md`](LEADERBOARD.md).

## What the model sees

System prompt:

```
You locate real places from memory and estimate your uncertainty.
You have no tools and cannot access maps or the internet.
Return exactly one JSON object with only the keys "latitude", "longitude" (decimal degrees, WGS84), and "radius_50_meters" (a positive number in metres: the radius around your coordinates that you think has a 50% chance of containing the place).
Both location accuracy and radius calibration are scored by log-likelihood, so give your honest best estimate and honest uncertainty. Do not include markdown, explanations, or additional fields.
```

User prompt (one per place, in a fresh session):

```
Place: Humpy's Great Alaskan Alehouse
Address: 610 W 6th Ave, Anchorage, AK 99501, USA
State: Alaska
Country: United States

Give the latitude and longitude of this place and your 50% confidence radius in metres.
Return a JSON object containing only "latitude", "longitude" (in decimal degrees), and "radius_50_meters" (in metres).
```

The reference coordinates and Google Place ID are never shown. Plus Codes would encode the answer, so they are stripped
from names and addresses (none of the 1,000 addresses currently contains one).

## Scoring

- **Parsing (`last-valid-radius50-v1`).** Every flat `{...}` object in the reply is tried from last to first; the last
  one with numeric (or numeric string) `latitude` in [-90, 90], `longitude` in [-180, 180], and a positive finite
  `radius_50_meters` counts, so a model that corrects itself is scored on its correction. A reply with no such object is
  **invalid** and is retried on resume.
- **Error.** Haversine distance $d$ in metres between the predicted coordinates and the reference (sphere of radius
  6,371 km).
- **Spatial density (`student-t2-v1`).** Each valid answer defines a 2D isotropic Student-$t$ ($\nu = 2$) density
  centered on the predicted coordinates with scale $r = \max(r_{50},\ 25\text{ m})$ (the 25 m floor absorbs Google
  Places building/campus centroid noise):
  $$p(d; r) = \frac{1}{\pi r^2 (1 + d^2 / r^2)^2}, \qquad \text{NLL} = \log_2(\pi r^2) + 2\log_2\!\left(1 + \frac{d^2}{r^2}\right)$$
  where $d$ and $r$ are in kilometres (giving NLL in bits/km²). Exactly 50% of the density's mass lies within radius
  $r$. Invalid replies receive the Earth-surface-area fallback NLL ($\log_2 A_{\text{Earth}}$).
- **Reported, per model:**
  - **Mean NLL (bits/km²)** with 95% normal CI (headline ranking metric, lower is better).
  - **Effective radius** (spatial perplexity): $R_{\text{eff}} = \sqrt{2^{\text{mean NLL}}/\pi}$ in metres — the
    geometric mean of $r_i + d_i^2 / r_i$ across all 1,000 places.
  - **Bits saved**: $\log_2 A_{\text{US}} - \text{mean NLL}$ relative to a uniform prior over the US area
    ($9.83 \times 10^6\text{ km}^2$). Every +2 bits halves $R_{\text{eff}}$.
  - **50% coverage**: share of valid answers with $d \le \max(r_{50},\ 25\text{ m})$ (ideal = 50.0%, with 95% Wilson CI).
  - **Median $r_{50}$**, **median miss** (lower median over valid answers), invalid count, and share within **250 m,
    500 m, 1 km, 2 km** (out of all 1,000 places, with 95% Wilson intervals).
  - Per-state summaries (20 places each) in every result file under `byState`.

## Setup

Requires Node.js 22.19+.

```bash
npm install
cp .env.example .env   # add the key(s) or AWS credentials for the providers you will run
npm test
npm run validate       # checks the dataset and prints its hashes
```

Models are called through the [Pi SDK](https://www.npmjs.com/package/@earendil-works/pi-coding-agent)
(`@earendil-works/pi-coding-agent` 1.6.0). Each place gets a fresh in-memory session with tools disabled and no
extensions, skills, or project instruction files loaded. Credentials are read from the environment at runtime and never
stored.

## Running a model

```bash
# Smoke test on the first 100 places
npm run run-model -- results/my-model-low.json --model openai/gpt-6.2-sol --thinking low --limit 100

# Full 1,000-place run (rerun the same command to resume)
npm run run-model -- results/my-model-low.json --model openai/gpt-6.2-sol --thinking low --concurrency 20
```

| Flag | Meaning |
|---|---|
| `--model provider/id` | `openai`, `anthropic`, `google`, `openrouter`, `deepseek`, `sarvam`, or `amazon-bedrock`, then the model id. OpenRouter ids keep their own slash, e.g. `openrouter/anthropic/claude-opus-4.1`. |
| `--thinking` | `off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` (default `high`). |
| `--fixed-thinking` | Use fixed-budget thinking instead of adaptive thinking on supported Anthropic/Bedrock Claude models. |
| `--openrouter-only` | Pin an OpenRouter run to one upstream host slug, with fallbacks disabled. |
| `--concurrency` | Parallel calls, 1–100 (default 20). |
| `--limit N` | Attempt only the first N places. The file is marked incomplete. |

The runner is resumable and conservative:

- Rerunning with the same output path keeps valid answers and retries invalid or missing ones.
- It refuses to resume if the dataset, prompts, or model settings differ from those in the file.
- A quota, rate-limit, billing, or auth error stops the run (exit code 2) instead of recording misses.
- Results are checkpointed atomically every 100 calls; a `.lock` file prevents two runs writing the same file.

## Results, re-scoring, and the leaderboard

```bash
npm run score -- results/*.json           # re-parse every raw reply and report any change
npm run score -- results/*.json --write   # ...and save the re-scored file
npm run report                            # regenerate LEADERBOARD.md from complete runs in results/
```

Each result file stores, per place, the model's **verbatim reply** (`predictionRaw`), the parsed coordinates and
`radius_50_meters`, the error in metres, the Student-$t$ NLL, bits saved, 50% coverage flag, and provider-reported token
usage and cost. Everything except the reply is derived, so any result can be re-scored offline. Runs also store, per
place, the reasoning text the provider returned (`reasoning`; some providers return a summary and some return none) and
the reasoning-token count where reported (`usage.reasoning`, a subset of `usage.output`). Neither affects scoring. Files
also record `datasetSha256` (of `data/places.jsonl`), `promptSha256` (of the system prompt and all 1,000 user prompts),
the parser and scorer versions, and the model settings. `npm run report` only includes complete runs whose hashes match
the current dataset and prompts.

## Repository layout

```
data/places.jsonl   the 1,000 places with reference coordinates
src/places.ts       dataset loader and validator
src/prompt.ts       system and user prompts (frozen; the tests pin their hash)
src/parse.ts        reply parser (last valid JSON object with coordinates and radius_50_meters)
src/score.ts        haversine, 2D Student-t NLL, spatial perplexity, coverage, intervals
src/pi-runner.ts    tool-free Pi SDK session per call
src/run.ts          resumable runner
src/report.ts       leaderboard generator
src/cli.ts          validate | run | score | report
results/            complete model runs, one file per model
```

## Data source and limitations

Names, addresses, and coordinates come from the Google Places API, collected in November 2026. Reference coordinates are
Google's point for the place, which may be a building centroid or an entrance. A large site (a stadium, park, mall, or
campus) can be several hundred metres across. Businesses close and move, so a model trained on older data can be "wrong"
about a place that changed. The benchmark covers the United States only and places popular enough to have 200+ reviews.

## License

Code: MIT (see [`LICENSE`](LICENSE)). Place data is derived from the Google Places API.
