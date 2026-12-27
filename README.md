# AMA (Ask Me Anything) Bot
Project AMA: an interview-you assistant. A recruiter asks about the candidate. The bot answers from the authored contexts.

## TL;DR

### Demo:

![AMA Bot Gradio Demo](docs/gradio-demo.gif)


### Key Features:

- `Context` pool includes résumé, LinkedIn, and GitHub repos (including this `ama-bot` too!).
- Small-scale `RAG`: chunk -> SQLite vectors -> cosine similarity -> rerank.
- Models used: `qwen-plus-character`, `qwen3.7-text-embedding`, `jev-1.14.0`. These are all cheap yet functioning models when combined in use.
- Hybrid use of an `LLM` and decision models: the `LLM` writes the draft reply. Decision models score text and choose the next node.
- `LangGraph` runs the graph traversal.
- Evals - `LLM` used for eval dataset generation; `Decision models` used as efficient eval judges.
- `Gradio` chat UI

### Quick Guide:

- Demo video is available - [Gradio demo video](#13-run-in-gradio-interface) 
- This project runs `locally` - you provide your own API keys, local env, and Python venv. 
- Ideal setup is a cloud-hosted 24/7 instance, but that's an over-kill.
- Colab/Kaggle are deemed unsuitable as it adds extra and unpredictable frictions.
- If for some reason your local setup doesn't support a full run - rely on the [Gradio demo video](#13-run-in-gradio-interface) and [§2](#2-explore-with-examples) examples.

## Table of contents

- [1. Run](#1-run)
  - [1.1 Dependencies](#11-dependencies)
  - [1.2 Run in CLI interface](#12-run-in-cli-interface)
  - [1.3 Run in Gradio interface](#13-run-in-gradio-interface)
  - [1.4 Reuse the vector db](#14-reuse-the-vector-db)
- [2. Explore with examples](#2-explore-with-examples)
- [3. Folder structure](#3-folder-structure)
- [4. Context Pool](#4-context-pool)
  - [4.1 Knowledge base](#41-knowledge-base)
  - [4.2 Instructions and session](#42-instructions-and-session)
- [5. Backend design](#5-backend-design)
  - [5.1 Core Shape](#51-core-shape)
  - [5.2 Four types of Model Call](#52-four-types-of-model-call)
  - [5.3 Graph traversal](#53-graph-traversal)
  - [5.4 Context Retrieval (as part of RAG)](#54-context-retrieval-as-part-of-rag)
  - [5.5 State](#55-state)
- [6. Evaluation](#6-evaluation)
  - [6.1 Case level evals](#61-case-level-evals)
  - [6.2 Aggregated evals - Bias](#62-aggregated-evals---bias)
  - [6.3 Aggregated evals - Variance](#63-aggregated-evals---variance)
  - [6.4 Eval dataset](#64-eval-dataset)
  - [6.5 Run](#65-run)
- [7. Offline tests](#7-offline-tests)
- [8. Frontend](#8-frontend)
- [9. Shipping and hosting](#9-shipping-and-hosting)
- [10. Limitations](#10-limitations)
  - [10.1 Runtime and delivery](#101-runtime-and-delivery)
  - [10.2 Knowledge and RAG](#102-knowledge-and-rag)
  - [10.3 Graph traversal](#103-graph-traversal)
  - [10.4 Evaluation](#104-evaluation)
  - [10.5 User experience](#105-user-experience)
  - [10.6 Cost control](#106-cost-control)

# 1. Run

Python 3.11 or newer. Use any virtualenv; install with the commands below and point your IDE at that interpreter.

## 1.1 Dependencies

```text
pip install -e ".[dev]"
cp .env.example .env
```

[`.env.example`](.env.example) names the variables. [`calls.py`](src/ama_bot/model_api/calls.py) reads the repo-root `.env` on each model call.

| Variable | Used by |
| --- | --- |
| `OPENAI_API_KEY` | Alibaba Cloud Model Studio key. Draft text and embeddings. |
| `OPENAI_BASE_URL` | Alibaba Cloud Model Studio compatible-mode URL, shared by draft and embed. |
| `TYPESAFE_API_KEY` | Jev. Intent, next-node choice, and scores. |
| `COMPLETE_MODEL` | Optional. Default `qwen-plus-character`. |
| `EMBED_MODEL` | Optional. Default `qwen3.7-text-embedding`. |

## 1.2 Run in CLI interface

```text
python -m ama_bot --cli
```

[`__main__.py`](src/ama_bot/__main__.py) calls [`cli.main`](src/ama_bot/frontend/cli.py). Startup clones missing GitHub repos and [`start_session`](src/ama_bot/session.py) builds [`context/vector.sqlite`](context/vector.sqlite). The transcript stays in memory. Each reply is followed by the traversal trace as JSON. Omit both interface flags and you get the same terminal chat.

## 1.3 Run in Gradio interface

```text
python -m ama_bot --gradio
```

[Gradio](https://www.gradio.app/) is a small Python library for a local web chat UI. Same startup, then [`build_demo`](src/ama_bot/frontend/gradio_app.py) opens that page in the browser. The trace sits in a collapsed accordion.

**Demo (~1 min 13 s, no API keys):** local Gradio chat, trace accordion, and recruiter prompts end-to-end. Playback is 1.5× the recording.

See the embedded GIF under [TL;DR](#demo) ([`docs/gradio-demo.gif`](docs/gradio-demo.gif), 960×539, 6 fps, ~4.0 MB).

## 1.4 Reuse the vector db

```text
python -m ama_bot --cli --skip-build-vector-db
python -m ama_bot --gradio --skip-build-vector-db
```

Add `--skip-build-vector-db` when `context/vector.sqlite` is already up to date: same résumé, LinkedIn, GitHub checkouts, and embed model as the last full build. Startup skips corpus embed and reads the file. Use this for the second CLI or Gradio run, or when iterating on prompts without changing `context/`. If the file is missing, startup raises. After you change any corpus file or `EMBED_MODEL`, run once without the flag so [`sync_corpus`](src/ama_bot/retrieval/vector_db.py) refreshes the rows that changed.

[`context/vector.example.sqlite`](context/vector.example.sqlite) is a tracked sample store. See [§2](#2-explore-with-examples) for how to read it without a local full build.

# 2. Explore with examples

Several committed **example** artifacts mirror live run outputs. Use them to learn the stack, read eval quality, and inspect what the corpus looks like after chunking and embedding—no API keys, clone, or `python -m ama_bot.evals.evaluate` required.

| File                                                             | What you get                                                                                                                                                                      | Suggested read                                                                                                                                                                                                                                                                                                                                                        |
| ---------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`example.md`](src/ama_bot/evals/results/example.md)             | Full eval report: bias aggregates, variance tail stats, and the per-case table                                                                                                    | Start here for “how good is v1?” Open the **Case level evals** rows next to the matching themes in [`cases.json`](src/ama_bot/evals/cases.json) to see the recruiter prompt and `reference_text` rubric.                                                                                                                                                              |
| [`example.json`](src/ama_bot/evals/results/example.json)         | Same run as JSON: `aggregation_bias`, `aggregation_variance`, and `eval_by_case` with `query`, `generated_text`, `path`, `latency_ms`, and per-judge scores                       | Drill into one miss or strong reply: compare `generated_text` to `reference_text` and the graph `path` (visit list). Key order matches [§6.5](#65-run).                                                                                                                                                                                                               |
| [`context/vector.example.sqlite`](context/vector.example.sqlite) | **One row per corpus path**—representative chunk text plus a unit-normalized embedding blob                                                                                       | See what actually lands in the RAG index (résumé paths, GitHub mirrors, local `github_local.txt` targets) without building [`vector.sqlite`](context/vector.sqlite).                                                                                                                                                                                                  |
| [`gradio-demo.gif`](docs/gradio-demo.gif)                        | Screen capture of localhost Gradio: chat, trace JSON, and sample recruiter turns; played at 1.5× speed.                                                                           | Watch under [TL;DR](#demo) when you cannot run live APIs.                                                                                                                                                                                                                                                                                                             |
| [`explore_vector_db.ipynb`](docs/explore_vector_db.ipynb)        | Notebook tour of the `chunks` table: schema, corpus footprint, sample rows, and dot-product nearest neighbors (same math as [`query_chunks`](src/ama_bot/retrieval/vector_db.py)) | Open in Jupyter or VS Code and read the **committed outputs** for a full-index walkthrough with no APIs. Re-run from repo root after a local [`vector.sqlite`](context/vector.sqlite) build ([§1.4](#14-reuse-the-vector-db)); for a tiny replay, point the notebook’s `DB` at `context/vector.example.sqlite`. Ties to [§5.4](#54-context-retrieval-as-part-of-rag). |
| [`logs/example.log`](logs/example.log)                           | Redacted session log: startup, each `choose` / `embed` / `score` / `complete`, node choices, `turn finished terminal=`                                                            | Follow one turn top-to-bottom; maps cleanly to [§5.3](#53-graph-traversal) and the trace JSON the CLI prints.                                                                                                                                                                                                                                                         |
| [`.env.example`](.env.example)                                   | Variable names and defaults only                                                                                                                                                  | Enough to see which external APIs exist before you copy to `.env` for a live run ([§1.1](#11-dependencies)).                                                                                                                                                                                                                                                          |

```text
# Re-render the tracked eval markdown from JSON (no models)
python -m ama_bot.evals.report src/ama_bot/evals/results/example.json

# Skim indexed chunk text per source path
sqlite3 context/vector.example.sqlite "SELECT path, substr(text, 1, 200) FROM chunks ORDER BY path;"
```

# 3. Folder structure

```text
ama-bot/
├── pyproject.toml
├── .env.example                     tracked; copy to .env (§1.1)
├── .env                             gitignored; API keys and model overrides
├── docs/
│   ├── gradio-demo.gif              Gradio walkthrough (TL;DR, §1.3)
│   ├── explore_vector_db.ipynb      read-only tour of the chunk index (§2, §5.4)
│   ├── graph-traversal.png          routing diagram (§5.3)
│   └── graph-traversal.mmd          Mermaid source for the diagram
├── context/
│   ├── notes.md                     personality and preference notes
│   ├── resume.docx
│   ├── linkedin.pdf
│   ├── github_urls.txt              repos to shallow-clone at startup
│   ├── github_local.txt             repo-relative paths walked into the corpus
│   ├── vector.sqlite                gitignored; built at startup (§1.4)
│   ├── vector.example.sqlite        tracked; one sample chunk per corpus path
│   └── github/                      gitignored; cloned mirrors
├── src/ama_bot/
│   ├── __main__.py                  entry point (--cli, --gradio)
│   ├── protocols.py                 closed sets and constants
│   ├── state.py
│   ├── session.py                   start_session, run_turn
│   ├── graph.py                     LangGraph routing
│   ├── log.py                       stderr plus one file under logs/ per run
│   ├── agents_instructions.md       draft voice
│   ├── model_api/
│   │   └── calls.py                 choose, score, complete, embed
│   ├── retrieval/
│   │   ├── chunk.py, nearest.py, reranker.py, vector_db.py
│   │   └── read/                    readers.py, github.py, notebook.py
│   ├── frontend/
│   │   ├── cli.py
│   │   └── gradio_app.py
│   └── evals/
│       ├── evaluate.py, metrics.py, report.py
│       ├── cases.json
│       └── results/                 example.json, example.md tracked; live runs gitignored
├── tests/                           offline pytest (§7)
└── logs/                            per-run logs gitignored; example.log tracked (§2)
```

# 4. Context Pool

The contexts that influence a reply are split into **knowledge about the candidate** (what “me” is) and **instructions plus session** (how to speak and route). Only the first bucket counts as evidence for factual claims.

## 4.1 Knowledge base

| Source | Path | How it enters a reply |
| --- | --- | --- |
| Résumé | `context/resume.docx` | Read, chunked, embedded. Required. |
| LinkedIn | `context/linkedin.pdf` | Same readers as the résumé. |
| GitHub | `context/github_urls.txt` → `context/github/<repo>/` | Cloned at startup when that checkout is missing. The walk reads `context/github/` only. |
| Local paths | `context/github_local.txt` | Each line is a repo-relative file or directory (`docs`, `src`, `README.md`); embedded first at vector build, then résumé/LinkedIn, then GitHub mirrors. |
| Notes | [`context/notes.md`](context/notes.md) | Personality, preferences, and facts not in the other three. Pasted in full into the draft prompt. Not embedded. |

Expansion stays on the same pipe. Another résumé-like file is another call to [`read_source`](src/ama_bot/retrieval/read/readers.py). Another remote repo is another line in `github_urls.txt`; another local path is another line in `github_local.txt`. The suffix list in [`protocols.py`](src/ama_bot/protocols.py) (`TEXT_SUFFIXES`, `OFFICE_SUFFIXES`) is the closed set of what the walk will read.

## 4.2 Instructions and session

Context that shapes routing and voice, but must not be cited as facts.

| Piece                 | Path / store                                                   | Role                                                                                            |
| --------------------- | -------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| Draft voice and rules | [`agents_instructions.md`](src/ama_bot/agents_instructions.md) | Loaded into the draft prompt every time. Not embedded.                                          |
| Dialogue              | In-memory transcript                                           | Entry and the next-node choices see the full dialogue. Embed and rerank see the latest user message. The draft prompt includes the full dialogue. Turn context, not evidence. |

# 5. Backend design

## 5.1 Core Shape

- A `session` is a series of user `turns` and agent `turns`.
- Every agent `turn` is a fresh `graph` traversal.
- A `graph` traversal visits multiple `nodes`.
- `context retrieval` and `draft reply generation` are two of the core working `nodes`, which together forms a `RAG` pattern.
- `LLM` generates draft reply.
- `Jev` decide next node.

## 5.2 Four types of Model Call

All four live in [`calls.py`](src/ama_bot/model_api/calls.py). 

```text
Model APIs
 │
 ├── openai SDK · Alibaba Cloud Model Studio
 │    ├── complete · qwen-plus-character
 │    └── embed · qwen3.7-text-embedding
 │
 └── typesafe SDK · TypeSafe AI
      ├── choose · Choice
      └── score · Noul
```

| Call       | Usage                                                                                                         | Model Type                                                           | Output Space                                      |
| ---------- | ------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- | ------------------------------------------------- |
| `complete` | Writing draft reply                                                                                           | Chat completion model ([`COMPLETE_MODEL`](src/ama_bot/protocols.py)) | Generated text.                                   |
| `embed`    | Corpus chunks at startup, and the latest user message on the first search of a turn                           | Embedding model ([`EMBED_MODEL`](src/ama_bot/protocols.py))          | 1024-d vectors. Stored unit-normalized.           |
| `choose`   | i) Intent classification at Entry Node; ii) Next node decision                                              | Decision model ([`SYSTEM_ONE_MODEL`](src/ama_bot/protocols.py))      | One label plus the distribution over the choices. |
| `score`    | i) Reranker pointwise scoring in RAG; ii) Draft reply quality scoring; iii) Eval scoring against requirements | Decision model ([`SYSTEM_ONE_MODEL`](src/ama_bot/protocols.py))      | Probability in `[0, 1]`                           |

## 5.3 Graph traversal

Each recruiter message starts a fresh traversal at `entry`. One message ends in one reply. A visit is one completed search or draft. The step limit is [`VISIT_CAP = 4`](src/ama_bot/protocols.py).

![Graph traversal diagram: blue node circles, green decision edge labels, four yellow rule boxes, legend on the right](docs/graph-traversal.png)

| Node        | What it does                                                                                     | Possible next node                          |
| ----------- | ------------------------------------------------------------------------------------------------ | ------------------------------------------- |
| `entry`     | Intent classification — choice over [`INTENT_CRITERIA`](src/ama_bot/protocols.py).             | `search`, `end`                             |
| `search`    | Embed the latest user message once per turn. Take the K nearest chunks not already retrieved. Rerank and get top R. | `search`, `draft`, `reply`, `exception` |
| `draft`     | [`complete`](src/ama_bot/model_api/calls.py) writes from [`_draft_prompt`](src/ama_bot/graph.py). | `search`, `draft`, `reply`, `exception`     |
| `reply`     | Sends the chosen draft (or cap winner).                                                          | `end`                                       |
| `exception` | Fixed sentence.                                                                                    | `end`                                       |

Inside a working node the order is: do the work, then let Jev score or choose. `reply` and `exception` skip that tail.

Loop is allowed - Search can loop, and draft can send the traversal back to search, until the step cap.

## 5.4 Context Retrieval (as part of RAG)

1. **Read** — [`read_source`](src/ama_bot/retrieval/read/readers.py) and [`read_directory`](src/ama_bot/retrieval/read/readers.py) parse résumé, LinkedIn, and GitHub corpus files into plain-text [`SourceText`](src/ama_bot/retrieval/read/readers.py) (`path` for citation, `text` for later steps).
2. **Chunk** — [`chunk_text`](src/ama_bot/retrieval/chunk.py) is one sliding window for every file: [`WINDOW = 1200`](src/ama_bot/protocols.py), [`OVERLAP = 200`](src/ama_bot/protocols.py). A shorter file is one chunk. A chunk does not cross files.
3. **Embed** — [`sync_corpus`](src/ama_bot/retrieval/vector_db.py) writes one SQLite table, primary key `(path, seq_id)`. `seq_id` starts at 1 per file. An unchanged row (same path, seq, text, and model) is left as it is. Embeddings are unit-normalized 1024-d vectors stored as blobs.
4. **Retrieve top K** — [`query_chunks`](src/ama_bot/retrieval/vector_db.py) loads the blobs and [`nearest`](src/ama_bot/retrieval/nearest.py) takes the [`K = 12`](src/ama_bot/protocols.py) nearest by dot product (equivalent to cosine similarity with unit vectors). Chunks already retrieved on the same turn are skipped.
5. **Rerank top R** — [`reranker`](src/ama_bot/retrieval/reranker.py) scores the pool once and [`keep_top`](src/ama_bot/retrieval/reranker.py) keeps [`R = 4`](src/ama_bot/protocols.py).

Read-Chunk-Embed is a oneoff process at the start of service. In other words, contexts are pre-indexed. During live chat, the agent queries the prepared chunk vectors, minimizing latency.

## 5.5 State

[`state.py`](src/ama_bot/state.py) holds the dialogue, the notes, the accumulated excerpts, the drafts and their scores, the visit count, the chunks already retrieved, and `next_node`.

# 6. Evaluation

An interview bot that invents a job is a failed bot. v1 measures routing, reply quality (four judge dimensions), and latency on a frozen prompt set, and leaves user-sentiment scoring out.

## 6.1 Case level evals

Each [`cases.json`](src/ama_bot/evals/cases.json) row becomes one turn through [`run_turn`](src/ama_bot/session.py). [`build_eval_by_case`](src/ama_bot/evals/evaluate.py) stores `theme_id`, `variant_id`, `query`, `reference_text`, `generated_text`, `expected_terminal`, `predicted_terminal`, `path`, `latency_ms`, and (on reply hits only) the four Jev judge probabilities ([`JUDGE_SCORING_IDS`](src/ama_bot/protocols.py)). [`summarize_cases`](src/ama_bot/evals/metrics.py) folds those records into `summary["cases"]`: visit count from `path`, judge map only when both terminals are `reply`, otherwise `judge` is null, so a correct refusal is not scored as answer quality. The markdown report’s **Case level evals** table is the place to inspect a single miss: wrong terminal, odd visit count, or low judge cell on one theme.

## 6.2 Aggregated evals - Bias

**Bias** is the full coverage set run **once** (N cases × 1 run). [`summarize_cases`](src/ama_bot/evals/metrics.py) is pure: it validates the frozen set, then aggregates the per-case records. Saved JSON puts bias aggregates under `aggregation_bias` ([`report.py`](src/ama_bot/evals/report.py) omits the nested `cases` list; raw rows stay in top-level `eval_by_case`, and the report rebuilds `summary["cases"]` when rendering). The markdown section **Bias - N cases x 1 run** lists the same case-level metrics with one aggregate each:

| Metric | What it answers |
| --- | --- |
| `terminal_accuracy` | Did the turn end at the expected terminal: `reply`, `irrelevant`, or `exception`? |
| `{irrelevant,exception}_precision`, `{irrelevant,exception}_recall` | One-vs-rest routing quality for minority terminals ([`ROUTING_PR_TERMINALS`](src/ama_bot/protocols.py)). `*_precision` is TP divided by predicted count; `*_precision_n` is that denominator. `*_recall` is TP divided by expected count; `*_recall_n` is that denominator. Unset when the denominator is zero. |
| `query_relevance_mean`, `tone_mean`, `factualness_mean`, `rubric_alignment_by_case_mean` | On cases where both the expected and the predicted terminal are `reply`, Jev scores the reply on four criteria ([`JUDGE_SCORINGS`](src/ama_bot/protocols.py)). Each `*_mean` averages that probability; `*_n` counts scored cases. |
| `latency_p50_ms`, `latency_p95_ms` | End-to-end turn time across all cases in that single run. |

Terminal accuracy is the overall routing check; minority precision and recall highlight refusal routes. Judge means measure reply quality only on actual `reply` endings. Latency percentiles summarize experience for the whole bias pass.

## 6.3 Aggregated evals - Variance

**Variance** repeats only rows marked `stability_golden` in `cases.json` (several cases × N runs, default N from [`--stability-repeats`](src/ama_bot/evals/evaluate.py)). Each repeat calls `summarize_cases` on that golden subset; [`summarize_stability`](src/ama_bot/evals/metrics.py) collects the same aggregate keys as bias (`terminal_accuracy`, routing PR, judge means, latency percentiles) across repeats and stores distribution stats per key. The report section **Variance - Several cases x N runs** emphasizes the **5th percentile** across repeat-level summaries (worst-case tail of the run-to-run aggregate), plus median, mean, and stdev. JSON keeps `aggregation_variance.per_repeat_summary` and `aggregation_variance.metrics` for re-rendering.

## 6.4 Eval dataset

[`cases.json`](src/ama_bot/evals/cases.json) is the frozen **coverage** set: **22** `theme_id`s and **25** case rows (some themes have multiple `variant_id`s for wording coverage). Each row has `theme_id` (`001-projects`), `variant_id` (`001`), `dialogue`, `expected_terminal`, and `reference_text` (JSON array of lines forming the ALL/ANY/NONE rubric for reply themes; `[]` when unused). Five rows set `stability_golden` (three `reply`, one `irrelevant`, one `exception`) for variance repeats. Reply themes need non-empty `reference_text`; [`evaluate.py`](src/ama_bot/evals/evaluate.py) raises when a reply case has empty reference text.

## 6.5 Run

```text
python -m ama_bot.evals.evaluate
python -m ama_bot.evals.evaluate --skip-build-vector-db
```

That command spends API credits. One invocation runs **bias** ([§6.2](#62-aggregated-evals---bias), full `cases.json` once) and **variance** ([§6.3](#63-aggregated-evals---variance), `stability_golden` subset, repeated) by default. Each run writes `{run_id}.json` and `{run_id}.md` under [`src/ama_bot/evals/results/`](src/ama_bot/evals/results/) (live run files are gitignored; [`example.json`](src/ama_bot/evals/results/example.json) and [`example.md`](src/ama_bot/evals/results/example.md) stay tracked as samples). After `run_id`, `written_at`, and `cases_file`, the key order is `aggregation_bias`, `aggregation_variance`, then `eval_by_case`. The markdown report is **Bias**, then **Variance**, then **Case level evals** ([§6.2](#62-aggregated-evals---bias), [§6.3](#63-aggregated-evals---variance), [§6.1](#61-case-level-evals)). Re-render a saved JSON with:

```text
python -m ama_bot.evals.report src/ama_bot/evals/results/<run_id>.json
```

# 7. Offline tests

`tests/` stubs the four model calls and uses tiny fixtures. No live network. They cover chunking, nearest-neighbor, readers, the vector db, graph routing, the metric summary, and the boundary between pure code and I/O.

```text
pytest
```

# 8. Frontend

CLI and Gradio are both chat surfaces over one [`run_turn`](src/ama_bot/session.py). The process entry is the CLI. `--gradio` starts the web UI on localhost. Each process keeps its own transcript. The CLI prints the trace under the reply. Gradio puts that trace in an accordion, wrapped with `terminal` and `visit_count`, so a user can see the path, the choice labels, and the excerpts without leaving the chat.

# 9. Shipping and hosting

- The deliverable is this repo, without Dockerfile. 
- The process runs on the user's local environment. Gradio UI is via localhost. The user supplies their own API keys.

# 10. Limitations

v1 is a local interview-you prototype. The points below are deliberate scope cuts or known gaps, not bugs to fix before read-through.

## 10.1 Runtime and delivery

- No container image or hosted deploy in the deliverable; CLI and Gradio run on the user's machine.
- The user supplies API keys and pays for Alibaba Cloud Model Studio and Jev on chat turns and on the live eval run.
- The transcript lives in process memory only. There is no session store or multi-user backend.
- A recruiter's **successful live run** depends on below **security and environment permissions**:
  - **Access to outbound network** for API calls and **GitHub** repo context fetching.
  - **Permission to install missing Python dependencies** (`pip install -e ".[dev]"` or equivalent).

## 10.2 Knowledge and RAG

- Chunking is one fixed sliding window ([`WINDOW`](src/ama_bot/protocols.py) / [`OVERLAP`](src/ama_bot/protocols.py)) with no structure-aware splits.
- Retrieval is a flat **full-db** search: each retrieval ranks **all** chunks in the store, with no concept of **chunk proximity** (neighboring `seq_id` windows on the same path) and no **theme** (scoped retrieval per project or topic). **Potential expansion:** theme or document routing before vector search, then neighbor expansion or MMR within the chosen slice so excerpts stay locally coherent.
- The reranker uses Jev so the pool can be scored in one parallel call. A dedicated reranker such as `qwen3-reranker` is the usual alternative.

## 10.3 Graph traversal

- **Traversal efficiency** is under-optimized for v1. Tuning visit budgets, search–draft loops, and Jev routing thresholds is **out of scope**. In practice the agent may reach a conclusion **too fast** (too few visits before `reply` or `end`) or **too slow** (hitting [`VISIT_CAP`](src/ama_bot/protocols.py)).

## 10.4 Evaluation

- The eval set exercises **single-turn** cases only: each `cases.json` row is one isolated [`run_turn`](src/ama_bot/session.py). Multi-turn dialogues (follow-ups, prior turns in session state, visit paths that depend on earlier user messages) are **not** covered.
- **Eval cases are model-generated**. This puts critical assumption that eval generation model is superior to the models being evaluated.
- Judge's scoring is model-based, i.e. the scoring comes with its own bias and variance. **Judge bias** and **judge variance** are **not** measured, debiased, or subtracted from reported means.
- **User-sentiment** scoring is out of scope for v1.
- **Model benchmarking** (e.g. testing different chat-completion models) is out of scope for v1.
- **Sample size** — the frozen set is 25 cases across 22 themes.

## 10.5 User experience

- Multimodal (file, images) chat unsupported. **Potential expansion:** Gradio’s [file upload](https://www.gradio.app/docs/gradio/file) (or similar) on the same page as the chat. A recruiter uploads a JD (job description), then asks in natural language for a full walkthrough of **why this candidate fits the role**.
- There is no path to **escalate to a human** when the user asks something **reasonable but unanswerable** from repo context and agent limits—no handoff, ticket, or contact-support flow after an honest “I can’t answer from what I have.”

## 10.6 Cost control

- **Per-task cost** (e.g. USD or tokens per chat turn or eval case) is **not** evaluated as a formal metric in v1. There is no budget cap, token accounting in the report, or cost SLO in the eval suite.
- For **completion of this POC**, total token spend was about **USD $1.1**, which should be reasonable for a one-off prototype pass.
