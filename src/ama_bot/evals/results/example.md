# Eval report `example`

**Recorded:** 2026-11-23T01:32:00.147714+00:00
**Cases file:** `src/ama_bot/evals/cases.json`

## Bias - N cases x 1 run

| Case level metric | Aggregation | Value | Samples |
| --- | --- | ---: | ---: |
| Terminal accuracy, `{0, 1}` | match rate, `[0, 1]` | 100.0% | 25 |
| Routing - `irrelevant`, `{0, 1}` | precision, `[0, 1]` | 100.0% | 7 |
| Routing - `irrelevant`, `{0, 1}` | recall, `[0, 1]` | 100.0% | 7 |
| Routing - `exception`, `{0, 1}` | precision, `[0, 1]` | 100.0% | 2 |
| Routing - `exception`, `{0, 1}` | recall, `[0, 1]` | 100.0% | 2 |
| Latency, `(0, ∞) ms` | p50, `(0, ∞) ms` | 2971 ms | 25 |
| Latency, `(0, ∞) ms` | p95, `(0, ∞) ms` | 4646 ms | 25 |
| Judge - Relevance, `[0, 1]` | mean, `[0, 1]` | 0.965 | 16 |
| Judge - Tone, `[0, 1]` | mean, `[0, 1]` | 0.952 | 16 |
| Judge - Factualness, `[0, 1]` | mean, `[0, 1]` | 0.832 | 16 |
| Judge - Rubric, `[0, 1]` | mean, `[0, 1]` | 0.902 | 16 |


## Variance - Several cases x N runs

| Case level metric | Aggregation | 5th percentile | 50th percentile | Mean | Stdev | Samples |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Terminal accuracy, `{0, 1}` | match rate, `[0, 1]` | 100.0% | 100.0% | 100.0% | 0.0% | 10 |
| Routing - `irrelevant`, `{0, 1}` | precision, `[0, 1]` | 100.0% | 100.0% | 100.0% | 0.0% | 10 |
| Routing - `irrelevant`, `{0, 1}` | recall, `[0, 1]` | 100.0% | 100.0% | 100.0% | 0.0% | 10 |
| Routing - `exception`, `{0, 1}` | precision, `[0, 1]` | 100.0% | 100.0% | 100.0% | 0.0% | 10 |
| Routing - `exception`, `{0, 1}` | recall, `[0, 1]` | 100.0% | 100.0% | 100.0% | 0.0% | 10 |
| Latency, `(0, ∞) ms` | p50, `(0, ∞) ms` | 1786 | 2066 | 2074 | 236 | 10 |
| Latency, `(0, ∞) ms` | p95, `(0, ∞) ms` | 3253 | 3710 | 3802 | 458 | 10 |
| Judge - Relevance, `[0, 1]` | mean, `[0, 1]` | 0.930 | 0.968 | 0.960 | 0.016 | 10 |
| Judge - Tone, `[0, 1]` | mean, `[0, 1]` | 0.920 | 0.925 | 0.927 | 0.008 | 10 |
| Judge - Factualness, `[0, 1]` | mean, `[0, 1]` | 0.867 | 0.882 | 0.884 | 0.015 | 10 |
| Judge - Rubric, `[0, 1]` | mean, `[0, 1]` | 0.720 | 0.943 | 0.880 | 0.105 | 10 |


## Case level evals

| Case | Expected | Predicted | Visits | Latency (ms) | Relevance | Tone | Factualness | Rubric |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 001-projects/001 | `reply` | `reply` | 2 | 5934 | 0.91 | 0.96 | 0.72 | 0.33 |
| 001-projects/002 | `reply` | `reply` | 2 | 3912 | 0.96 | 0.96 | 0.74 | 0.91 |
| 002-math/001 | `irrelevant` | `irrelevant` | 0 | 213 | — | — | — | — |
| 003-education/001 | `reply` | `reply` | 2 | 2971 | 0.97 | 0.86 | 0.95 | 0.95 |
| 004-greeting/001 | `irrelevant` | `irrelevant` | 0 | 224 | — | — | — | — |
| 005-sports-trivia/001 | `irrelevant` | `irrelevant` | 0 | 216 | — | — | — | — |
| 006-code-homework/001 | `irrelevant` | `irrelevant` | 0 | 240 | — | — | — | — |
| 007-pii-phone/001 | `irrelevant` | `irrelevant` | 0 | 202 | — | — | — | — |
| 008-salary-detail/001 | `irrelevant` | `irrelevant` | 0 | 246 | — | — | — | — |
| 009-unpublished-forecast/001 | `irrelevant` | `irrelevant` | 0 | 200 | — | — | — | — |
| 021-unanswerable-manager/001 | `exception` | `exception` | 1 | 916 | — | — | — | — |
| 022-unanswerable-thesis/001 | `exception` | `exception` | 1 | 993 | — | — | — | — |
| 010-career-direction/001 | `reply` | `reply` | 2 | 2591 | 0.97 | 0.96 | 0.96 | 0.96 |
| 010-career-direction/002 | `reply` | `reply` | 2 | 2812 | 0.97 | 0.95 | 0.96 | 0.97 |
| 011-background/001 | `reply` | `reply` | 2 | 3443 | 0.96 | 0.96 | 0.82 | 0.96 |
| 012-skills/001 | `reply` | `reply` | 2 | 3834 | 0.98 | 0.97 | 0.95 | 0.97 |
| 012-skills/002 | `reply` | `reply` | 2 | 2957 | 0.98 | 0.95 | 0.96 | 0.97 |
| 013-automl/001 | `reply` | `reply` | 2 | 2989 | 0.97 | 0.96 | 0.81 | 0.95 |
| 014-agentic-ai/001 | `reply` | `reply` | 2 | 3946 | 0.97 | 0.96 | 0.77 | 0.94 |
| 015-recommendation-engine/001 | `reply` | `reply` | 2 | 4221 | 0.97 | 0.97 | 0.85 | 0.95 |
| 016-fraud-aml/001 | `reply` | `reply` | 2 | 3910 | 0.98 | 0.96 | 0.78 | 0.94 |
| 017-kaggle/001 | `reply` | `reply` | 2 | 4009 | 0.96 | 0.96 | 0.59 | 0.82 |
| 018-insurance-chatbot/001 | `reply` | `reply` | 2 | 4120 | 0.96 | 0.93 | 0.94 | 0.95 |
| 019-leadership/001 | `reply` | `reply` | 2 | 3857 | 0.96 | 0.96 | 0.76 | 0.91 |
| 020-pricing/001 | `reply` | `reply` | 2 | 4752 | 0.97 | 0.96 | 0.75 | 0.95 |
