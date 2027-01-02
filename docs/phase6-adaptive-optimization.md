# Phase 6 — Adaptive optimization engine

Phase 6 routes between local deterministic optimization and optional LLM
optimization. The objective is **net** token benefit after accounting for
optimization overhead, while retaining Phase 5B's conservative intent validation.

The default is offline: no LLM is invoked unless the caller explicitly opts in
and supplies a provider. The example and benchmark in this phase use mock
providers only.

## Architecture

1. Run the deterministic optimizer and keep its validated result (or original
   prompt if the rewrite cannot be validated).
2. Analyze the local baseline for token count, constraints, complexity, and
   fragile prompt structures.
3. Check explicit opt-in, provider availability, minimum prompt length, structure,
   and any requested provider capabilities.
4. Estimate incremental token savings and request overhead, including system
   instructions, response envelope, and input/output buffers. Check reuse,
   estimated cost and token budgets, and the optional output limit.
5. Make at most one LLM optimization attempt when preflight predicts a sufficient
   incremental benefit. The LiteLLM adapter requests zero retries and supports
   per-call output and timeout caps without changing its existing defaults.
6. Check structured response validity, intent validation, reported usage and
   budgets, and realized savings relative to the local baseline. Revalidate the
   complete candidate against the original prompt before accepting it.
7. On a skipped or unsuccessful LLM path, retain the local result. Preserve any
   known resource consumption even if the LLM rewrite is discarded.

## Public Python API

Install the package in editable mode from the repository root:

```cmd
python -m pip install -e ".[dev]"
```

Local-only (no API key or LLM dependency needed):

```python
from promptopt import AdaptiveOptimizer

result = AdaptiveOptimizer().optimize("Could you please explain binary search.")
print(result.optimized_prompt)
print(result.explain())
```

```text
Explain binary search.
```

Optional reuse-aware mock example:

```cmd
python examples\adaptive_optimization.py
```

The second part of that example explicitly configures an illustrative 1,000
downstream uses and a lower prompt-length threshold to show the LLM route. It
does not call a real service. Use realistic expected reuse counts in actual
workflows. Providing a real provider with `allow_llm=True` may incur charges.

### Configuration

| Field | Default | Function |
| --- | --- | --- |
| `allow_llm` | `False` | Explicit opt-in to provider calls. |
| `min_llm_prompt_tokens` | 128 | Skip LLM optimization below this local-baseline size. |
| `expected_uses` | 1 | Number of downstream uses of a single optimized prompt. |
| `expected_compression_ratio` | 0.30 | Heuristic estimated reduction from the deterministic baseline. |
| `min_expected_net_tokens_saved` | 1 | Required estimated and realized projected incremental net benefit. |
| `max_estimated_overhead_tokens` | `None` | Preflight estimated overhead ceiling and post-response reported overhead check. |
| `max_estimated_cost_usd` | `None` | Preflight and post-response estimated-cost ceiling; unknown cost cannot qualify when capped. |
| `max_llm_output_tokens` | `None` | Optional preflight output ceiling, provider output limit, and reported output check. |
| `llm_timeout_seconds` | `None` | Optional per-request timeout passed to supporting adapters. |

Explicit output and timeout controls require a provider that implements
`supports_request_limits` and `generate_with_limits`. Existing adapters may
continue implementing only `generate` when no explicit controls are requested.
LiteLLM uses the stricter of its own defaults/settings and the requested caps.
A provider without support is skipped instead of silently ignoring controls.

The estimated token and cost thresholds are **not hard billing limits**. A
provider may consume more than estimated before its response can be inspected;
rejecting the result does not recover those resources. Timeout controls depend
on the provider and are not guaranteed wall-clock limits. Keep `allow_llm=False`
or use a mock provider when API spending must be avoided.

### Accounting and explanation

For an original prompt of P tokens, deterministic baseline of L tokens,
selected prompt of S tokens, one optimization request overhead H, and
expected downstream uses N:

- Gross savings per use: P − S.
- Single-use net: P − S − H.
- Projected total net: N × (P − S) − H.
- Projected incremental net versus local: N × (L − S) − H.

If an LLM attempt fails and the local prompt is retained, incremental net is
−H. When usage is unavailable, net and cost remain unknown (`None`); they are
not treated as zero. Zero usage means no provider attempt or explicitly
reported zero usage. Projected net assumes a one-time optimization and reuse
of its result; PromptOpt does not itself implement a persistent reuse cache.

`AdaptiveOptimizationResult.explain()` returns a JSON-compatible report
with routing and selection reasons, analysis, policy, estimates, validation
decisions, resources, and elapsed optimization time. It does not include
original/candidate text, validation excerpts, or provider exception messages.
The full result object still contains prompt text, and metadata can reveal
prompt length or structural information; review before sharing logs.

## Offline benchmark

Run from the repository root:

```cmd
python -m benchmarks.adaptive_benchmark --output benchmarks/results/adaptive_rerun.json
```

A checked-in snapshot is `benchmarks/results/adaptive_benchmark.json`.
The benchmark refuses to overwrite an existing output; choose a new filename
for each run. No Phase 5 benchmark results are modified.

The 40 implementation-aware synthetic scenarios include authorization,
availability, short and structured prompts, reuse, estimates, safe and unsafe
scripted rewrites, malformed/truncated responses, provider failures, unknown
usage/cost and post-call budget violations. Four scenarios exercise a
168-token workflow at 1, 10, 20, and 30 expected uses under the normal
128-token threshold. Usage is simulated from the shared tokenizer, request
buffers and response text, with explicit fault injections. Monetary
estimates use artificial pricing purely for accounting tests.

### Results

| Metric | Unchanged | Deterministic | Always-LLM mock | Adaptive |
| --- | ---: | ---: | ---: | ---: |
| Mock calls | 0 | 0 | 38 | 23 |
| LLM rewrites selected | 0 | 0 | 25 | 7 |
| Known unsafe scripted LLM candidates selected | 0 | 0 | 0 | 0 |
| Gross projected tokens saved (all cases) | 0 | 78,012 | 91,582 | 91,112 |
| Projected net tokens saved (37 paired known-usage cases) | 0 | 69,012 | 46,096 | 50,097 |
| Negative projected net cases (known usage only) | 0 | 0 | 18 | 4 |
| Unknown net cases | 0 | 0 | 3 | 3 |
| Median local processing (ms) | 0 (no operation) | 0.9732 | 1.2787 | 1.4984 |

- Adaptive avoided **15 / 38 mock calls (39.47%)** versus unconditional mock
  invocation where a provider was available and the prompt was nonblank.
- All 40 expected routing and all 40 expected selection decisions matched.
- On the same 37 comparable scenarios, adaptive projected 4,001 more net
  saved tokens than always-LLM, but 18,915 fewer than deterministic-only.
- For the longer workflow, the accepted scripted rewrite compressed 168
  tokens to 126 (25% reduction). Its simulated overhead of 807 tokens yielded
  projected incremental net savings of 33 tokens at 20 uses and 453 at 30 uses.
  Single-use net savings were negative, so the single-use case stayed local.

This is a routing/accounting regression benchmark, **not** evidence of
real-world LLM compression quality, production latency, actual API charges,
or universal semantic preservation. The dataset deliberately includes many
failed/over-budget attempts and unrealistic repeated-use stress scenarios;
the policy does not always beat deterministic-only optimization. The
always-LLM mock comparison intentionally bypasses adaptive authorization and
budget gates in an offline simulation, not in a real deployment.

## Testing

Install both optional extras for the full test suite (the provider tests patch
LiteLLM; no real API key or call is required).

```cmd
python -m pip install -e ".[dev,llm]"
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

The pre-Phase-6 main branch had 852 passing tests. The provided Step 6
snapshot had 957 passing tests following the sequence-validator correction.
The completed snapshot has **1,005 passing tests** (153 additional versus
Phase 5B, 48 additional versus the corrected snapshot). Tests include provider
request construction using patched LiteLLM calls, mock failure paths, accounting,
offline routing, and benchmark integrity. Ruff lint and formatting pass.
Validation was performed on Python 3.12 in Linux; rerun the suite on the
target Windows/Python 3.14 environment. The installed AnyIO pytest plugin
emits a deprecation warning unrelated to PromptOpt's code.

## Known limitations / recommended next phase

- Structure detection is not a secret detector. Do not assume it prevents
  sensitive data transmission to an opted-in external provider.
- The heuristic compression estimate can be wrong. A failed LLM attempt can
  consume tokens and money even though local output is ultimately retained.
- The tokenizer and simulated costs may differ from the target model's
  accounting and real provider billing.
- Lexical/structural validators cannot establish semantic equivalence for all
  prompts. Zero known unsafe selections in the synthetic dataset is not a
  guarantee of intent preservation.
- No persistent cache, automatic detection of future reuse, end-to-end task
  evaluation, or downstream execution-time savings measurement is implemented.
- Future work should calibrate the routing estimator on representative prompts,
  evaluate original/optimized task completion quality and full workflow latency,
  and expose the engine through a CLI and portable integrations.
