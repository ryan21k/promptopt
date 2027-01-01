# Phase 5B — Enhanced intent validation

## Changes

The default composite now runs eight independent validators: literal,
numerical, constraint, technical, similarity, sequence, modifier, and
constraint scope. The three new validators detect directional and ordering
changes, missing modifiers, and changed constraint associations. Custom
validator configurations remain supported.

The integration changes update the default-validator assertions, reuse the
existing conservative introductory-filler removal rules for lexical and
constraint comparisons, and turn the former dynamic expected failures for
semantic attacks into mandatory regression tests. These comparison changes
do not rewrite the original prompt. Both the deterministic and LLM optimizer
continue to return the original when validation is rejected or uncertain.

Two new test modules cover safe compression, known equivalent representations,
the three new validators, LLM fallback behavior, and benchmark integrity.
The benchmark runners write new result files exclusively instead of
overwriting historical reports. Neither frozen dataset nor baseline report
was changed.

## Verification

- 852 automated tests passed (no expected failures), using Python 3.12.16,
  pytest 9.2.0, and LiteLLM 1.116.0 on Linux. The user's original environment
  uses Python 3.14 on Windows; rerun locally before committing.
- Ruff check and format check passed (44 Python files).
- One dependency deprecation warning was emitted by the AnyIO pytest plugin.
- All provider tests used mocks; no live LLM request or paid API call was made.
- The 100-case held-out dataset passed integrity checks.

## Results

A positive prediction means that the rewrite is accepted. Both rejection
and uncertainty count as blocked rewrites. False acceptance rate is
meaning-changing rewrites accepted / meaning-changing rewrites tested; false
rejection rate is equivalent rewrites blocked / equivalent rewrites tested.

| Dataset | Metric | Phase 5A | Phase 5B |
| --- | --- | ---: | ---: |
| Development (60 cases) | Accuracy | 58.33% | 95.00% |
| | False acceptance rate | 36.67% | 0.00% |
| | False rejection rate | 46.67% | 10.00% |
| | F1 | 56.14% | 94.74% |
| Held-out (100 cases) | Accuracy | 59.00% | 84.00% |
| | False acceptance rate | 32.00% | 0.00% |
| | False rejection rate | 50.00% | 32.00% |
| | F1 | 54.95% | 80.95% |

Held-out confusion matrix: 34 true positives, 50 true negatives, zero false
positives, and 16 false negatives. The decision counts were 34 accepts, 32
rejects, and 34 uncertain results. The development set had three false
rejections and no false acceptances.

No validator changes were made after inspecting the enhanced held-out
results. These results describe two small, hand-authored datasets, not a
guarantee of semantic equivalence for arbitrary prompts. The held-out data
should not be used for further tuning; use development data and a fresh
held-out set for subsequent evaluation.

### Validation latency

| Dataset | Phase 5A median (ms) | Phase 5B median (ms) | Phase 5B p95 (ms) |
| --- | ---: | ---: | ---: |
| Development | 0.11175 | 0.796219 | 1.241865 |
| Held-out | 0.1007 | 0.842622 | 1.443831 |

Phase 5A was measured on the original Windows machine, while Phase 5B was
measured on a Linux execution environment; do not interpret ratios as a
controlled speed comparison. The enhanced development scalability test
measured 82.72 ms mean and 109.52 ms p95 at 9,516 characters. Latency
optimization and testing long, adversarial, and repetitive prompts remain
important. These are validation timings, not end-to-end LLM task timings.

## Reproduce

Install the project and its development/LLM extras in a virtual environment
from the complete repository (which contains README.md):

```cmd
python -m pip install -e ".[dev,llm]"
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
python -m benchmarks.holdout_benchmark --verify-only
```

The new enhanced benchmark reports are already included. To reproduce them
without overwriting the committed results, choose new paths:

```cmd
python -m benchmarks.validation_benchmark --output benchmarks/results/validation_enhanced_local.json
python -m benchmarks.holdout_benchmark --run enhanced --output benchmarks/results/validation_holdout_enhanced_local.json
```

Keep the original baseline files as historical measurements. To recreate
Phase 5A, use its actual historical Git revision in a separate checkout;
the enhanced runner deliberately cannot label its results as Phase 5A.

## Limitations and next steps: semantic validation

The enhanced held-out evaluation blocked all 50 meaning-changing examples,
but also blocked 16 of 50 equivalent rewrites. Safe paraphrasing and
structural reordering were especially difficult (40% accepted in each
category); technical aliases reached 60%. Lexical similarity is a useful
signal but does not establish that meaning was preserved. The modifier,
sequence, and scope rules are heuristic, and while literal safeguards reduce
risk, they are not a general parser for arbitrary code or languages.

A possible Phase 5C is an optional local natural-language inference (NLI)
validator. It could compare the original and candidate in both directions
(entailment, neutral, contradiction) to detect loss and addition of meaning,
without an external per-request API charge. It should be evaluated rather
than assumed to be more reliable: instruction equivalence, long contexts,
negations, numerical details, source/destination relationships, domain
language, and multilingual inputs require separate targeted evaluation.

Suggested design:

1. Preserve deterministic validation as the default and hard safety gate.
2. Run NLI only for candidates with actual token savings and unresolved
   heuristic lexical/ordering uncertainty, subject to a local latency budget.
   Never override changed protected literals or explicit numerical,
   technical, or constraint violations merely on a model's confidence.
3. Require strong evidence in both directions and fall back to the original
   on disagreement, missing dependencies, truncation, or timeout. Explicitly
   distinguish heuristic lexical rejections from hard constraint errors
   if designing any future reconsideration path.
4. Compare the optional NLI configuration to Phase 5B on a new untouched
   dataset with false acceptance, false rejection, latency, and memory metrics.
5. Separately measure downstream answer/task success, task completion time,
   and total tokens including optimization overhead. A short output prompt
   alone does not prove resource savings or objective completion.

NLI is an architectural recommendation, not an implemented or empirically
tested feature in this change. No model weights were downloaded and no
additional runtime dependency was added.
