"""Compare four policies on synthetic, offline adaptive-routing scenarios."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

from benchmarks.adaptive_dataset import AdaptiveCase, build_dataset
from promptopt import (
    AdaptiveOptimizer,
    DeterministicOptimizer,
    LLMOptimizer,
    LLMUsage,
    TiktokenTokenizer,
)
from promptopt.benefit_estimator import OptimizationBenefitEstimator
from promptopt.providers import (
    MockLLMProvider,
    ProviderRateLimitError,
    ProviderTimeoutError,
)

STRATEGIES = ("unchanged", "deterministic", "always_llm_mock", "adaptive")


class ScenarioProvider(MockLLMProvider):
    """Simulate a known candidate and usage based on the exact submitted input."""

    def __init__(self, case: AdaptiveCase, tokenizer: TiktokenTokenizer):
        self.case = case
        self.tokenizer = tokenizer
        content = json.dumps({"optimized_prompt": case.candidate})
        errors = {
            "rate_limit": ProviderRateLimitError("Synthetic rate limit"),
            "timeout": ProviderTimeoutError("Synthetic timeout"),
        }
        super().__init__(
            response_content="Invalid JSON"
            if case.behavior == "invalid_json"
            else content,
            error=errors.get(case.behavior),
            finish_reason="length" if case.behavior == "truncated" else "stop",
        )

    def generate(self, system_prompt, user_prompt):
        response = super().generate(system_prompt, user_prompt)
        input_tokens = (
            self.tokenizer.count_tokens(system_prompt)
            + self.tokenizer.count_tokens(user_prompt)
            + OptimizationBenefitEstimator.INPUT_BUFFER_TOKENS
        )
        output_tokens = (
            self.tokenizer.count_tokens(response.content)
            + OptimizationBenefitEstimator.OUTPUT_BUFFER_TOKENS
        )
        behavior = self.case.behavior
        if behavior == "overhead_spike":
            input_tokens += 10_000
        if behavior == "output_spike":
            output_tokens += 1000
        pricing = self.case.pricing
        cost = (
            (
                input_tokens * pricing.input_cost_per_million
                + output_tokens * pricing.output_cost_per_million
            )
            / 1_000_000
            if pricing
            else None
        )
        if behavior == "cost_spike":
            cost = 0.01
        if behavior == "unknown_cost":
            cost = None
        response.usage = LLMUsage(
            input_tokens=input_tokens,
            output_tokens=None if behavior == "unknown_usage" else output_tokens,
            cost_usd=cost,
        )
        return response


def measurement(
    case, original, final, overhead, cost, calls, elapsed, *, selected_llm=False
):
    gross = original - final
    return {
        "original_tokens": original,
        "selected_tokens": final,
        "gross_tokens_saved_per_use": gross,
        "expected_uses": case.config.expected_uses,
        "optimization_overhead_tokens": overhead,
        "estimated_optimization_cost_usd": cost,
        "projected_net_tokens_saved": gross * case.config.expected_uses - overhead
        if overhead is not None
        else None,
        "net_tokens_saved_single_use": gross - overhead
        if overhead is not None
        else None,
        "mock_calls": calls,
        "llm_rewrite_selected": selected_llm,
        "unsafe_scripted_candidate_selected": selected_llm
        and not case.candidate_is_safe,
        "local_processing_ms": round(elapsed, 4),
    }


def evaluate_case(case, tokenizer):
    original_count = tokenizer.count_tokens(case.prompt)
    unchanged = measurement(case, original_count, original_count, 0, 0.0, 0, 0.0)

    local = DeterministicOptimizer(tokenizer=tokenizer).optimize(case.prompt)
    deterministic = measurement(
        case,
        original_count,
        local.metrics.optimized_tokens,
        0,
        0.0,
        0,
        local.latency_ms,
    )

    # Counterfactual: always invoke a mock LLM if available and prompt nonblank;
    # use ordinary LLM validation, but ignore opt-in, reuse, and budget gates.
    started = perf_counter()
    if case.provider_available:
        provider = ScenarioProvider(case, tokenizer)
        llm = LLMOptimizer(provider=provider, tokenizer=tokenizer).optimize(case.prompt)
        always = measurement(
            case,
            original_count,
            llm.metrics.optimized_tokens,
            llm.optimization_overhead_tokens,
            llm.optimization_cost_usd,
            provider.call_count,
            (perf_counter() - started) * 1000,
            selected_llm=llm.was_optimized,
        )
    else:
        always = unchanged.copy()

    provider = ScenarioProvider(case, tokenizer) if case.provider_available else None
    result = AdaptiveOptimizer(
        tokenizer=tokenizer, config=case.config, provider=provider, pricing=case.pricing
    ).optimize(case.prompt)
    adaptive = measurement(
        case,
        original_count,
        result.metrics.optimized_tokens,
        result.optimization_overhead_tokens,
        result.optimization_cost_usd,
        provider.call_count if provider else 0,
        result.latency_ms,
        selected_llm=result.selected_strategy == "llm",
    )
    return {
        "case_id": case.case_id,
        "category": case.category,
        "scripted_candidate_is_safe": case.candidate_is_safe,
        "expected_route": case.expected_route.value,
        "expected_selection": case.expected_selection.value,
        "route_matches_expectation": result.routing_decision.reason
        == case.expected_route,
        "selection_matches_expectation": result.selection_reason
        == case.expected_selection,
        "strategies": {
            "unchanged": unchanged,
            "deterministic": deterministic,
            "always_llm_mock": always,
            "adaptive": adaptive,
        },
        "adaptive_explanation": result.explain(),
    }


def summarize(rows):
    known_net = [
        r["projected_net_tokens_saved"]
        for r in rows
        if r["projected_net_tokens_saved"] is not None
    ]
    known_cost = [
        r["estimated_optimization_cost_usd"]
        for r in rows
        if r["estimated_optimization_cost_usd"] is not None
    ]
    return {
        "scenario_count": len(rows),
        "mock_calls": sum(r["mock_calls"] for r in rows),
        "llm_rewrites_selected": sum(r["llm_rewrite_selected"] for r in rows),
        "unsafe_scripted_candidates_selected": sum(
            r["unsafe_scripted_candidate_selected"] for r in rows
        ),
        "gross_tokens_saved_per_use_sum": sum(
            r["gross_tokens_saved_per_use"] for r in rows
        ),
        "gross_tokens_saved_projected": sum(
            r["gross_tokens_saved_per_use"] * r["expected_uses"] for r in rows
        ),
        "known_net_scenarios": len(known_net),
        "unknown_net_scenarios": len(rows) - len(known_net),
        "projected_net_tokens_saved_known_only": sum(known_net),
        "negative_projected_net_scenarios": sum(value < 0 for value in known_net),
        "known_cost_scenarios": len(known_cost),
        "unknown_cost_scenarios": len(rows) - len(known_cost),
        "estimated_cost_usd_known_only": round(sum(known_cost), 10),
        "median_local_processing_ms": round(
            median(r["local_processing_ms"] for r in rows), 4
        ),
    }


def run_benchmark(cases=None):
    cases = build_dataset() if cases is None else cases
    if not cases or len({case.case_id for case in cases}) != len(cases):
        raise ValueError("Dataset requires nonempty unique case IDs.")
    tokenizer = TiktokenTokenizer()
    rows = [evaluate_case(case, tokenizer) for case in cases]
    summaries = {
        name: summarize([row["strategies"][name] for row in rows])
        for name in STRATEGIES
    }
    paired = [
        row
        for row in rows
        if all(
            row["strategies"][name]["projected_net_tokens_saved"] is not None
            for name in STRATEGIES
        )
    ]
    baseline_calls = summaries["always_llm_mock"]["mock_calls"]
    avoided = baseline_calls - summaries["adaptive"]["mock_calls"]
    return {
        "dataset_version": "phase6-synthetic-v1",
        "mode": "offline_scripted_mock",
        "limitations": [
            "No real model generation, network latency, or actual API charges.",
            "Cases and expected decisions are synthetic and implementation-aware.",
            "Reuse projections assume one optimization followed by the declared number of downstream uses.",
            "Token estimates use a shared tokenizer and synthetic usage; providers may tokenize differently.",
            "Unsafe selection counts concern labeled scripted LLM candidates, not all possible intent failures.",
            "Comparable net totals use the same scenarios with known usage for every strategy.",
        ],
        "scenario_count": len(rows),
        "route_matches": sum(row["route_matches_expectation"] for row in rows),
        "selection_matches": sum(row["selection_matches_expectation"] for row in rows),
        "mock_calls_avoided_vs_always_llm": avoided,
        "mock_calls_avoided_percent": round(100 * avoided / baseline_calls, 2)
        if baseline_calls
        else None,
        "routing_reasons": dict(
            Counter(row["adaptive_explanation"]["routing_reason"] for row in rows)
        ),
        "selection_reasons": dict(
            Counter(row["adaptive_explanation"]["selection_reason"] for row in rows)
        ),
        "summary": summaries,
        "paired_known_net": {
            "scenario_count": len(paired),
            "projected_net_tokens_saved": {
                name: sum(
                    row["strategies"][name]["projected_net_tokens_saved"]
                    for row in paired
                )
                for name in STRATEGIES
            },
        },
        "cases": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results/adaptive_benchmark.json"),
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new --output path.")
    report = run_benchmark()
    print(f"Offline mock scenarios: {report['scenario_count']}")
    print(
        f"Expected routing/selection matches: {report['route_matches']}/{report['selection_matches']}"
    )
    print(
        f"Mock calls avoided: {report['mock_calls_avoided_vs_always_llm']} ({report['mock_calls_avoided_percent']}%)"
    )
    print("\nStrategy                  Calls   Accepted LLM  Unknown net  Paired net")
    for name, summary in report["summary"].items():
        print(
            f"{name:25} {summary['mock_calls']:5} {summary['llm_rewrites_selected']:14} {summary['unknown_net_scenarios']:12} {report['paired_known_net']['projected_net_tokens_saved'][name]:11}"
        )
    for row in report["cases"]:
        if not (
            row["route_matches_expectation"] and row["selection_matches_expectation"]
        ):
            print(
                "Expectation mismatch:",
                row["case_id"],
                row["adaptive_explanation"]["routing_reason"],
                row["adaptive_explanation"]["selection_reason"],
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"Results saved to: {args.output}")
    return (
        0
        if report["route_matches"]
        == report["selection_matches"]
        == report["scenario_count"]
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
