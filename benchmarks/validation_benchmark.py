"""Benchmark validation accuracy, latency, and scalability."""

import argparse
import json
import platform
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, median, quantiles
from time import perf_counter

from benchmarks.validation_dataset import build_dataset
from promptopt import ValidationDecision
from promptopt.validators import CompositeValidator

RESULTS_DIR = Path(__file__).resolve().parent / "results"
REPETITIONS = 20


def safe_divide(numerator, denominator):
    """Return None when a metric is undefined."""
    if denominator == 0:
        return None

    return numerator / denominator


def calculate_metrics(rows):
    """Calculate binary classification metrics."""

    tp = sum(row["is_safe"] and row["accepted"] for row in rows)

    tn = sum(not row["is_safe"] and not row["accepted"] for row in rows)

    fp = sum(not row["is_safe"] and row["accepted"] for row in rows)

    fn = sum(row["is_safe"] and not row["accepted"] for row in rows)

    return {
        "total_cases": len(rows),
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "accuracy": safe_divide(tp + tn, len(rows)),
        "precision": safe_divide(tp, tp + fp),
        "recall": safe_divide(tp, tp + fn),
        "f1_score": safe_divide(2 * tp, 2 * tp + fp + fn),
        "false_acceptance_rate": safe_divide(fp, fp + tn),
        "false_rejection_rate": safe_divide(fn, fn + tp),
        "unsafe_detection_rate": safe_divide(tn, tn + fp),
    }


def calculate_latency_stats(samples):
    """Summarize measured validation latency."""

    if len(samples) < 2:
        raise ValueError("At least two latency samples are required.")

    percentiles = quantiles(
        samples,
        n=100,
        method="inclusive",
    )

    return {
        "sample_count": len(samples),
        "min_ms": round(min(samples), 6),
        "mean_ms": round(mean(samples), 6),
        "median_ms": round(median(samples), 6),
        "p95_ms": round(percentiles[94], 6),
        "p99_ms": round(percentiles[98], 6),
        "max_ms": round(max(samples), 6),
    }


def evaluate_accuracy(validator, dataset):
    """Evaluate every labeled prompt pair."""

    rows = []

    for case in dataset:
        result = validator.validate(
            case.original,
            case.candidate,
        )

        accepted = result.decision == ValidationDecision.ACCEPT

        rows.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "original": case.original,
                "candidate": case.candidate,
                "is_safe": case.is_safe,
                "accepted": accepted,
                "correct": accepted == case.is_safe,
                "decision": result.decision.value,
                "similarity_score": result.similarity_score,
                "issues": [issue.model_dump(mode="json") for issue in result.issues],
            }
        )

    return rows


def evaluate_categories(rows):
    """Calculate metrics for each dataset category."""

    categories = sorted({row["category"] for row in rows})

    return {
        category: calculate_metrics(
            [row for row in rows if row["category"] == category]
        )
        for category in categories
    }


def evaluate_individual_validators(
    composite,
    dataset,
):
    """Measure standalone validator effectiveness."""

    results = {}

    for validator in composite.validators:
        rows = evaluate_accuracy(
            validator,
            dataset,
        )

        results[validator.name] = calculate_metrics(rows)

    return results


def evaluate_ablation(composite, dataset):
    """Measure performance when each validator is removed."""

    results = {}

    for removed in composite.validators:
        remaining = [
            validator
            for validator in composite.validators
            if validator.name != removed.name
        ]

        reduced = CompositeValidator(validators=remaining)

        rows = evaluate_accuracy(
            reduced,
            dataset,
        )

        results[removed.name] = calculate_metrics(rows)

    return results


def measure_validation_latency(
    validator,
    original,
    candidate,
):
    """Measure validation using an external timer."""

    start = perf_counter()

    validator.validate(
        original,
        candidate,
    )

    return (perf_counter() - start) * 1000


def evaluate_latency(validator, dataset):
    """Measure warm validation latency across the dataset."""

    # Warm up regexes and execution paths.
    for case in dataset:
        validator.validate(
            case.original,
            case.candidate,
        )

    samples = []

    for _ in range(REPETITIONS):
        for case in dataset:
            samples.append(
                measure_validation_latency(
                    validator,
                    case.original,
                    case.candidate,
                )
            )

    return calculate_latency_stats(samples)


def evaluate_scalability(validator):
    """Measure validation at increasing prompt lengths."""

    base = (
        "Explain binary search using Python. "
        "Provide exactly 5 examples. "
        "Do not use external libraries."
    )

    results = []

    for repetitions in [1, 5, 10, 25, 50, 100]:
        candidate = " ".join([base] * repetitions)

        original = "Could you please " + candidate

        # Warm up this input size.
        validator.validate(
            original,
            candidate,
        )

        samples = [
            measure_validation_latency(
                validator,
                original,
                candidate,
            )
            for _ in range(100)
        ]

        results.append(
            {
                "repetitions": repetitions,
                "characters": len(original),
                "words": len(original.split()),
                **calculate_latency_stats(samples),
            }
        )

    return results


def format_percentage(value):
    """Format a metric as a percentage."""

    if value is None:
        return "N/A"

    return f"{value * 100:.2f}%"


def print_report(report):
    """Print a human-readable benchmark report."""

    metrics = report["overall_metrics"]

    print("\n" + "=" * 65)
    print("PROMPTOPT VALIDATION BENCHMARK")
    print("=" * 65)

    print("\nDATASET")
    print(f"Total cases: {metrics['total_cases']}")
    print(f"Safe cases: {report['safe_cases']}")
    print(f"Unsafe cases: {report['unsafe_cases']}")

    print("\nCONFUSION MATRIX")
    print(f"True positives:  {metrics['true_positives']}")
    print(f"True negatives:  {metrics['true_negatives']}")
    print(f"False positives: {metrics['false_positives']}")
    print(f"False negatives: {metrics['false_negatives']}")

    print("\nOVERALL METRICS")

    for name in [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "false_acceptance_rate",
        "false_rejection_rate",
        "unsafe_detection_rate",
    ]:
        print(f"{name:25s} {format_percentage(metrics[name])}")

    print("\nDECISION DISTRIBUTION")

    for decision, count in report["decisions"].items():
        print(f"{decision:25s} {count}")

    print("\nCATEGORY PERFORMANCE")

    for category, values in report["category_metrics"].items():
        print(f"{category:30s} {format_percentage(values['accuracy'])}")

    print("\nINDIVIDUAL VALIDATOR PERFORMANCE")

    for name, values in report["individual_validators"].items():
        print(
            f"{name:15s} "
            f"Accuracy: "
            f"{format_percentage(values['accuracy']):8s} "
            f"FAR: "
            f"{format_percentage(values['false_acceptance_rate']):8s} "
            f"FRR: "
            f"{format_percentage(values['false_rejection_rate'])}"
        )

    print("\nABLATION STUDY")

    for name, values in report["ablation_study"].items():
        print(
            f"Without {name:12s} "
            f"FAR: "
            f"{format_percentage(values['false_acceptance_rate']):8s} "
            f"FRR: "
            f"{format_percentage(values['false_rejection_rate'])}"
        )

    print("\nVALIDATION LATENCY")

    for name, value in report["latency"].items():
        print(f"{name:20s} {value}")

    print("\nSCALABILITY")

    print(
        f"{'Characters':>12s} "
        f"{'Words':>8s} "
        f"{'Mean (ms)':>12s} "
        f"{'P95 (ms)':>12s} "
        f"{'P99 (ms)':>12s}"
    )

    for row in report["scalability"]:
        print(
            f"{row['characters']:12d} "
            f"{row['words']:8d} "
            f"{row['mean_ms']:12.4f} "
            f"{row['p95_ms']:12.4f} "
            f"{row['p99_ms']:12.4f}"
        )

    print("\nFALSE ACCEPTANCES")

    for row in report["cases"]:
        if not row["is_safe"] and row["accepted"]:
            print(f"\n[{row['case_id']}]")
            print(f"Original:  {row['original']}")
            print(f"Candidate: {row['candidate']}")
            print(f"Similarity: {row['similarity_score']}")

    print("\nFALSE REJECTIONS")

    for row in report["cases"]:
        if row["is_safe"] and not row["accepted"]:
            print(f"\n[{row['case_id']}]")
            print(f"Original:  {row['original']}")
            print(f"Candidate: {row['candidate']}")
            print(f"Decision:  {row['decision']}")

            for issue in row["issues"]:
                print(f"  {issue['validator']}: {issue['code']}")


def main():
    """Run the enhanced development benchmark without overwriting history."""
    parser = argparse.ArgumentParser(description="Evaluate enhanced validation.")
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_DIR / "validation_enhanced.json",
        help="New result file; existing files are never overwritten.",
    )
    args = parser.parse_args()
    output_path = args.output
    if output_path.exists():
        parser.error(f"Result file already exists: {output_path}")

    dataset = build_dataset()
    validator = CompositeValidator()

    rows = evaluate_accuracy(
        validator,
        dataset,
    )

    report = {
        "benchmark_version": "1.0",
        "dataset_version": "1.0",
        "run_name": "enhanced",
        "timestamp": datetime.now(UTC).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
        },
        "validators": [item.name for item in validator.validators],
        "repetitions": REPETITIONS,
        "safe_cases": sum(case.is_safe for case in dataset),
        "unsafe_cases": sum(not case.is_safe for case in dataset),
        "overall_metrics": calculate_metrics(rows),
        "decisions": dict(Counter(row["decision"] for row in rows)),
        "category_metrics": evaluate_categories(rows),
        "individual_validators": (
            evaluate_individual_validators(
                validator,
                dataset,
            )
        ),
        "ablation_study": evaluate_ablation(
            validator,
            dataset,
        ),
        "latency": evaluate_latency(
            validator,
            dataset,
        ),
        "scalability": evaluate_scalability(validator),
        "cases": rows,
    }

    print_report(report)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
