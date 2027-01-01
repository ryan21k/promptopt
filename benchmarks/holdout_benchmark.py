"""Evaluate the intent validator against held-out prompt pairs."""

import argparse
import json
import platform
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from benchmarks.validation_benchmark import (
    calculate_metrics,
    evaluate_accuracy,
    evaluate_categories,
    evaluate_latency,
    format_percentage,
)
from benchmarks.validation_dataset import build_dataset
from benchmarks.validation_holdout import (
    HOLDOUT_VERSION,
    build_holdout_dataset,
)
from promptopt.validators import CompositeValidator

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def verify_dataset(dataset):
    """Verify dataset integrity before evaluation."""

    if len(dataset) != 100:
        raise ValueError("Expected exactly 100 held-out cases.")

    safe_count = sum(case.is_safe for case in dataset)

    if safe_count != 50:
        raise ValueError("Expected 50 safe and 50 unsafe cases.")

    case_ids = [case.case_id for case in dataset]

    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Duplicate case IDs detected.")

    holdout_pairs = {(case.original, case.candidate) for case in dataset}

    if len(holdout_pairs) != len(dataset):
        raise ValueError("Duplicate held-out prompt pairs detected.")

    development_pairs = {(case.original, case.candidate) for case in build_dataset()}

    if holdout_pairs & development_pairs:
        raise ValueError("Held-out dataset overlaps with development dataset.")

    categories = Counter(case.category for case in dataset)

    if len(categories) != 10:
        raise ValueError("Expected exactly 10 categories.")

    if any(count != 10 for count in categories.values()):
        raise ValueError("Expected exactly 10 cases per category.")

    for case in dataset:
        if not case.original.strip():
            raise ValueError(f"Empty original: {case.case_id}")

        if not case.candidate.strip():
            raise ValueError(f"Empty candidate: {case.case_id}")

        if case.original == case.candidate:
            raise ValueError(f"Identical prompts: {case.case_id}")


def print_summary(report):
    """Display aggregate held-out evaluation results."""

    print("\n" + "=" * 65)
    print("PROMPTOPT HELD-OUT VALIDATION BENCHMARK")
    print("=" * 65)

    print(f"\nRun: {report['run_name']}")
    print(f"Dataset version: {report['dataset_version']}")
    print(f"Safe cases: {report['safe_cases']}")
    print(f"Unsafe cases: {report['unsafe_cases']}")

    metrics = report["overall_metrics"]

    print("\nCONFUSION MATRIX")

    for name in [
        "true_positives",
        "true_negatives",
        "false_positives",
        "false_negatives",
    ]:
        print(f"{name:25s} {metrics[name]}")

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

    print("\nVALIDATION LATENCY")

    for name, value in report["latency"].items():
        print(f"{name:25s} {value}")


def main():
    """Run or verify the held-out benchmark."""

    parser = argparse.ArgumentParser(
        description="Evaluate held-out validation performance."
    )

    parser.add_argument(
        "--run",
        choices=["enhanced"],
        default="enhanced",
        help="Evaluate the current enhanced configuration; baseline is historical.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_DIR / "validation_holdout_enhanced.json",
        help="New result file; existing files are never overwritten.",
    )

    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify dataset integrity without running validation.",
    )

    args = parser.parse_args()

    dataset = build_holdout_dataset()

    verify_dataset(dataset)

    print("Dataset integrity checks passed.")
    print(f"Total cases: {len(dataset)}")
    print(f"Safe cases: {sum(case.is_safe for case in dataset)}")
    print(f"Unsafe cases: {sum(not case.is_safe for case in dataset)}")

    if args.verify_only:
        return

    output_path = args.output

    if output_path.exists():
        raise FileExistsError(
            f"Benchmark already exists: {output_path}. "
            "Preserve or rename the previous result first."
        )

    validator = CompositeValidator()

    rows = evaluate_accuracy(validator, dataset)

    report = {
        "benchmark_version": "1.0",
        "dataset_version": HOLDOUT_VERSION,
        "run_name": args.run,
        "timestamp": datetime.now(UTC).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
        },
        "validators": [item.name for item in validator.validators],
        "safe_cases": sum(case.is_safe for case in dataset),
        "unsafe_cases": sum(not case.is_safe for case in dataset),
        "overall_metrics": calculate_metrics(rows),
        "category_metrics": evaluate_categories(rows),
        "decisions": dict(Counter(row["decision"] for row in rows)),
        "latency": evaluate_latency(
            validator,
            dataset,
        ),
        "cases": rows,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("x", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print_summary(report)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
