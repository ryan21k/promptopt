"""Run a live PromptOpt integration test."""

import os

from dotenv import load_dotenv

from promptopt import LLMOptimizer
from promptopt.providers import LiteLLMProvider


def main() -> None:
    """Execute a live prompt optimization request."""

    load_dotenv()

    model = os.getenv("PROMPTOPT_MODEL")
    api_key = os.getenv("GEMINI_API_KEY")

    if not model:
        raise RuntimeError("PROMPTOPT_MODEL is not configured.")

    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    provider = LiteLLMProvider(
        model=model,
        api_key=api_key,
        temperature=None,
        max_tokens=4096,
        timeout=60.0,
    )

    optimizer = LLMOptimizer(provider=provider)

    prompt = (
        "I was wondering if you could please help me "
        "write a Python function that takes a list of "
        "integers as input and returns the second largest "
        "distinct integer in the list. Please make sure "
        "that the function does not use any external "
        "libraries and that it handles edge cases where "
        "the list contains fewer than two distinct "
        "integers. I would also like you to explain "
        "the time and space complexity of the solution "
        "and provide three example test cases."
    )

    result = optimizer.optimize(prompt)

    print("\n" + "=" * 60)
    print("PROMPTOPT LIVE INTEGRATION TEST")
    print("=" * 60)

    print("\nOriginal prompt:")
    print(result.original_prompt)

    print("\nOptimized prompt:")
    print(result.optimized_prompt)

    print("\n--- Prompt Metrics ---")
    print("Original tokens:", result.metrics.original_tokens)
    print("Optimized tokens:", result.metrics.optimized_tokens)
    print("Gross savings:", result.gross_tokens_saved)
    print(
        "Gross reduction:",
        result.metrics.reduction_percentage,
        "%",
    )

    print("\n--- Resource Accounting ---")
    print("Overhead tokens:", result.optimization_overhead_tokens)
    print("Net savings:", result.net_tokens_saved)
    print("Net reduction:", result.net_reduction_percentage)
    print("Estimated API cost:", result.optimization_cost_usd)
    print("Latency (ms):", result.latency_ms)

    print("\n--- Provider Information ---")
    print("Provider:", result.provider)
    print("Model:", result.model)

    if result.llm_usage is not None:
        print("LLM input tokens:", result.llm_usage.input_tokens)
        print("LLM output tokens:", result.llm_usage.output_tokens)
        print("LLM total tokens:", result.llm_usage.total_tokens)

    print("\n--- Optimization Status ---")
    print("Strategy:", result.strategy)
    print("Was optimized:", result.was_optimized)
    print("Transformations:", result.transformations)
    print("Fallback:", result.fallback_reason)

    print("=" * 60)


if __name__ == "__main__":
    main()
