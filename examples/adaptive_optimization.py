"""Run a local-only example and a scripted reuse example without any API calls."""

import json

from promptopt import AdaptiveConfig, AdaptiveOptimizer, LLMUsage
from promptopt.providers import MockLLMProvider


def main():
    prompt = "Could you please implement breadth-first search."

    local = AdaptiveOptimizer().optimize(prompt)
    print("LOCAL ONLY:", local.optimized_prompt)
    print(json.dumps(local.explain(), indent=2))

    # Deliberately permissive reuse settings for demonstrating the LLM path.
    # The mock response/usage are hand-written, not actual provider measurements.
    provider = MockLLMProvider(
        response_content=json.dumps({"optimized_prompt": "Implement BFS."}),
        usage=LLMUsage(input_tokens=500, output_tokens=20, cost_usd=0),
    )
    result = AdaptiveOptimizer(
        config=AdaptiveConfig(
            allow_llm=True,
            min_llm_prompt_tokens=1,
            expected_uses=1000,
            max_llm_output_tokens=100,
            llm_timeout_seconds=5,
        ),
        provider=provider,
    ).optimize(prompt)
    print("\nSIMULATED REUSE:", result.optimized_prompt)
    print(json.dumps(result.explain(), indent=2))
    print("Mock provider calls:", provider.call_count)


if __name__ == "__main__":
    main()
