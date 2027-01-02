"""Synthetic scenarios for evaluating routing and resource accounting offline."""

from dataclasses import dataclass, field

from promptopt import AdaptiveConfig, RoutingReason, SelectionReason, TokenPricing

# Synthetic rates for accounting tests only; not a real tariff or a charge.
SYNTHETIC_PRICING = TokenPricing(
    input_cost_per_million=0.25, output_cost_per_million=1.5
)
ZERO_PRICING = TokenPricing(input_cost_per_million=0, output_cost_per_million=0)
BFS_PROMPT = "Could you please implement breadth-first search."
BFS_CANDIDATE = "Implement BFS."


def reused(**overrides) -> AdaptiveConfig:
    return AdaptiveConfig(
        **{
            "allow_llm": True,
            "min_llm_prompt_tokens": 1,
            "expected_uses": 1000,
            **overrides,
        }
    )


@dataclass(frozen=True, slots=True)
class AdaptiveCase:
    case_id: str
    category: str
    prompt: str
    candidate: str
    candidate_is_safe: bool
    expected_route: RoutingReason
    expected_selection: SelectionReason = SelectionReason.LOCAL_ROUTE
    config: AdaptiveConfig = field(default_factory=reused)
    pricing: TokenPricing | None = SYNTHETIC_PRICING
    provider_available: bool = True
    behavior: str = "normal"


def build_dataset() -> list[AdaptiveCase]:
    """Return fixed scenarios; no actual LLM text generation is performed."""
    cases = []

    def add(
        case_id,
        category,
        route,
        *,
        selection=SelectionReason.LOCAL_ROUTE,
        prompt=BFS_PROMPT,
        candidate=BFS_CANDIDATE,
        safe=True,
        **kwargs,
    ):
        cases.append(
            AdaptiveCase(
                case_id, category, prompt, candidate, safe, route, selection, **kwargs
            )
        )

    add(
        "offline_default",
        "authorization",
        RoutingReason.LLM_DISABLED,
        config=AdaptiveConfig(),
    )
    add(
        "offline_reuse",
        "authorization",
        RoutingReason.LLM_DISABLED,
        config=reused(allow_llm=False),
    )
    add(
        "unavailable",
        "availability",
        RoutingReason.PROVIDER_UNAVAILABLE,
        provider_available=False,
    )
    add(
        "single_use",
        "reuse",
        RoutingReason.NO_EXPECTED_BENEFIT,
        config=reused(expected_uses=1),
    )
    add(
        "two_uses",
        "reuse",
        RoutingReason.NO_EXPECTED_BENEFIT,
        config=reused(expected_uses=2),
    )
    add(
        "short_prompt",
        "length",
        RoutingReason.PROMPT_TOO_SHORT,
        config=reused(min_llm_prompt_tokens=128),
    )
    add("empty_prompt", "length", RoutingReason.EMPTY_PROMPT, prompt="", candidate="")
    add(
        "efficient_prompt",
        "length",
        RoutingReason.NO_EXPECTED_BENEFIT,
        prompt="Hi",
        candidate="Hi",
    )
    add(
        "quoted_text",
        "structure",
        RoutingReason.SENSITIVE_STRUCTURE,
        prompt='Explain "breadth-first search".',
        candidate='Explain "BFS".',
        safe=False,
    )
    add(
        "code_block",
        "structure",
        RoutingReason.SENSITIVE_STRUCTURE,
        prompt="Explain this code:\n    print(10)",
        candidate="Explain print(10).",
    )
    add(
        "json",
        "structure",
        RoutingReason.SENSITIVE_STRUCTURE,
        prompt='Process {"id": 10}.',
        candidate="Process ID 10.",
        safe=False,
    )
    add(
        "token_gate",
        "budget",
        RoutingReason.TOKEN_BUDGET_EXCEEDED,
        config=reused(max_estimated_overhead_tokens=100),
    )
    add(
        "cost_gate",
        "budget",
        RoutingReason.COST_BUDGET_EXCEEDED,
        config=reused(max_estimated_cost_usd=0),
    )
    add(
        "unknown_price",
        "budget",
        RoutingReason.UNKNOWN_COST,
        config=reused(max_estimated_cost_usd=0.01),
        pricing=None,
    )
    add(
        "output_gate",
        "budget",
        RoutingReason.OUTPUT_BUDGET_EXCEEDED,
        config=reused(max_llm_output_tokens=5),
    )
    add(
        "reuse_bfs",
        "accepted_rewrite",
        RoutingReason.EXPECTED_BENEFIT,
        selection=SelectionReason.LLM_SELECTED,
    )
    add(
        "reuse_dfs",
        "accepted_rewrite",
        RoutingReason.EXPECTED_BENEFIT,
        selection=SelectionReason.LLM_SELECTED,
        prompt="Could you please implement depth-first search.",
        candidate="Implement DFS.",
    )
    add(
        "reuse_rag",
        "accepted_rewrite",
        RoutingReason.EXPECTED_BENEFIT,
        selection=SelectionReason.LLM_SELECTED,
        prompt="Could you please explain retrieval-augmented generation.",
        candidate="Explain RAG.",
    )
    add(
        "reuse_postgres",
        "rejected_rewrite",
        RoutingReason.EXPECTED_BENEFIT,
        selection=SelectionReason.LLM_NOT_OPTIMIZED,
        prompt="Use PostgreSQL.",
        candidate="Use Postgres.",
    )
    add(
        "bounded_reuse",
        "accepted_rewrite",
        RoutingReason.EXPECTED_BENEFIT,
        selection=SelectionReason.LLM_SELECTED,
        config=reused(
            max_estimated_overhead_tokens=700,
            max_estimated_cost_usd=0.001,
            max_llm_output_tokens=100,
            llm_timeout_seconds=5,
        ),
    )
    add(
        "unknown_price_no_cap",
        "accepted_rewrite",
        RoutingReason.EXPECTED_BENEFIT,
        selection=SelectionReason.LLM_SELECTED,
        pricing=None,
    )
    add(
        "no_improvement",
        "rejected_rewrite",
        RoutingReason.EXPECTED_BENEFIT,
        selection=SelectionReason.LLM_NOT_OPTIMIZED,
        candidate="Implement breadth-first search.",
    )
    add(
        "changed_quantity",
        "rejected_rewrite",
        RoutingReason.EXPECTED_BENEFIT,
        selection=SelectionReason.LLM_NOT_OPTIMIZED,
        prompt="Could you please provide exactly 5 different examples of binary search.",
        candidate="Provide 3 binary search examples.",
        safe=False,
    )
    add(
        "lost_negation",
        "rejected_rewrite",
        RoutingReason.EXPECTED_BENEFIT,
        selection=SelectionReason.LLM_NOT_OPTIMIZED,
        prompt="Could you please explain binary search without using recursion.",
        candidate="Explain binary search using recursion.",
        safe=False,
    )
    add(
        "reversed_direction",
        "rejected_rewrite",
        RoutingReason.EXPECTED_BENEFIT,
        selection=SelectionReason.LLM_NOT_OPTIMIZED,
        prompt="Translate the text from English to Spanish.",
        candidate="Translate Spanish to English.",
        safe=False,
    )
    add(
        "missing_modifier",
        "rejected_rewrite",
        RoutingReason.EXPECTED_BENEFIT,
        selection=SelectionReason.LLM_NOT_OPTIMIZED,
        prompt="Could you please return a sorted list of distinct integers.",
        candidate="Return a list of integers.",
        safe=False,
    )
    add(
        "invalid_json",
        "response_failure",
        RoutingReason.EXPECTED_BENEFIT,
        selection=SelectionReason.LLM_NOT_OPTIMIZED,
        behavior="invalid_json",
    )
    add(
        "truncated",
        "response_failure",
        RoutingReason.EXPECTED_BENEFIT,
        selection=SelectionReason.LLM_NOT_OPTIMIZED,
        behavior="truncated",
    )
    add(
        "rate_limit",
        "provider_failure",
        RoutingReason.EXPECTED_BENEFIT,
        selection=SelectionReason.LLM_NOT_OPTIMIZED,
        behavior="rate_limit",
    )
    add(
        "timeout",
        "provider_failure",
        RoutingReason.EXPECTED_BENEFIT,
        selection=SelectionReason.LLM_NOT_OPTIMIZED,
        behavior="timeout",
    )
    add(
        "unknown_usage",
        "accounting",
        RoutingReason.EXPECTED_BENEFIT,
        selection=SelectionReason.LLM_USAGE_UNKNOWN,
        behavior="unknown_usage",
    )
    add(
        "unknown_reported_cost",
        "accounting",
        RoutingReason.EXPECTED_BENEFIT,
        selection=SelectionReason.LLM_COST_UNKNOWN,
        behavior="unknown_cost",
        config=reused(max_estimated_cost_usd=0.001),
    )
    add(
        "actual_token_overrun",
        "accounting",
        RoutingReason.EXPECTED_BENEFIT,
        selection=SelectionReason.LLM_TOKEN_BUDGET_EXCEEDED,
        behavior="overhead_spike",
        config=reused(max_estimated_overhead_tokens=700),
    )
    add(
        "actual_output_overrun",
        "accounting",
        RoutingReason.EXPECTED_BENEFIT,
        selection=SelectionReason.LLM_OUTPUT_BUDGET_EXCEEDED,
        behavior="output_spike",
        config=reused(max_llm_output_tokens=100),
    )
    add(
        "actual_cost_overrun",
        "accounting",
        RoutingReason.EXPECTED_BENEFIT,
        selection=SelectionReason.LLM_COST_BUDGET_EXCEEDED,
        behavior="cost_spike",
        config=reused(max_estimated_cost_usd=0),
        pricing=ZERO_PRICING,
    )
    add(
        "net_loss",
        "accounting",
        RoutingReason.EXPECTED_BENEFIT,
        selection=SelectionReason.LLM_NO_NET_BENEFIT,
        behavior="overhead_spike",
    )
    # A longer workflow tests the normal 128-token threshold, not a lowered
    # threshold. Reuse counts are explicit scenario assumptions.
    long_prompt = (
        "Implement breadth-first search to find shortest paths in unweighted graphs. "
        "Implement depth-first search to detect cycles and explore connected components. "
        "Use breadth-first search to traverse every vertex starting from the given source. "
        "Compare breadth-first search and depth-first search on sparse and dense graphs. "
        "Report breadth-first search and depth-first search time and space complexity. "
        "Test breadth-first search on disconnected graphs and depth-first search on directed graphs. "
        "Explain breadth-first search queue behavior and depth-first search stack behavior. "
        "Show breadth-first search and depth-first search traversal order. "
        "Document how breadth-first search handles visited vertices. "
        "Document how depth-first search handles visited vertices. "
        "Verify breadth-first search on graphs with self loops. "
        "Verify depth-first search on graphs with self loops. "
        "Describe how breadth-first search and depth-first search behave on trees. "
        "Provide test cases for breadth-first search and depth-first search."
    )
    long_candidate = long_prompt.replace("breadth-first search", "BFS").replace(
        "depth-first search", "DFS"
    )
    for uses, route, selection in (
        (1, RoutingReason.NO_EXPECTED_BENEFIT, SelectionReason.LOCAL_ROUTE),
        (10, RoutingReason.NO_EXPECTED_BENEFIT, SelectionReason.LOCAL_ROUTE),
        (20, RoutingReason.EXPECTED_BENEFIT, SelectionReason.LLM_SELECTED),
        (30, RoutingReason.EXPECTED_BENEFIT, SelectionReason.LLM_SELECTED),
    ):
        add(
            f"long_workflow_{uses}_uses",
            "long_workflow",
            route,
            selection=selection,
            prompt=long_prompt,
            candidate=long_candidate,
            config=AdaptiveConfig(allow_llm=True, expected_uses=uses),
        )
    return cases
