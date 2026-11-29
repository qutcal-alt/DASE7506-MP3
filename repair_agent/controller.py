"""A bounded Perceive-Plan-Act loop driven by real check feedback.

Runtime input is observation only. The only file we read is the explicitly
provided configuration. We do not read benchmark files, grading references,
fingerprints, extra databases, or the public hint cache ourselves.
"""
from dataclasses import dataclass, fields
import json
from pathlib import Path

from .candidates import candidate_pool, sql_key


@dataclass(frozen=True)
class Config:
    use_hints: bool = True
    verify_candidates: bool = True
    rank_by_consensus: bool = True
    collect_schema: bool = False
    collect_retrieval: bool = False
    enable_repairs: bool = False
    enable_schema_repairs: bool = False
    enable_relational_repairs: bool = False
    use_local_model: bool = False
    model_on_public_match: bool = False
    model_on_empty_match: bool = False
    max_model_generations: int = 1
    model_retrieval_retry: bool = False
    align_public_outputs: bool = False
    review_foreign_keys: bool = False
    ground_text_values: bool = False
    guard_join_repairs: bool = False
    refine_schema_bindings: bool = False
    schema_value_grounding: bool = False
    model_sampling_retry: bool = False
    repair_literal_types: bool = False
    guard_model_review: bool = False
    review_quantifiers: bool = False
    bind_public_projection: bool = False
    review_join_multiplicity: bool = False
    repair_set_intent: bool = False
    review_join_relevance: bool = False
    review_simple_multiplicity: bool = False
    review_parent_aggregates: bool = False
    review_text_case: bool = False
    review_count_relation: bool = False


def load_config(checkpoint=None):
    if checkpoint is None:
        return Config()
    raw = json.loads(Path(checkpoint).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) - {f.name for f in fields(Config)}:
        raise ValueError("Unknown agent configuration fields")
    for name, value in raw.items():
        if name == "max_model_generations":
            if type(value) is not int or not 1 <= value <= 6:
                raise ValueError("max_model_generations must be an integer from 1 to 6")
        elif type(value) is not bool:
            raise ValueError("Agent feature flags must be boolean")
    return Config(**raw)


class RepairAgent:
    def __init__(self, config=None):
        self.config = config or Config()

    def act(self, observation):
        original = observation["issue_sql"]
        history = observation["history"]
        remaining = observation["remaining"]
        original_key = sql_key(original) or "original-invalid:" + original
        checks = {}
        suggestions = []
        used_tools = set()
        original_checked = False
        for event in history:
            tool = event["tool"]
            used_tools.add(tool)
            if tool == "check":
                key = sql_key(event["sql"]) or "original-invalid:" + event["sql"]
                checks[key] = event["observation"]
                original_checked |= event["sql"] == original
            elif tool == "repair_hint":
                suggestions = event["observation"]
        pool = candidate_pool(original, suggestions)

        def submit_best():
            def rank(candidate):
                feedback = checks.get(candidate.key, {})
                matched = bool(feedback.get("matches_example"))
                ok = bool(feedback.get("ok"))
                # Successful public checks dominate votes. Consensus is only a
                # tie-breaker, because agreeing cached outputs can still be wrong.
                preference = candidate.votes if self.config.rank_by_consensus else int(candidate.from_hint)
                return matched, ok, preference, int(candidate.from_hint), -candidate.index
            checked = [candidate for candidate in pool if candidate.key in checks]
            eligible = checked if self.config.verify_candidates and checked else pool
            return {"tool": "submit", "sql": max(eligible, key=rank).sql}

        if remaining <= 0:
            return submit_best()
        if not original_checked:
            return {"tool": "check", "sql": original}
        if not self.config.use_hints:
            return {"tool": "submit", "sql": original}
        if "repair_hint" not in used_tools:
            return {"tool": "repair_hint"}
        # These two instrumentation options are used only in the training probe.
        # The initial production controller does not spend calls on unused data.
        if self.config.collect_schema and "schema" not in used_tools:
            return {"tool": "schema"}
        if self.config.collect_retrieval and "retrieve" not in used_tools:
            query = observation["task"]["question"] + " " + original
            return {"tool": "retrieve", "query": query[:2000]}
        if self.config.verify_candidates:
            for candidate in pool:
                if candidate.key not in checks:
                    return {"tool": "check", "sql": candidate.sql}
            return submit_best()
        # Controlled ablation: retain the original on public success; otherwise
        # submit a hint without checking it. This uses initial feedback only.
        if checks[original_key].get("matches_example"):
            return {"tool": "submit", "sql": original}
        hints = [candidate for candidate in pool if candidate.from_hint]
        if hints:
            def unchecked_rank(candidate):
                return (candidate.votes if self.config.rank_by_consensus else 0), -candidate.index
            return {"tool": "submit", "sql": max(hints, key=unchecked_rank).sql}
        return {"tool": "submit", "sql": original}
