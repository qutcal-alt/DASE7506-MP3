"""Check explicit public output semantics even when sample values coincide."""
import sqlglot
from sqlglot import exp

from .candidates import sql_key
from .checked_review import CheckedFinalReview
from .repairs import normalized_label, projection_proposal, unalias


def aligned_output(sql, feedback, example):
    if not feedback.get("ok") or not feedback.get("matches_example") or not sql_key(sql):
        return None
    tree = sqlglot.parse_one(sql, read="sqlite")
    if not isinstance(tree, exp.Select):
        return None
    candidate = projection_proposal(tree, feedback, example)
    if candidate is None or len(candidate.expressions) != len(example.get("columns", [])):
        return None
    # COUNT(*) is explicit public task information, not inferred from row values.
    # Keep aliases so ORDER BY alias remains bound to the corrected expression.
    replaced_counts = set()
    for label, expression in zip(example["columns"], candidate.expressions):
        inner = unalias(expression)
        if (normalized_label(label) == "count(*)" and isinstance(inner, exp.Count)
                and not isinstance(inner.this, exp.Star)):
            replaced_counts.add(inner.sql(dialect="sqlite").casefold())
            inner.replace(exp.Count(this=exp.Star()))
    if replaced_counts:
        # A direct ORDER BY of that same output aggregate should change with it;
        # independent aggregates and subqueries keep their original semantics.
        for clause_name in ("order", "having"):
            clause = candidate.args.get(clause_name)
            if clause is not None:
                for node in list(clause.find_all(exp.Count)):
                    if (node.find_ancestor(exp.Select) is candidate
                            and node.sql(dialect="sqlite").casefold() in replaced_counts):
                        node.replace(exp.Count(this=exp.Star()))
    text = candidate.sql(dialect="sqlite")
    key = sql_key(text)
    return text if key and key != sql_key(sql) else None


class OutputAlignmentAgent(CheckedFinalReview):
    def eligible(self, sql, feedback, observation):
        return feedback.get("matches_example")

    def propose(self, sql, feedback, observation, schema):
        return aligned_output(sql, feedback, observation["example"])
