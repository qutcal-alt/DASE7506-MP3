"""Small AST edits supported by public output structure and execution feedback.

No benchmark files, fingerprints, task IDs or database connections are used.
Every proposal must still be checked through an official action.
"""
from dataclasses import dataclass
import re

import sqlglot
from sqlglot import exp

from .candidates import sql_key


@dataclass(frozen=True)
class Proposal:
    sql: str
    reason: str
    priority: int


def normalized_label(value):
    return re.sub(r'[\s`"\[\]]+', '', value).casefold()


def unalias(expression):
    return expression.this if isinstance(expression, exp.Alias) else expression


def resolve_removed_aliases(tree, old_expressions):
    """An ORDER BY alias must survive when its output column is removed."""
    kept = {e.alias.casefold() for e in tree.expressions if e.alias}
    aliases = {e.alias.casefold(): e.this for e in old_expressions
               if isinstance(e, exp.Alias) and e.alias.casefold() not in kept}
    for name in ("order", "having", "group"):
        clause = tree.args.get(name)
        if clause is not None:
            def replace(node):
                if isinstance(node, exp.Column) and not node.table and node.name.casefold() in aliases:
                    return aliases[node.name.casefold()].copy()
                return node
            tree.set(name, clause.transform(replace))


def projection_proposal(tree, feedback, example):
    targets = example.get("columns", [])
    current = tree.expressions
    if not targets or not current or any(isinstance(unalias(e), exp.Star) for e in current):
        return None
    labels = feedback.get("columns", [])
    mapped, used = [], set()
    for target in targets:
        normalized = normalized_label(target)
        options = []
        for i, expression in enumerate(current):
            if i in used:
                continue
            inner = unalias(expression)
            names = [expression.alias_or_name, inner.sql(dialect="sqlite")]
            if i < len(labels):
                names.append(labels[i])
            if isinstance(inner, exp.Column):
                names.append(inner.name)
            score = 100 if normalized in {normalized_label(n) for n in names if n} else 0
            if not score and isinstance(inner, exp.AggFunc):
                # Public result labels may spell COUNT(*) while a draft uses
                # COUNT(non-null-key) or an arbitrary aggregate alias.
                function = inner.sql_name().casefold()
                if normalized.startswith(function + "("):
                    score = 50
            if score:
                options.append((score, -i, i))
        if options:
            index = max(options)[2]
            used.add(index)
            mapped.append(current[index].copy())
            continue
        # COUNT(*) is a well-defined output, even if the draft omitted it.
        # Only synthesize it in an existing grouped/aggregate query.
        if normalized == "count(*)" and (tree.args.get("group") or any(isinstance(unalias(e), exp.AggFunc) for e in current)):
            mapped.append(exp.Count(this=exp.Star()))
            continue
        return None
    result = tree.copy()
    result.set("expressions", mapped)
    resolve_removed_aliases(result, current)
    return result


def propose_basic(sql, feedback, example, question=""):
    if not feedback.get("ok") or feedback.get("matches_example"):
        return []
    key = sql_key(sql)
    if key is None:
        return []
    tree = sqlglot.parse_one(sql, read="sqlite")
    if not isinstance(tree, exp.Select):
        return []
    proposals = []
    seen = {key}

    def add(candidate, reason, priority):
        text = candidate.sql(dialect="sqlite")
        candidate_key = sql_key(text)
        if candidate_key is not None and candidate_key not in seen:
            seen.add(candidate_key)
            proposals.append(Proposal(text, reason, priority))

    projection = projection_proposal(tree, feedback, example)
    if projection is not None:
        add(projection, "align_public_output_columns", 100)

    count = feedback.get("row_count", 0)
    expected_count = example.get("row_count", 0)
    rows = feedback.get("rows", [])
    duplicates = len({tuple(row) for row in rows}) < len(rows)
    if count > expected_count and duplicates and not tree.args.get("distinct"):
        result = tree.copy()
        result.set("distinct", exp.Distinct())
        add(result, "remove_observed_duplicate_rows", 90)
    if count < expected_count and tree.args.get("distinct"):
        result = tree.copy()
        result.set("distinct", None)
        add(result, "restore_result_multiplicity", 90)

    # Public column labels are a useful clue to COUNT(*) versus COUNT(DISTINCT).
    targets = example.get("columns", [])
    if len(targets) == len(tree.expressions):
        result = tree.copy()
        changed = False
        for target, expression in zip(targets, result.expressions):
            inner = unalias(expression)
            if normalized_label(target) == "count(*)" and isinstance(inner, exp.Count) and not isinstance(inner.this, exp.Star):
                replacement = exp.Count(this=exp.Star())
                if isinstance(expression, exp.Alias):
                    expression.set("this", replacement)
                else:
                    expression.replace(replacement)
                changed = True
        if changed:
            add(result, "align_count_semantics", 75)

    # A common top-k mistake: sorting raw values instead of sums per entity.
    order = tree.args.get("order")
    if (tree.args.get("limit") and order and not tree.args.get("group")
            and all(isinstance(unalias(e), exp.Column) for e in tree.expressions)
            and all(isinstance(e.this, exp.Column) for e in order.expressions)
            and re.search(r"\b(most|least|highest|lowest|largest|smallest|total)\b", question, re.I)):
        projected = {unalias(e).sql().casefold() for e in tree.expressions}
        if all(e.this.sql().casefold() not in projected for e in order.expressions):
            result = tree.copy()
            result.set("group", exp.Group(expressions=[unalias(e).copy() for e in tree.expressions]))
            for ordered in result.args["order"].expressions:
                ordered.set("this", exp.Sum(this=ordered.this.copy()))
            add(result, "aggregate_before_top_k", 55)

    where = tree.args.get("where")
    if where and expected_count > 0:
        result = tree.copy()
        changed = False
        for predicate in result.args["where"].find_all(exp.EQ, exp.NEQ, exp.In):
            column = predicate.this
            literals = predicate.expressions if isinstance(predicate, exp.In) else [predicate.expression]
            if isinstance(column, exp.Column) and literals and all(isinstance(v, exp.Literal) and v.is_string for v in literals):
                predicate.set("this", exp.Collate(this=column.copy(), expression=exp.Var(this="NOCASE")))
                changed = True
        if changed:
            add(result, "case_insensitive_literal_filter", 30)
    return proposals
