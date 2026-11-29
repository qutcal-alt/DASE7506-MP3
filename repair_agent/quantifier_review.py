"""Use explicit universal comparisons to review scalar subqueries."""
import re

import sqlglot
from sqlglot import exp

from .candidates import sql_key
from .checked_review import CheckedFinalReview
from .schema_repairs import root_tables, column


def quantifier_direction(question):
    higher = re.search(r'\b(greater|higher|larger|more|older)\b[^?.]*\bthan\b[^?.]*\ball\b', question, re.I)
    lower = re.search(r'\b(less|lower|smaller|fewer|younger)\b[^?.]*\bthan\b[^?.]*\ball\b', question, re.I)
    return 'max' if higher and not lower else 'min' if lower and not higher else None


def universal_comparisons(tree, direction):
    operators = (exp.GT, exp.GTE) if direction == 'max' else (exp.LT, exp.LTE)
    for comparison in tree.find_all(*operators):
        if not isinstance(comparison.this, exp.Column) or not isinstance(comparison.expression, exp.Subquery):
            continue
        inner = comparison.expression.this
        if (not isinstance(inner, exp.Select) or len(inner.expressions) != 1
                or not isinstance(inner.expressions[0], exp.Column)
                or inner.expressions[0].name.casefold() != comparison.this.name.casefold()
                or any(inner.args.get(k) for k in ('group', 'having', 'order', 'limit', 'offset', 'joins', 'with'))
                or len(list(inner.find_all(exp.Select))) != 1 or len(root_tables(inner)) != 1):
            continue
        yield comparison, inner


def eligible_universal(sql, question):
    direction = quantifier_direction(question)
    if not direction or not sql_key(sql):
        return False
    return bool(next(universal_comparisons(sqlglot.parse_one(sql, read='sqlite'), direction), None))


def repair_universal(sql, question, schema):
    direction = quantifier_direction(question)
    if not direction or not sql_key(sql):
        return None
    tree = sqlglot.parse_one(sql, read='sqlite')
    metadata = {t['name'].casefold(): {c['name'].casefold() for c in t['columns']} for t in schema}
    for comparison, inner in universal_comparisons(tree, direction):
        source = next(iter(root_tables(inner).values()))
        if inner.expressions[0].name.casefold() not in metadata.get(source.name.casefold(), set()):
            continue
        scope = comparison.find_ancestor(exp.Select)
        outer = root_tables(scope) if scope is not None else {}
        # An outer alias in a constant filter of the same physical table is a
        # likely scope error. Do not rewrite intentional column correlations.
        where = inner.args.get('where')
        if where is not None:
            for predicate in where.find_all(exp.EQ):
                ref = predicate.this
                if (not isinstance(ref, exp.Column) or not isinstance(predicate.expression, exp.Literal)
                        or not ref.table or ref.table.casefold() == source.alias_or_name.casefold()):
                    continue
                owner = outer.get(ref.table.casefold())
                if (owner is not None and owner.name.casefold() == source.name.casefold()
                        and ref.name.casefold() in metadata[source.name.casefold()]):
                    ref.replace(column(ref.name, source.alias_or_name))
        aggregate = exp.Max if direction == 'max' else exp.Min
        inner.set('expressions', [aggregate(this=inner.expressions[0].copy())])
        candidate = tree.sql(dialect='sqlite')
        return candidate if sql_key(candidate) else None
    return None


class QuantifierReviewAgent(CheckedFinalReview):
    needs_schema = True

    def eligible(self, sql, feedback, observation):
        return eligible_universal(sql, observation["task"]["question"])

    def propose(self, sql, feedback, observation, schema):
        return repair_universal(sql, observation["task"]["question"], schema)
