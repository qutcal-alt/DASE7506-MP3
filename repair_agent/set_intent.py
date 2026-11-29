"""Recover set quantifiers expressed as alternatives or a row-level inequality."""
import re

import sqlglot
from sqlglot import exp

from .candidates import sql_key
from .controller import RepairAgent
from .repairs import unalias
from .value_grounding import mentioned


BOTH = re.compile(r"\bboth\b", re.I)
NEGATION = re.compile(r"\b(?:(?:are|is|were|was|do|does|did)\s+not|never|without)\b", re.I)


def two_values(predicate):
    if isinstance(predicate, exp.In) and isinstance(predicate.this, exp.Column) and len(predicate.expressions) == 2:
        return predicate.this, predicate.expressions
    if isinstance(predicate, (exp.Or, exp.And)):
        a, b = predicate.this, predicate.expression
        if (isinstance(a, exp.EQ) and isinstance(b, exp.EQ) and isinstance(a.this, exp.Column)
                and a.this == b.this):
            return a.this, [a.expression, b.expression]
    return None


def set_proposal(sql, question):
    both, negative = BOTH.search(question), NEGATION.search(question)
    if (not both and not negative) or not sql_key(sql):
        return None
    tree = sqlglot.parse_one(sql, read="sqlite")
    if (not isinstance(tree, exp.Select) or len(list(tree.find_all(exp.Select))) != 1
            or any(tree.args.get(k) for k in ("limit", "offset", "group", "having", "order", "with", "with_"))
            or not all(isinstance(unalias(e), exp.Column) and not unalias(e).is_star for e in tree.expressions)):
        return None
    where = tree.args.get("where")
    if where is None:
        return None
    condition = where.this.unnest()
    if both:
        # Preserve shared filters in both branches. The paired values must be
        # explicit in the question and bound to the same field in this scope.
        parts = list(condition.flatten()) if isinstance(condition, exp.And) and not two_values(condition) else [condition]
        found = [(i, pair) for i, part in enumerate(parts) if (pair := two_values(part.unnest()))]
        if len(found) != 1:
            return None
        index, (col, values) = found[0]
        if (not all(isinstance(v, exp.Literal) and mentioned(str(v.this), question) for v in values)
                or str(values[0].this).casefold() == str(values[1].this).casefold()):
            return None
        branches = []
        for value in values:
            filters = [exp.EQ(this=col.copy(), expression=value.copy()) if i == index else p.copy()
                       for i, p in enumerate(parts)]
            branch = tree.copy()
            branch.set("where", exp.Where(this=exp.and_(*filters)))
            branch.set("distinct", None)
            branches.append(branch)
        result = exp.Intersect(this=branches[0], expression=branches[1], distinct=True)
    else:
        # An inequality on a joined entity does not exclude an owner that has
        # both a matching and a nonmatching relationship.
        if not isinstance(condition, exp.NEQ) or not isinstance(condition.this, exp.Column):
            return None
        value = condition.expression
        if not isinstance(value, exp.Literal) or not value.is_string or not mentioned(value.this, question):
            return None
        joins = tree.args.get("joins", [])
        if not joins or any(not isinstance(j.this, exp.Table) for j in joins):
            return None
        source = tree.args.get("from") or tree.args.get("from_")
        if source is None or not isinstance(source.this, exp.Table):
            return None
        owner = source.this.alias_or_name.casefold()
        other = condition.this.table.casefold()
        if (not other or other not in {j.this.alias_or_name.casefold() for j in joins} or other == owner
                or any(unalias(e).table.casefold() != owner for e in tree.expressions)):
            return None
        left, right = tree.copy(), tree.copy()
        left.set("joins", [])
        left.set("where", None)
        left.set("distinct", None)
        right.set("where", exp.Where(this=exp.EQ(this=condition.this.copy(), expression=value.copy())))
        right.set("distinct", None)
        result = exp.Except(this=left, expression=right, distinct=True)
    candidate = result.sql(dialect="sqlite")
    return candidate if sql_key(candidate) else None


class SetIntentAgent:
    """Reserve one check for an explicit quantifier before escalating to the model."""
    def __init__(self, base, config):
        self.base = base
        self.initial = RepairAgent(config)
        self.attempted = False
        self.pending = None

    def act(self, observation):
        checks = [e for e in observation["history"] if e["tool"] == "check"]
        if self.pending:
            checked = next((e for e in checks if e["sql"] == self.pending), None)
            if checked and checked["observation"].get("matches_example"):
                return {"tool": "submit", "sql": checked["sql"]}
        question = observation["task"]["question"]
        if self.attempted or not observation["remaining"] or not (BOTH.search(question) or NEGATION.search(question)):
            return self.base.act(observation)
        initial = self.initial.act(observation)
        if initial["tool"] != "submit":
            return initial
        self.attempted = True
        candidate = set_proposal(initial["sql"], question)
        if candidate:
            key = sql_key(candidate)
            prior = next((e for e in checks if sql_key(e["sql"]) == key), None)
            if prior is None:
                self.pending = candidate
                return {"tool": "check", "sql": candidate}
            if prior["observation"].get("matches_example"):
                self.pending = prior["sql"]
                return {"tool": "submit", "sql": prior["sql"]}
        return self.base.act(observation)
