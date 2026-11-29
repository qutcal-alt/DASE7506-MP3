"""Bind the rows of a grouped count to an explicitly named child relation."""
import re

import sqlglot
from sqlglot import exp

from .candidates import sql_key
from .checked_review import CheckedFinalReview
from .schema_repairs import column


def nouns(text):
    words = re.findall(r"[a-z]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", text).lower())
    result = set()
    for w in words:
        if w.endswith("ies") and len(w) > 4:
            w = w[:-3] + "y"
        elif w.endswith(("ches", "shes", "xes", "sses")):
            w = w[:-2]
        elif w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        if len(w) > 2 and w not in ("the", "and", "detail", "name", "number", "code", "data", "list"):
            result.add(w)
    return result


def grouped_count_plan(sql):
    if not sql_key(sql):
        return None
    tree = sqlglot.parse_one(sql, read="sqlite")
    if (not isinstance(tree, exp.Select) or not tree.args.get("group") or not tree.args.get("joins")
            or len(list(tree.find_all(exp.Select))) != 1 or tree.find(exp.Window)
            or any(tree.args.get(k) for k in ("where", "with", "with_", "distinct", "offset", "having"))):
        return None
    joins = tree.args["joins"]
    source = tree.args.get("from") or tree.args.get("from_")
    if not source or not isinstance(source.this, exp.Table):
        return None
    if any(j.side or j.kind not in ("", "INNER") or not isinstance(j.this, exp.Table)
           or not isinstance(j.args.get("on"), exp.EQ) for j in joins):
        return None
    counts = list(tree.find_all(exp.AggFunc))
    if not counts or not all(isinstance(a, exp.Count) and isinstance(a.this, (exp.Column, exp.Star)) for a in counts):
        return None
    if not all(isinstance(e.unalias(), (exp.Column, exp.Count)) for e in tree.expressions):
        return None
    projections = [e.unalias() for e in tree.expressions if isinstance(e.unalias(), exp.Column)]
    owners = {c.table.casefold() for c in projections}
    if len(owners) != 1 or "" in owners:
        return None
    tables = [source.this] + [j.this for j in joins]
    owner = next((t for t in tables if t.alias_or_name.casefold() in owners), None)
    if owner is None or len({t.name.casefold() for t in tables}) != len(tables):
        return None
    group = tree.args["group"].expressions
    if not all(isinstance(c, exp.Column) and c.table.casefold() in owners for c in group):
        return None
    order = tree.args.get("order")
    if order and not all(isinstance(e.this, exp.Count) or isinstance(e.this, exp.Column) and
                         (e.this.table.casefold() in owners or e.this.name in {n.alias for n in tree.expressions if n.alias})
                         for e in order.expressions):
        return None
    return tree, owner, tables


def repair_count_relation(plan, schema, question):
    tree, parent, tables = plan
    q = nouns(question)
    parent_words = nouns(parent.name)
    if not q & parent_words:
        return None
    candidates = []
    for child in schema:
        words = nouns(child["name"]) - parent_words
        if not words or not words <= q:
            continue
        links = [f for f in child.get("foreign_keys", []) if f["table"].casefold() == parent.name.casefold() and f["to"]]
        if len(links) == 1:
            candidates.append((child["name"], links[0]))
    if len(candidates) != 1:
        return None
    name, fk = candidates[0]
    if any((nouns(t.name) - parent_words - nouns(name)) & q for t in tables if t is not parent):
        return None
    present = next((t for t in tables if t.name.casefold() == name.casefold()), None)
    fact = present.copy() if present is not None else exp.Table(this=exp.to_identifier(name, quoted=True))
    if fact.alias_or_name.casefold() == parent.alias_or_name.casefold():
        return None
    if len(tables) == 2 and present is not None:
        return None
    candidate = tree.copy()
    candidate.set("from_" if "from_" in tree.args else "from", exp.From(this=parent.copy()))
    on = exp.EQ(this=column(fk["to"], parent.alias_or_name), expression=column(fk["from"],fact.alias_or_name))
    candidate.set("joins",[exp.Join(this=fact, on=on)])
    for count in candidate.find_all(exp.Count):
        count.set("this", exp.Star())
    text = candidate.sql(dialect="sqlite")
    return text if sql_key(text) else None


class CountRelationAgent(CheckedFinalReview):
    needs_schema = True

    def eligible(self, sql, feedback, observation):
        plan = grouped_count_plan(sql) if feedback.get("ok") else None
        return plan is not None and bool(nouns(plan[1].name) & nouns(observation["task"]["question"]))

    def propose(self, sql, feedback, observation, schema):
        return repair_count_relation(grouped_count_plan(sql), schema, observation["task"]["question"])
