"""Avoid weighting a parent aggregate by its number of matching children."""
import re

import sqlglot
from sqlglot import exp

from .candidates import sql_key
from .checked_review import CheckedFinalReview
from .schema_repairs import identifier_words


EXISTENCE_CUE = re.compile(r"\b(?:who|that|which)\s+(?:have|has|had)|\b(?:with at least one|having|have|has|had)\b", re.I)


def parent_aggregate(sql, question, schema=None):
    cue = EXISTENCE_CUE.search(question)
    if not cue or not sql_key(sql):
        return None
    tree = sqlglot.parse_one(sql, read="sqlite")
    if (not isinstance(tree, exp.Select) or len(tree.expressions) != 1
            or len(list(tree.find_all(exp.Select))) != 1 or len(tree.args.get("joins", [])) != 1
            or any(tree.args.get(k) for k in ("group", "having", "limit", "order", "with", "with_"))):
        return None
    agg = tree.expressions[0].unalias()
    if not isinstance(agg, (exp.Count, exp.Sum, exp.Avg)) or not isinstance(agg.this, (exp.Column, exp.Star)):
        return None
    source = tree.args.get("from") or tree.args.get("from_")
    join = tree.args["joins"][0]
    if (not source or not isinstance(source.this, exp.Table) or not isinstance(join.this, exp.Table)
            or join.side or join.kind not in ("", "INNER") or not isinstance(join.args.get("on"), exp.EQ)):
        return None
    refs = [join.args["on"].this, join.args["on"].expression]
    if not all(isinstance(c, exp.Column) and c.table for c in refs):
        return None
    keys = {c.table.casefold(): c.name.casefold() for c in refs}
    tables = [source.this, join.this]
    if len(keys) != 2 or set(keys) != {t.alias_or_name.casefold() for t in tables}:
        return None
    subject = identifier_words(question[:cue.start()])
    parents = [t for t in tables if identifier_words(t.name) & subject]
    if len(parents) != 1:
        return None
    parent = parents[0]
    child = next(t for t in tables if t is not parent)
    if isinstance(agg.this, exp.Column) and agg.this.table.casefold() != parent.alias_or_name.casefold():
        return None
    where = tree.args.get("where")
    if where and any(c.table.casefold() not in keys for c in where.find_all(exp.Column)):
        return None
    if schema is None:
        return True
    info = {t["name"].casefold():t for t in schema}
    parent_key, child_key = keys[parent.alias_or_name.casefold()], keys[child.alias_or_name.casefold()]
    declared = info.get(child.name.casefold(), {}).get("foreign_keys", [])
    if not any(f["table"].casefold() == parent.name.casefold() and str(f["from"]).casefold() == child_key
               and str(f["to"]).casefold() == parent_key for f in declared):
        return None
    predicate = join.args["on"].copy()
    if where:
        predicate = exp.and_(predicate, where.this.copy())
    exists = exp.Exists(this=exp.select("1").from_(child.copy()).where(predicate))
    return exp.select(tree.expressions[0].copy()).from_(parent.copy()).where(exists).sql(dialect="sqlite")


class ExistenceReviewAgent(CheckedFinalReview):
    needs_schema = True

    def eligible(self, sql, feedback, observation):
        return feedback.get("ok") and parent_aggregate(sql, observation["task"]["question"])

    def propose(self, sql, feedback, observation, schema):
        return parent_aggregate(sql, observation["task"]["question"], schema)
