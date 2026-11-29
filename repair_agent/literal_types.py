"""Propose a numeric literal when a quoted number fails in SQLite comparisons."""
import re

import sqlglot
from sqlglot import exp

from .candidates import sql_key
from .repairs import Proposal


def numeric_literal_proposals(sql, feedback, question):
    if not sql_key(sql) or not feedback.get("ok") or feedback.get("matches_example"):
        return []
    tree = sqlglot.parse_one(sql, read="sqlite")
    candidate = tree.copy()
    changed = False
    for node in candidate.find_all(exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.In):
        if not isinstance(node.this, exp.Column):
            continue
        values = node.expressions if isinstance(node, exp.In) else [node.expression]
        for value in values:
            if not isinstance(value, exp.Literal) or not value.is_string:
                continue
            text = value.this.strip()
            # Leading-zero codes and date-like text have independent semantics.
            if not re.fullmatch(r"-?(?:0|[1-9]\d*)(?:\.\d+)?", text):
                continue
            if not re.search(r"(?<![\w.])" + re.escape(text) + r"(?!\w|\.\d)", question):
                continue
            value.replace(exp.Literal.number(text))
            changed = True
    if not changed:
        return []
    text = candidate.sql(dialect="sqlite")
    if not sql_key(text) or sql_key(text) == sql_key(sql):
        return []
    return [Proposal(text, "numeric_comparison_literal_type", 70)]
