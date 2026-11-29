"""Preserve joined row multiplicities when the question asks for a plain listing."""
import re

import sqlglot
from sqlglot import exp

from .candidates import sql_key
from .checked_review import CheckedFinalReview
from .repairs import unalias


SET_LANGUAGE = re.compile(
    r"\b(distinct|different|unique|once|each|both|either|neither|only|"
    r"at least|at most|exactly|never|without|no|not|any|every|types?|kinds?)\b", re.I)


def joined_listing(sql, question, include_simple=False):
    if SET_LANGUAGE.search(question) or not sql_key(sql):
        return None
    tree = sqlglot.parse_one(sql, read="sqlite")
    if not isinstance(tree, exp.Select) or not tree.args.get("distinct"):
        return None
    if any(tree.args.get(k) for k in ("group", "having", "limit", "offset", "with", "with_")):
        return None
    if (len(list(tree.find_all(exp.Select))) != 1 or tree.find(exp.AggFunc, exp.Window, exp.Not)
            or not all(isinstance(unalias(e), exp.Column) and not unalias(e).is_star for e in tree.expressions)):
        return None
    joins = tree.args.get("joins", [])
    if len(joins) < 2 and (not include_simple or re.search(r"\b(except|categories|variety)\b", question, re.I)):
        return None
    if any(j.side or j.kind not in ("", "INNER") or not j.args.get("on") for j in joins):
        return None
    tree.set("distinct", None)
    return tree.sql(dialect="sqlite")


class MultiplicityReviewAgent(CheckedFinalReview):
    def __init__(self, base, include_simple=False):
        super().__init__(base)
        self.include_simple = include_simple

    def eligible(self, sql, feedback, observation):
        return feedback.get("matches_example")

    def propose(self, sql, feedback, observation, schema):
        return joined_listing(sql, observation["task"]["question"], self.include_simple)
