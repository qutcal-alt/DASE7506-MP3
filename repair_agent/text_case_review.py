"""Review a weak or failed public match for question-grounded text categories."""
import re

import sqlglot
from sqlglot import exp

from .candidates import sql_key
from .checked_review import CheckedFinalReview


def fold_text_predicates(sql, question):
    if not sql_key(sql) or re.search(r"case[- ]sensitive|exact spelling|uppercase|lowercase", question, re.I):
        return None
    tree = sqlglot.parse_one(sql, read="sqlite")
    changed = False
    for predicate in tree.find_all(exp.EQ, exp.NEQ, exp.In):
        col = predicate.this
        if (not isinstance(col, exp.Column) or not predicate.find_ancestor(exp.Where)
                or re.search(r"(?:^|_)(?:id|code|email|password|token)(?:$|_)", col.name, re.I)):
            continue
        items = predicate.expressions if isinstance(predicate, exp.In) else [predicate.expression]
        if not items or not all(isinstance(v, exp.Literal) and v.is_string and
                                re.fullmatch(r"[A-Za-z][A-Za-z -]{2,50}", v.this) and
                                re.search(r"(?<!\w)" + re.escape(v.this) + r"s?(?!\w)", question, re.I)
                                for v in items):
            continue
        predicate.set("this", exp.Collate(this=col.copy(), expression=exp.Var(this="NOCASE")))
        changed = True
    return tree.sql(dialect="sqlite") if changed else None


class TextCaseReviewAgent(CheckedFinalReview):
    def eligible(self, sql, feedback, observation):
        return feedback.get("ok") and (not feedback.get("matches_example")
                                       or feedback.get("row_count") == 0 or feedback.get("rows") == [[0]])

    def propose(self, sql, feedback, observation, schema):
        return fold_text_predicates(sql, observation["task"]["question"])
