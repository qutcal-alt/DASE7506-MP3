"""Use one real value lookup to ground a positive text equality predicate."""
import re

import sqlglot
from sqlglot import exp

from .advanced import AdvancedRepairAgent
from .controller import RepairAgent
from .candidates import sql_key
from .schema_repairs import root_tables


def mentioned(value, question):
    return bool(re.search(r"(?<!\w)" + re.escape(value.strip()) + r"(?!\w)", question, re.I))


def lookup_plan(sql, feedback, question, schema=None, resolve_unqualified=False):
    if not sql_key(sql) or not feedback.get("ok") or feedback.get("matches_example"):
        return None
    tree = sqlglot.parse_one(sql, read="sqlite")
    if not isinstance(tree, exp.Select):
        return None
    where = tree.args.get("where")
    if where is None or any(where.find_all(exp.Or, exp.Not, exp.Select)):
        return None
    # A lookup is useful when a positive filter found no matching records.
    empty = feedback.get("row_count") == 0
    zero_count = (len(tree.expressions) == 1 and isinstance(tree.expressions[0].unalias(), exp.Count)
                  and feedback.get("rows") == [[0]])
    if not (empty or zero_count):
        return None
    tables = root_tables(tree)
    for predicate in where.find_all(exp.EQ):
        col, value = predicate.this, predicate.expression
        if not isinstance(col, exp.Column) or not isinstance(value, exp.Literal) or not value.is_string:
            continue
        text = value.this.strip()
        if len(text) < 3 or not re.search(r"[a-z]", text, re.I) or not mentioned(text, question):
            continue
        owner = tables.get(col.table.casefold()) if col.table else (next(iter(tables.values())) if len(tables) == 1 else None)
        if owner is None and not col.table and len(tables) > 1 and resolve_unqualified:
            if schema is None:
                return {"needs_schema": True}
            metadata = {t["name"].casefold(): {c["name"].casefold() for c in t["columns"]} for t in schema}
            owners = [t for t in tables.values() if col.name.casefold() in metadata.get(t.name.casefold(), set())]
            if len(owners) == 1:
                owner = owners[0]
        if owner is None or any(c in text for c in ("%", "_")):
            continue
        lookup = exp.select(exp.Distinct(expressions=[col.copy()])).from_(owner.copy())
        # Nine results makes official feedback report truncation beyond eight.
        lookup = lookup.where(exp.Like(this=col.copy(), expression=exp.Literal.string("%" + text + "%"))).limit(9)
        return {"lookup_sql": lookup.sql(dialect="sqlite"), "source_sql": sql,
                "column_sql": col.sql(dialect="sqlite"), "literal": value.this}
    return None


def grounded_candidate(plan, result, question):
    if not result.get("ok") or result.get("truncated"):
        return None
    # A complete value mentioned by the user is stronger than a guessed suffix.
    values = {r[0] for r in result.get("rows", []) if len(r) == 1 and isinstance(r[0], str)
              and r[0].strip() and mentioned(r[0], question)}
    if len(values) != 1:
        return None
    value = next(iter(values))
    if value == plan["literal"]:
        return None
    tree = sqlglot.parse_one(plan["source_sql"], read="sqlite")
    for predicate in tree.args["where"].find_all(exp.EQ):
        if (isinstance(predicate.this, exp.Column) and isinstance(predicate.expression, exp.Literal)
                and predicate.this.sql(dialect="sqlite") == plan["column_sql"]
                and predicate.expression.this == plan["literal"]):
            predicate.set("expression", exp.Literal.string(value))
            candidate = tree.sql(dialect="sqlite")
            return candidate if sql_key(candidate) else None
    return None


class GroundedRepairAgent(AdvancedRepairAgent):
    def __init__(self, config):
        super().__init__(config)
        self.plan = None
        self.attempted = False

    def act(self, observation):
        baseline = RepairAgent.act(self, observation)
        if baseline["tool"] != "submit":
            return baseline
        history = observation["history"]
        if self.plan is not None:
            event = next((e for e in history if e["tool"] == "execute" and e["sql"] == self.plan["lookup_sql"]), None)
            if event and observation["remaining"]:
                candidate = grounded_candidate(self.plan, event["observation"], observation["task"]["question"])
                self.plan = None
                if candidate and not any(e["tool"] == "check" and sql_key(e["sql"]) == sql_key(candidate) for e in history):
                    return {"tool": "check", "sql": candidate}
        if not self.attempted and observation["remaining"] >= 2:
            self.attempted = True
            feedback = next((e["observation"] for e in history if e["tool"] == "check" and e["sql"] == baseline["sql"]), {})
            self.plan = lookup_plan(baseline["sql"], feedback, observation["task"]["question"])
            if self.plan:
                return {"tool": "execute", "sql": self.plan["lookup_sql"]}
        return AdvancedRepairAgent.act(self, observation)
