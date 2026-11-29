"""Reject self-equality joins introduced by identifier repair, without tool calls."""
import sqlglot
from sqlglot import exp

from .advanced import AdvancedRepairAgent
from .controller import RepairAgent
from .candidates import candidate_pool, sql_key
from .repairs import propose_basic
from .schema_repairs import propose_relational, propose_schema


def self_equal_joins(sql):
    if not sql_key(sql):
        return set()
    tree = sqlglot.parse_one(sql, read="sqlite")
    result = set()
    for join in tree.find_all(exp.Join):
        condition = join.args.get("on")
        if not isinstance(condition, exp.EQ) or not all(isinstance(c, exp.Column) for c in (condition.this, condition.expression)):
            continue
        left, right = [(c.table.casefold(), c.name.casefold()) for c in (condition.this, condition.expression)]
        if left == right:
            result.add((join.this.alias_or_name.casefold(), left))
    return result


class JoinGuardAgent(AdvancedRepairAgent):
    """Keep the evaluated planner except when it proposes a new self-join key.

The small replacement branch uses only real history. No fake failed check is
inserted to skip a candidate, and original/hint queries are still checked.
"""
    def act(self, observation):
        action = super().act(observation)
        if action["tool"] != "check":
            return action
        checks = [e for e in observation["history"] if e["tool"] == "check"]
        hints = next((e["observation"] for e in observation["history"] if e["tool"] == "repair_hint"), [])
        initial = {c.key for c in candidate_pool(observation["issue_sql"], hints)}
        if sql_key(action["sql"]) in initial:
            return action
        inherited = set().union(*(self_equal_joins(e["sql"]) for e in checks))
        if not self_equal_joins(action["sql"]) - inherited:
            return action
        # Rebuild the same priority list, discarding only newly introduced
        # self-equalities. This branch leaves the ordinary planner unchanged.
        seen = {sql_key(e["sql"]) for e in checks}
        schema = next((e["observation"] for e in observation["history"] if e["tool"] == "schema"), None)
        proposals = []
        for index, event in enumerate(reversed(checks)):
            edits = propose_basic(event["sql"], event["observation"], observation["example"], observation["task"]["question"])
            if self.config.repair_literal_types:
                from .literal_types import numeric_literal_proposals
                edits += numeric_literal_proposals(event["sql"], event["observation"], observation["task"]["question"])
            if self.config.enable_relational_repairs:
                edits += propose_relational(event["sql"], event["observation"], observation["example"], observation["task"]["question"])
            if self.config.enable_schema_repairs and schema is not None:
                edits += propose_schema(event["sql"], event["observation"], observation["example"], schema,
                                        observation["task"]["question"], self.config.refine_schema_bindings)
            before = self_equal_joins(event["sql"])
            for edit in edits:
                if sql_key(edit.sql) not in seen and not self_equal_joins(edit.sql) - before:
                    proposals.append((edit.priority, -index, edit.sql))
        if proposals:
            return {"tool": "check", "sql": max(proposals, key=lambda p: p[:2])[2]}
        return RepairAgent.act(self, observation)
