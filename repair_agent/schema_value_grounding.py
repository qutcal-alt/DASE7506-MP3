"""Ground a missing text value before spending the remaining model/AST budget."""
from .controller import RepairAgent
from .candidates import sql_key
from .value_grounding import lookup_plan, grounded_candidate


class SchemaValueGroundingAgent:
    """At most one schema-resolved lookup, followed by a genuine public check.

The wrapped controller sees the unchanged real history, including failed probes.
Original and hint checks still precede grounding; already matching SQL is kept.
"""
    def __init__(self, base, config):
        self.base = base
        self.initial = RepairAgent(config)
        self.plan = None
        self.pending = None
        self.attempted = False

    def act(self, observation):
        initial = self.initial.act(observation)
        if initial["tool"] != "submit":
            return initial
        history = observation["history"]
        checks = [e for e in history if e["tool"] == "check"]
        if self.pending:
            checked = next((e for e in checks if e["sql"] == self.pending), None)
            if checked and checked["observation"].get("matches_example"):
                return {"tool": "submit", "sql": self.pending}
        if self.plan:
            event = next((e for e in history if e["tool"] == "execute" and e["sql"] == self.plan["lookup_sql"]), None)
            if event:
                candidate = grounded_candidate(self.plan, event["observation"], observation["task"]["question"])
                self.plan = None
                prior = next((e for e in checks if candidate and sql_key(e["sql"]) == sql_key(candidate)), None)
                if prior and prior["observation"].get("matches_example"):
                    return {"tool": "submit", "sql": prior["sql"]}
                if candidate and prior is None and observation["remaining"]:
                    self.pending = candidate
                    return {"tool": "check", "sql": candidate}
        if not self.attempted and observation["remaining"] >= 2:
            schema = next((e["observation"] for e in history if e["tool"] == "schema"), None)
            feedback = next((e["observation"] for e in checks if e["sql"] == initial["sql"]), {})
            plan = lookup_plan(initial["sql"], feedback, observation["task"]["question"], schema, True)
            if plan and plan.get("needs_schema"):
                if observation["remaining"] >= 3:
                    return {"tool": "schema"}
                plan = None
            self.attempted = True
            if plan and not any(e["tool"] == "execute" and e["sql"] == plan["lookup_sql"] for e in history):
                self.plan = plan
                return {"tool": "execute", "sql": plan["lookup_sql"]}
        return self.base.act(observation)
