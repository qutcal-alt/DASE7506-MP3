"""Extend the evaluated v1 controller with bounded, feedback-driven AST edits."""
from .controller import RepairAgent
from .candidates import sql_key
from .repairs import propose_basic
from .schema_repairs import propose_schema, propose_relational


class AdvancedRepairAgent(RepairAgent):
    def act(self, observation):
        baseline_action = super().act(observation)
        if baseline_action["tool"] != "submit":
            return baseline_action
        checks = [event for event in observation["history"] if event["tool"] == "check"]
        # Preserve the v1 answer whenever its public feedback already passes.
        # This isolates candidate-coverage gains from changes to tie-breaking.
        baseline_key = sql_key(baseline_action["sql"])
        for event in checks:
            if sql_key(event["sql"]) == baseline_key and event["observation"].get("matches_example"):
                return baseline_action
        for event in checks:
            if event["observation"].get("matches_example"):
                return {"tool": "submit", "sql": event["sql"]}
        if not observation["remaining"]:
            return baseline_action
        if not self.config.use_hints or not self.config.verify_candidates:
            return baseline_action

        seen = {sql_key(event["sql"]) for event in checks}
        proposals = []
        schema = next((event["observation"] for event in observation["history"] if event["tool"] == "schema"), None)
        # Recent proposals can be refined, e.g. reorder output then add DISTINCT.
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
            for proposal in edits:
                if sql_key(proposal.sql) not in seen:
                    proposals.append((proposal.priority, -index, proposal.sql))
        if (self.config.enable_schema_repairs and schema is None and observation["remaining"] >= 2
                and (not proposals or max(p[0] for p in proposals) < 60 or observation["remaining"] <= 3)):
            return {"tool": "schema"}
        if proposals:
            _, _, sql = max(proposals, key=lambda item: item[:2])
            return {"tool": "check", "sql": sql}
        return baseline_action
