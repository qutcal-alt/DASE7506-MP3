"""A final reviewer owns its pending schema/check and its checked fallback."""
from .candidates import sql_key


class CheckedFinalReview:
    needs_schema = False

    def __init__(self, base):
        self.base = base
        self.incumbent = None
        self.pending = None
        self.final = None

    def finish(self, sql):
        self.final = sql
        return {"tool": "submit", "sql": sql}

    def act(self, observation):
        if self.final is not None:
            return {"tool": "submit", "sql": self.final}
        history = observation["history"]
        checks = [e for e in history if e["tool"] == "check"]
        if self.pending is not None:
            checked = next((e for e in checks if e["sql"] == self.pending), None)
            return self.finish(self.pending if checked and checked["observation"].get("matches_example") else self.incumbent)
        if self.incumbent is None:
            action = self.base.act(observation)
            if action["tool"] != "submit":
                return action
            self.incumbent = action["sql"]
        sql = self.incumbent
        source = next((e for e in checks if e["sql"] == sql), None)
        if source is None or not observation["remaining"] or not self.eligible(sql, source["observation"], observation):
            return self.finish(sql)
        schema = next((e["observation"] for e in history if e["tool"] == "schema"), None)
        if self.needs_schema and schema is None:
            return {"tool": "schema"} if observation["remaining"] >= 2 else self.finish(sql)
        candidate = self.propose(sql, source["observation"], observation, schema)
        key = sql_key(candidate)
        if key is None:
            return self.finish(sql)
        prior = next((e for e in checks if sql_key(e["sql"]) == key), None)
        if prior is not None:
            return self.finish(prior["sql"] if prior["observation"].get("matches_example") else sql)
        self.pending = candidate
        return {"tool": "check", "sql": candidate}
