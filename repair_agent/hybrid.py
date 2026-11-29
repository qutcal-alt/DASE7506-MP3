"""Bounded model proposals conditioned on actual check feedback."""
from .advanced import AdvancedRepairAgent
from .controller import RepairAgent
from .candidates import sql_key


class HybridRepairAgent(AdvancedRepairAgent):
    def __init__(self, config, generator=None):
        if not config.use_hints or not config.verify_candidates:
            raise ValueError("Hybrid mode requires checked hint candidates")
        if type(config.max_model_generations) is not int or not 1 <= config.max_model_generations <= 6:
            raise ValueError("Model generations must stay within the official six-completion limit")
        if config.model_retrieval_retry and config.max_model_generations < 2:
            raise ValueError("Retrieval retry requires at least two allowed generations")
        if config.model_sampling_retry and config.max_model_generations < 3:
            raise ValueError("Sampling retry starts after two greedy generations")
        super().__init__(config)
        self.generator = generator
        self.generations = 0
        self.stopped = False
        self.pending = None

    def act(self, observation):
        baseline = RepairAgent.act(self, observation)
        if baseline["tool"] != "submit":
            return baseline
        checks = [e for e in observation["history"] if e["tool"] == "check"]
        if self.pending is not None:
            feedback = next((e["observation"] for e in checks if e["sql"] == self.pending), None)
            if feedback and feedback.get("matches_example"):
                return {"tool": "submit", "sql": self.pending}
        if self.stopped or self.generations >= self.config.max_model_generations or not observation["remaining"]:
            return AdvancedRepairAgent.act(self, observation)
        feedback = next(e["observation"] for e in checks if e["sql"] == baseline["sql"])
        baseline_matches = bool(feedback.get("matches_example"))
        weak_match = feedback.get("row_count") == 0 or feedback.get("rows") == [[0]]
        review_match = self.config.model_on_public_match or (self.config.model_on_empty_match and weak_match)
        if feedback.get("matches_example") and not review_match:
            return AdvancedRepairAgent.act(self, observation)
        schema = next((e["observation"] for e in observation["history"] if e["tool"] == "schema"), None)
        if schema is None:
            if observation["remaining"] < 2:
                return AdvancedRepairAgent.act(self, observation)
            return {"tool": "schema"}
        retrieved = any(e["tool"] == "retrieve" for e in observation["history"])
        if self.generations and self.config.model_retrieval_retry and not retrieved:
            if observation["remaining"] < 2:
                return AdvancedRepairAgent.act(self, observation)
            return self.retrieval_action(observation)
        if self.generator is None:
            from .local_model import generate
            if self.config.model_sampling_retry:
                from functools import partial
                self.generator = partial(generate, sampling_retry=True)
            else:
                self.generator = generate
        candidate = baseline["sql"]
        if self.pending is not None:
            # A retry sees the real result of the previous model proposal.
            candidate = self.pending
            feedback = next(e["observation"] for e in checks if e["sql"] == candidate)
        self.generations += 1
        sql = self.generator(observation, schema, candidate, feedback, self.generations)
        key = sql_key(sql)
        if key is None:
            if (self.config.model_sampling_retry and self.generations >= 2
                    and self.generations < self.config.max_model_generations):
                return self.act(observation)
            self.stopped = True
            return AdvancedRepairAgent.act(self, observation)
        if self.config.guard_model_review and baseline_matches:
            from .review_guard import public_match_rejection_reasons
            if public_match_rejection_reasons(baseline["sql"], sql, schema):
                self.stopped = True
                return AdvancedRepairAgent.act(self, observation)
        previous = next((e for e in checks if sql_key(e["sql"]) == key), None)
        if previous is not None:
            if previous["observation"].get("matches_example"):
                return {"tool": "submit", "sql": previous["sql"]}
            if (self.config.model_retrieval_retry and not retrieved
                    and self.generations < self.config.max_model_generations
                    and observation["remaining"] >= 2):
                self.pending = previous["sql"]
                return self.retrieval_action(observation)
            if (self.config.model_sampling_retry and self.generations >= 2
                    and self.generations < self.config.max_model_generations):
                self.pending = previous["sql"]
                return self.act(observation)
            self.stopped = True
            return AdvancedRepairAgent.act(self, observation)
        self.pending = sql
        return {"tool": "check", "sql": sql}

    @staticmethod
    def retrieval_action(observation):
        query = observation["task"]["question"] + " " + observation["issue_sql"]
        return {"tool": "retrieve", "query": query[:2000]}
