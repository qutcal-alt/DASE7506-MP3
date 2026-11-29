"""Course entry point; the original mp3_sql/submission.py remains untouched."""
from repair_agent.controller import RepairAgent, load_config


def create_agent(checkpoint=None):
    config = load_config(checkpoint)
    if config.ground_text_values and config.use_local_model:
        raise ValueError("Value-grounding experiment currently supports the CPU controller only")
    if config.guard_join_repairs and (config.use_local_model or config.ground_text_values):
        raise ValueError("Join-guard experiment currently uses a separate CPU controller")
    if config.use_local_model:
        from repair_agent.hybrid import HybridRepairAgent
        agent = HybridRepairAgent(config)
    elif config.guard_join_repairs:
        from repair_agent.join_guard import JoinGuardAgent
        agent = JoinGuardAgent(config)
    elif config.ground_text_values:
        from repair_agent.value_grounding import GroundedRepairAgent
        agent = GroundedRepairAgent(config)
    elif config.enable_repairs:
        from repair_agent.advanced import AdvancedRepairAgent
        agent = AdvancedRepairAgent(config)
    else:
        agent = RepairAgent(config)
    if config.schema_value_grounding:
        from repair_agent.schema_value_grounding import SchemaValueGroundingAgent
        agent = SchemaValueGroundingAgent(agent, config)
    if config.bind_public_projection:
        from repair_agent.projection_contract import ProjectionContractAgent
        agent = ProjectionContractAgent(agent, config)
    if config.repair_set_intent:
        from repair_agent.set_intent import SetIntentAgent
        agent = SetIntentAgent(agent, config)
    if config.align_public_outputs:
        from repair_agent.output_alignment import OutputAlignmentAgent
        agent = OutputAlignmentAgent(agent)
    if config.review_foreign_keys:
        from repair_agent.foreign_key_review import ForeignKeyReviewAgent
        agent = ForeignKeyReviewAgent(agent)
    if config.review_quantifiers:
        from repair_agent.quantifier_review import QuantifierReviewAgent
        agent = QuantifierReviewAgent(agent)
    if config.review_join_multiplicity:
        from repair_agent.multiplicity_review import MultiplicityReviewAgent
        agent = MultiplicityReviewAgent(agent, config.review_simple_multiplicity)
    if config.review_join_relevance:
        from repair_agent.join_relevance import JoinRelevanceReviewAgent
        agent = JoinRelevanceReviewAgent(agent)
    if config.review_parent_aggregates:
        from repair_agent.existence_review import ExistenceReviewAgent
        agent = ExistenceReviewAgent(agent)
    if config.review_text_case:
        from repair_agent.text_case_review import TextCaseReviewAgent
        agent = TextCaseReviewAgent(agent)
    if config.review_count_relation:
        from repair_agent.count_relation import CountRelationAgent
        agent = CountRelationAgent(agent)
    return agent
