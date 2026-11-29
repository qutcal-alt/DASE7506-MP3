"""Review unused leaf joins when the question names the retained relation."""
import sqlglot
from sqlglot import exp

from .candidates import sql_key
from .checked_review import CheckedFinalReview
from .schema_repairs import identifier_words


def prune_unmentioned_joins(sql, question):
    if not sql_key(sql):
        return None
    tree = sqlglot.parse_one(sql, read="sqlite")
    if (not isinstance(tree, exp.Select) or len(list(tree.find_all(exp.Select))) != 1 or not tree.args.get("joins")
            or any(tree.args.get(key) for key in ("with", "with_"))
            or any(isinstance(e.unalias(), exp.Star) or isinstance(e.unalias(), exp.Column) and e.unalias().is_star
                   for e in tree.expressions)):
        return None
    source = tree.args.get("from") or tree.args.get("from_")
    if not source or not isinstance(source.this, exp.Table):
        return None
    joins = tree.args["joins"]
    if any(not isinstance(j.this, exp.Table) or not isinstance(j.args.get("on"), exp.EQ)
           or j.side or j.kind not in ("", "INNER") for j in joins):
        return None
    tables = [source.this] + [j.this for j in joins]
    aliases = {t.alias_or_name.casefold(): t for t in tables}
    if len(aliases) != len(tables):
        return None
    # Treat the joins as an undirected tree. Reject ambiguous or non-equijoin
    # conditions. Removing a leaf cannot disconnect surviving filters.
    edges = []
    for j in joins:
        condition = j.args["on"]
        if not all(isinstance(c, exp.Column) and c.table for c in (condition.this, condition.expression)):
            return None
        a, b = condition.this.table.casefold(), condition.expression.table.casefold()
        if a == b or not {a, b} <= aliases.keys() or j.this.alias_or_name.casefold() not in (a, b):
            return None
        edges.append((a, b, j))
    stripped = tree.copy()
    stripped.set("joins", [])
    columns = list(stripped.find_all(exp.Column))
    if not columns or any(not c.table or c.table.casefold() not in aliases for c in columns):
        return None
    terms = identifier_words(question)
    used = {c.table.casefold() for c in columns}
    if not any(identifier_words(aliases[a].name) & terms for a in used):
        return None
    protected = set(used)
    used_terms = set().union(*(identifier_words(aliases[a].name) for a in used))
    for alias, table in aliases.items():
        if (identifier_words(table.name) - used_terms) & terms:
            protected.add(alias)
    keep = set(aliases)
    for _ in tables:
        degree = dict.fromkeys(keep, 0)
        for a, b, _ in edges:
            if a in keep and b in keep:
                degree[a] += 1
                degree[b] += 1
        leaves = {a for a in keep - protected if degree[a] == 1}
        if not leaves:
            break
        keep -= leaves
    if keep == aliases.keys():
        return None
    first = next(t for t in tables if t.alias_or_name.casefold() in keep)
    root_key = "from_" if "from_" in tree.args else "from"
    result = tree.copy()
    result.set(root_key, exp.From(this=first.copy()))
    result.set("joins", [j.copy() for a, b, j in edges if a in keep and b in keep])
    candidate = result.sql(dialect="sqlite")
    return candidate if sql_key(candidate) else None


class JoinRelevanceReviewAgent(CheckedFinalReview):
    def eligible(self, sql, feedback, observation):
        return feedback.get("ok")

    def propose(self, sql, feedback, observation, schema):
        return prune_unmentioned_joins(sql, observation["task"]["question"])
