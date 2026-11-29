"""Bind simple public result headings to the candidate's actual SELECT scope."""
import re

import sqlglot
from sqlglot import exp

from .candidates import sql_key
from .controller import RepairAgent
from .repairs import resolve_removed_aliases, unalias
from .schema_repairs import column


IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
FIELD = rf"(?:(?:{IDENT})\s*\.\s*)?({IDENT})"
AGGREGATES = {"avg": exp.Avg, "min": exp.Min, "max": exp.Max, "sum": exp.Sum, "count": exp.Count}


def heading(label):
    """A heading is untrusted text. Accept only a field or one known aggregate."""
    label = label.strip().casefold()
    match = re.fullmatch(FIELD, label)
    if match:
        return "", False, match[1]
    match = re.fullmatch(rf"(avg|min|max|sum|count)\s*\(\s*(distinct\s+)?(?:{FIELD}|(\*))\s*\)", label)
    if match and (not match[4] or match[1] == "count" and not match[2]):
        return match[1], bool(match[2]), match[3] or "*"
    return None


def expression_shape(expression):
    node = unalias(expression)
    if isinstance(node, exp.Column) and not node.is_star:
        return "", False, node.name.casefold()
    if not isinstance(node, tuple(AGGREGATES.values())):
        return None
    arg = node.this
    distinct = isinstance(arg, exp.Distinct)
    if distinct:
        if len(arg.expressions) != 1:
            return None
        arg = arg.expressions[0]
    if isinstance(arg, (exp.Column, exp.Star)):
        return node.sql_name().casefold(), distinct, arg.name.casefold()
    return None


def output_agrees(expression, target):
    return (expression_shape(expression) == target
            or not target[0] and expression.alias.casefold() == target[2])


def inspect_projection(sql, feedback, example):
    labels = example.get("columns", [])
    if not feedback.get("ok") or not labels or not sql_key(sql):
        return None
    targets = [heading(label) for label in labels]
    if None in targets:
        return None
    tree = sqlglot.parse_one(sql, read="sqlite")
    if not isinstance(tree, exp.Select) or tree.args.get("with") or tree.args.get("with_"):
        return None
    original = tree.expressions
    if any(isinstance(unalias(e), exp.Star) or isinstance(unalias(e), exp.Column) and unalias(e).is_star
           for e in original):
        return None
    if len(targets) == len(original) and all(output_agrees(e, t) for e, t in zip(original, targets)):
        return None
    if feedback.get("matches_example") and not any(t[0] for t in targets):
        return None
    for name in ("group", "order"):
        clause = tree.args.get(name)
        if clause is not None and any(isinstance(unalias(e.this if isinstance(e, exp.Ordered) else e), exp.Literal)
                                      for e in clause.expressions):
            return None
    return tree, targets


def scoped_sources(tree, schema):
    source = tree.args.get("from") or tree.args.get("from_")
    if not source:
        return {}
    tables = [source.this] + [j.this for j in tree.args.get("joins", [])]
    if any(not isinstance(t, exp.Table) or not isinstance(t.this, exp.Identifier) for t in tables):
        return {}
    metadata = {t["name"].casefold(): {c["name"].casefold(): c["name"] for c in t["columns"]} for t in schema}
    if any(t.name.casefold() not in metadata for t in tables):
        return {}
    return {t.alias_or_name.casefold(): (t.alias_or_name, metadata[t.name.casefold()]) for t in tables}


def bind_field(name, sources, joins):
    owners = [alias for alias, (_, fields) in sources.items() if name in fields]
    if not owners:
        return None
    if len(owners) > 1:
        # Joined copies of a key are interchangeable only along mandatory inner equalities.
        edges = []
        for join in joins:
            if join.side or join.kind not in ("", "INNER"):
                return None
            predicate = join.args.get("on")
            if predicate is None:
                continue
            for term in predicate.flatten() if isinstance(predicate, exp.And) else (predicate,):
                if isinstance(term, exp.EQ) and all(isinstance(c, exp.Column) and c.name.casefold() == name
                                                    for c in (term.this, term.expression)):
                    edges.append((term.this.table.casefold(), term.expression.table.casefold()))
        reached = {owners[0]}
        for _ in owners:
            for a, b in edges:
                if a in reached or b in reached:
                    reached.update((a, b))
        if not set(owners) <= reached:
            return None
    alias, fields = sources[owners[0]]
    return column(fields[name], alias)


def grounded_projection(plan, schema):
    tree, targets = plan
    sources = scoped_sources(tree, schema)
    if not sources:
        return None
    original = tree.expressions
    mapped = []
    for i, target in enumerate(targets):
        function, distinct, name = target
        # Retain an existing expression, including any downstream alias binding.
        if i < len(original) and output_agrees(original[i], target):
            mapped.append(original[i].copy())
            continue
        matching = [e for e in original if output_agrees(e, target)]
        if len({unalias(e).sql(dialect="sqlite", normalize=True) for e in matching}) == 1:
            mapped.append(matching[0].copy())
            continue
        arg = exp.Star() if name == "*" else bind_field(name, sources, tree.args.get("joins", []))
        if arg is None:
            return None
        if function:
            arg = AGGREGATES[function](this=exp.Distinct(expressions=[arg]) if distinct else arg)
        mapped.append(arg)
    if any(t[0] for t in targets) and any(not t[0] for t in targets) and not tree.args.get("group"):
        return None
    result = tree.copy()
    result.set("expressions", mapped)
    resolve_removed_aliases(result, original)
    return result.sql(dialect="sqlite")


class ProjectionContractAgent:
    """Try one schema-bound output repair after hint checks and before generation."""
    def __init__(self, base, config):
        self.base = base
        self.initial = RepairAgent(config)
        self.attempted = False
        self.pending = None

    def act(self, observation):
        history = observation["history"]
        checks = [e for e in history if e["tool"] == "check"]
        if self.pending is not None:
            prior = next((e for e in checks if e["sql"] == self.pending), None)
            if prior and prior["observation"].get("matches_example"):
                return {"tool": "submit", "sql": prior["sql"]}
        if self.attempted or not observation["remaining"]:
            return self.base.act(observation)
        initial = self.initial.act(observation)
        if initial["tool"] != "submit":
            return initial
        source = next((e for e in checks if e["sql"] == initial["sql"]), None)
        plan = inspect_projection(initial["sql"], source["observation"], observation["example"]) if source else None
        if plan:
            schema = next((e["observation"] for e in history if e["tool"] == "schema"), None)
            if schema is None and observation["remaining"] >= 2:
                return {"tool": "schema"}
            if schema is not None:
                candidate = grounded_projection(plan, schema)
                key = sql_key(candidate)
                if key:
                    prior = next((e for e in checks if sql_key(e["sql"]) == key), None)
                    if prior is None:
                        self.attempted = True
                        self.pending = candidate
                        return {"tool": "check", "sql": candidate}
                    if prior["observation"].get("matches_example"):
                        self.pending = prior["sql"]
                        return {"tool": "submit", "sql": prior["sql"]}
        self.attempted = True
        return self.base.act(observation)
