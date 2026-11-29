"""Review suspicious equality joins using unique declared FK paths.

Public examples can hide a wrong key or a missing association table. A schema
proposal still needs a real public check before it replaces the current answer.
"""
import sqlglot
from sqlglot import exp

from .candidates import sql_key
from .checked_review import CheckedFinalReview
from .schema_repairs import column, root_tables


def eligible_joins(sql):
    if not sql_key(sql):
        return False
    tree = sqlglot.parse_one(sql, read="sqlite")
    return isinstance(tree, exp.Select) and any(
        isinstance(j.this, exp.Table) and isinstance(j.args.get("on"), exp.EQ)
        for j in tree.args.get("joins", []))


def repair_foreign_keys(sql, schema):
    if not eligible_joins(sql):
        return None
    tree = sqlglot.parse_one(sql, read="sqlite")
    tables = root_tables(tree)
    metadata = {t["name"].casefold(): t for t in schema}
    graph = {name: set() for name in metadata}
    for source, table in metadata.items():
        # Composite foreign keys are not represented as independent joins.
        counts = {}
        for fk in table.get("foreign_keys", []):
            counts[fk.get("id")] = counts.get(fk.get("id"), 0) + 1
        for fk in table.get("foreign_keys", []):
            target = fk["table"].casefold()
            if (target not in metadata or not fk.get("to")
                    or (fk.get("id") is not None and counts[fk["id"]] != 1)):
                continue
            edge = (target, fk["from"], fk["to"])
            graph[source].add(edge)
            graph[target].add((source, fk["to"], fk["from"]))
    if any(t.name.casefold() not in metadata for t in tables.values()):
        return None
    result = tree.copy()
    result_joins = []
    changed = False
    existing_names = {t.name.casefold() for t in tables.values()}
    used_aliases = set(tables)
    for join in result.args.get("joins", []):
        condition = join.args.get("on")
        if (not isinstance(join.this, exp.Table) or not isinstance(condition, exp.EQ)
                or join.args.get("side") or join.args.get("kind") not in (None, "INNER")
                or not all(isinstance(c, exp.Column) and c.table for c in (condition.this, condition.expression))):
            result_joins.append(join)
            continue
        left, right = condition.this, condition.expression
        target_alias = join.this.alias_or_name.casefold()
        if right.table.casefold() != target_alias:
            left, right = right, left
        source_alias = left.table.casefold()
        if (right.table.casefold() != target_alias or source_alias == target_alias
                or source_alias not in tables):
            result_joins.append(join)
            continue
        source = tables[source_alias].name.casefold()
        target = tables[target_alias].name.casefold()
        direct = [e for e in graph[source] if e[0] == target]
        if any(left.name.casefold() == a.casefold() and right.name.casefold() == b.casefold()
               for _, a, b in direct):
            result_joins.append(join)
            continue
        paths = [[edge] for edge in direct]
        if not paths:
            for edge in sorted(graph[source]):
                middle = edge[0]
                if middle in existing_names:
                    continue
                paths.extend([edge, last] for last in sorted(graph[middle]) if last[0] == target)
        # No arbitrary choice among multiple relationships; also retain an
        # intentional non-key equality unless at least one endpoint is a key.
        if len(paths) != 1 or not (
                left.name.casefold() == paths[0][0][1].casefold()
                or right.name.casefold() == paths[0][-1][2].casefold()):
            result_joins.append(join)
            continue
        path = paths[0]
        current_alias = tables[source_alias].alias_or_name
        for index, (next_table, from_field, to_field) in enumerate(path):
            if index == len(path) - 1:
                next_join = join
                next_alias = join.this.alias_or_name
            else:
                next_alias = metadata[next_table]["name"]
                suffix = 0
                while next_alias.casefold() in used_aliases:
                    suffix += 1
                    next_alias = f"fk_bridge_{suffix}"
                used_aliases.add(next_alias.casefold())
                bridge = exp.Table(this=exp.Identifier(this=metadata[next_table]["name"], quoted=True))
                bridge.set("alias", exp.TableAlias(this=exp.Identifier(this=next_alias, quoted=True)))
                next_join = exp.Join(this=bridge)
            next_join.set("on", exp.EQ(this=column(from_field, current_alias), expression=column(to_field, next_alias)))
            result_joins.append(next_join)
            current_alias = next_alias
        changed = True
    if not changed:
        return None
    result.set("joins", result_joins)
    candidate = result.sql(dialect="sqlite")
    return candidate if sql_key(candidate) and sql_key(candidate) != sql_key(sql) else None


class ForeignKeyReviewAgent(CheckedFinalReview):
    needs_schema = True

    def eligible(self, sql, feedback, observation):
        return eligible_joins(sql)

    def propose(self, sql, feedback, observation, schema):
        return repair_foreign_keys(sql, schema)
