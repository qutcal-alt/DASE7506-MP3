"""Schema-bound identifier, projection and foreign-key join proposals."""
from collections import deque
import re

import sqlglot
from sqlglot import exp

from .candidates import sql_key
from .repairs import Proposal, normalized_label, unalias


def root_tables(tree):
    return {table.alias_or_name.casefold(): table for table in tree.find_all(exp.Table)
            if table.find_ancestor(exp.Select) is tree}


def column(name, alias):
    return exp.Column(this=exp.Identifier(this=name, quoted=True),
                      table=exp.Identifier(this=alias, quoted=True))


def identifier_words(text):
    """Small deterministic lexical signal; no task IDs or schema-name lookup."""
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    words = re.findall(r"[a-z]+", text.casefold())
    return {w[:-3] + "y" if w.endswith("ies") else w[:-1] if w.endswith("s") and not w.endswith("ss") else w
            for w in words if len(w) > 2}


def propose_schema(sql, feedback, example, schema, question="", refine_bindings=False):
    if not sql_key(sql) or feedback.get("matches_example"):
        return []
    tree = sqlglot.parse_one(sql, read="sqlite")
    if not isinstance(tree, exp.Select):
        return []
    tables = root_tables(tree)
    metadata = {t["name"].casefold(): t for t in schema}
    columns = {name: {c["name"].casefold(): c["name"] for c in t["columns"]} for name, t in metadata.items()}
    proposals, seen = [], {sql_key(sql)}
    mentioned_tables = {t.name.casefold() for t in tree.find_all(exp.Table)}
    question_words = identifier_words(question)

    def owner_bonus(table_name):
        if not refine_bindings:
            return 0
        # Table mentions in an existing subquery and in the question can break
        # ties between legal owners; actual check feedback still decides success.
        overlap = len(identifier_words(table_name) & question_words)
        return min(4, 2 * overlap + 3 * int(table_name.casefold() in mentioned_tables))

    def add(candidate, reason, priority):
        text = candidate.sql(dialect="sqlite")
        key = sql_key(text)
        if key and key not in seen:
            seen.add(key)
            proposals.append(Proposal(text, reason, priority))

    # Repair a field qualifier only when the field really exists in the schema.
    message = (feedback.get("error") or {}).get("message", "")
    match = re.search(r"(?:no such column|ambiguous column name):\s*([^\s]+)", message, re.I)
    if match:
        missing = match.group(1).strip('`"[]')
        parts = missing.rsplit(".", 1)
        bad_alias, name = (parts[0].casefold(), parts[1].casefold()) if len(parts) == 2 else (None, missing.casefold())

        def affected(c, scope):
            if c.find_ancestor(exp.Select) is not scope or c.name.casefold() != name:
                return False
            if bad_alias is not None:
                return c.table.casefold() == bad_alias
            # An unqualified error does not implicate already qualified JOIN
            # operands. Replacing those operands can collapse a.id=b.id to a.id=a.id.
            return not c.table if refine_bindings else True

        targets = [c for c in tree.find_all(exp.Column) if c.find_ancestor(exp.Select) is tree
                   and affected(c, tree)]
        for alias, table in tables.items():
            actual = columns.get(table.name.casefold(), {}).get(name)
            if actual:
                candidate = tree.copy()
                for c in list(candidate.find_all(exp.Column)):
                    if affected(c, candidate):
                        c.replace(column(actual, table.alias_or_name))
                add(candidate, "bind_existing_schema_column", 95 + owner_bonus(table.name))

        # A missing lookup-table join is allowed only along declared foreign keys.
        graph = {name: [] for name in metadata}
        for source, table in metadata.items():
            for fk in table.get("foreign_keys", []):
                target = fk["table"].casefold()
                if target in metadata and fk.get("to"):
                    graph[source].append((target, fk["from"], fk["to"]))
                    graph[target].append((source, fk["to"], fk["from"]))
        existing = {t.name.casefold(): t.alias_or_name for t in tables.values()}
        for destination, fields in columns.items():
            if name not in fields or destination in existing or not targets:
                continue
            queue = deque((source, []) for source in existing if source in metadata)
            visited = set(existing)
            path = None
            while queue:
                source, trail = queue.popleft()
                if source == destination:
                    path = trail
                    break
                if len(trail) >= 2:
                    continue
                for target, source_col, target_col in graph[source]:
                    if target not in visited:
                        visited.add(target)
                        queue.append((target, trail + [(source, target, source_col, target_col)]))
            if path is None:
                continue
            candidate = tree.copy()
            aliases = dict(existing)
            joins = list(candidate.args.get("joins", []))
            for source, target, source_col, target_col in path:
                new_alias = metadata[target]["name"]
                if new_alias.casefold() in tables:
                    break
                aliases[target] = new_alias
                table = exp.Table(this=exp.Identifier(this=metadata[target]["name"], quoted=True))
                condition = exp.EQ(this=column(source_col, aliases[source]), expression=column(target_col, new_alias))
                joins.append(exp.Join(this=table, on=condition))
            else:
                candidate.set("joins", joins)
                for c in list(candidate.find_all(exp.Column)):
                    if affected(c, candidate):
                        c.replace(column(fields[name], aliases[destination]))
                add(candidate, "join_missing_field_owner_via_fk", 90 + owner_bonus(metadata[destination]["name"]))

    if feedback.get("ok"):
        targets = example.get("columns", [])
        # Public labels can reveal a missing output field in an existing table.
        if len(targets) > len(tree.expressions):
            current_names = {normalized_label(unalias(e).name) for e in tree.expressions if isinstance(unalias(e), exp.Column)}
            for target in targets:
                name = normalized_label(target)
                owners = [(table, columns.get(table.name.casefold(), {}).get(name)) for table in tables.values()]
                owners = [(table, actual) for table, actual in owners if actual]
                if name not in current_names and len(owners) == 1:
                    table, actual = owners[0]
                    candidate = tree.copy()
                    candidate.select(column(actual, table.alias_or_name), append=True, copy=False)
                    add(candidate, "add_schema_bound_output_field", 85)

        # Equal-named columns can come from the wrong joined entity.
        if len(targets) == len(tree.expressions):
            for i, (target, expression) in enumerate(zip(targets, tree.expressions)):
                inner = unalias(expression)
                if (not isinstance(inner, exp.Column) or not inner.table
                        or normalized_label(target) != normalized_label(inner.name)):
                    continue
                for alias, table in tables.items():
                    actual = columns.get(table.name.casefold(), {}).get(inner.name.casefold())
                    if actual and alias != inner.table.casefold():
                        candidate = tree.copy()
                        expressions = list(candidate.expressions)
                        expressions[i] = column(actual, table.alias_or_name)
                        candidate.set("expressions", expressions)
                        add(candidate, "choose_output_field_owner", 40)

        # Prefer declared FK edges to a draft's guessed equality join.
        for i, join in enumerate(tree.args.get("joins", [])):
            condition = join.args.get("on")
            if not isinstance(condition, exp.EQ) or not all(isinstance(c, exp.Column) for c in (condition.this, condition.expression)):
                continue
            left, right = condition.this, condition.expression
            left_table, right_table = tables.get(left.table.casefold()), tables.get(right.table.casefold())
            if left_table is None or right_table is None:
                continue
            for source_alias, source_table, target_alias, target_table in ((left.table, left_table, right.table, right_table), (right.table, right_table, left.table, left_table)):
                for fk in metadata.get(source_table.name.casefold(), {}).get("foreign_keys", []):
                    if fk["table"].casefold() == target_table.name.casefold() and fk.get("to"):
                        existing_keys = {(left.table.casefold(), left.name.casefold()),
                                         (right.table.casefold(), right.name.casefold())}
                        declared_keys = {(source_alias.casefold(), fk["from"].casefold()),
                                         (target_alias.casefold(), fk["to"].casefold())}
                        # A join already using this declared key pair does not
                        # need a reversed/quoted variant that wastes tool budget.
                        if existing_keys == declared_keys:
                            continue
                        candidate = tree.copy()
                        candidate.args["joins"][i].set("on", exp.EQ(this=column(fk["from"], source_alias), expression=column(fk["to"], target_alias)))
                        add(candidate, "repair_join_using_declared_fk", 65)
    return proposals


def propose_relational(sql, feedback, example, question=""):
    if not sql_key(sql) or not feedback.get("ok") or feedback.get("matches_example"):
        return []
    tree = sqlglot.parse_one(sql, read="sqlite")
    if not isinstance(tree, exp.Select):
        return []
    proposals = []
    tables = root_tables(tree)
    joins = tree.args.get("joins", [])
    # Only drop a join if no other clause or join uses that table's columns.
    for i, join in enumerate(joins):
        if not isinstance(join.this, exp.Table):
            continue
        alias = join.this.alias_or_name.casefold()
        rest = tree.copy()
        rest.set("joins", [j.copy() for n, j in enumerate(joins) if n != i])
        remaining_columns = [c for c in rest.find_all(exp.Column) if c.find_ancestor(exp.Select) is rest]
        if any(c.table.casefold() == alias or not c.table for c in remaining_columns):
            continue
        proposals.append(Proposal(rest.sql(dialect="sqlite"), "remove_unused_leaf_join", 50))

    # All non-join clauses may refer to one joined table, making the original
    # root table an accidental filter. Check a single-table candidate explicitly.
    stripped = tree.copy()
    stripped.set("joins", [])
    used = [c for c in stripped.find_all(exp.Column) if c.find_ancestor(exp.Select) is stripped]
    aliases = {c.table.casefold() for c in used}
    if used and "" not in aliases and len(aliases) == 1:
        alias = next(iter(aliases))
        if alias in tables and joins:
            stripped.set("from", exp.From(this=tables[alias].copy()))
            proposals.append(Proposal(stripped.sql(dialect="sqlite"), "remove_unreferenced_relation_chain", 45))

    # A requested descending order is explicit; ordinary 'ordered by' defaults
    # to ascending. Propose the opposite direction only after a public mismatch.
    order = tree.args.get("order")
    if order and observation_order_hint(question):
        candidate = tree.copy()
        descending = bool(re.search(r"\b(descending|decreasing)\b", question, re.I))
        for item in candidate.args["order"].expressions:
            item.set("desc", descending)
            item.set("nulls_first", not descending)
        proposals.append(Proposal(candidate.sql(dialect="sqlite"), "align_question_sort_direction", 35))
    return proposals


def observation_order_hint(question):
    return bool(re.search(r"\b(ordered by|sorted by|ascending|descending|increasing|decreasing)\b", question, re.I))
