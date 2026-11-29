"""Conservative invariants for revising an already matching SQL candidate.

These checks reject risky model edits; they do not certify SQL correctness.
Accepted proposals still require the ordinary, budgeted public check.
"""
from decimal import Decimal, InvalidOperation

import sqlglot
from sqlglot import exp

from .candidates import sql_key


def _value(node, column_names):
    if isinstance(node, exp.Literal):
        if node.is_string:
            return ("text", node.this.casefold())
        try:
            return ("number", str(Decimal(node.this).normalize()))
        except InvalidOperation:
            return ("number", node.this)
    # SQLite accepts legacy double-quoted string values. Treat one as a value
    # only when it cannot name any schema column or select alias.
    if (isinstance(node, exp.Column) and not node.table
            and node.this.args.get("quoted") and node.name.casefold() not in column_names):
        return ("text", node.name.casefold())
    return None


def _signature(tree, column_names):
    known = column_names | {e.alias.casefold() for s in tree.find_all(exp.Select)
                            for e in s.expressions if e.alias}
    values = set()
    inequalities = []
    for node in tree.walk():
        value = _value(node, known)
        if value is not None:
            values.add(value)
        if isinstance(node, (exp.GT, exp.GTE, exp.LT, exp.LTE, exp.NEQ)):
            right, left = _value(node.expression, known), _value(node.this, known)
            if right is not None:
                inequalities.append((node.key, right))
            elif left is not None:
                reverse = {"gt": "lt", "gte": "lte", "lt": "gt", "lte": "gte", "neq": "neq"}
                inequalities.append((reverse[node.key], left))
    limits = sorted(n.sql(dialect="sqlite").casefold() for n in tree.find_all(exp.Limit, exp.Offset))
    aggregate_families = {n.key for n in tree.find_all(exp.AggFunc)}
    return values, sorted(inequalities), limits, aggregate_families


def public_match_rejection_reasons(before, after, schema):
    """Require literal, bound, limit, DISTINCT and grouped-relation stability.

    A scalar COUNT can remove a redundant join or DISTINCT; grouped queries
    cannot silently drop the relation whose rows supply the aggregate.
    No task IDs, labels, database reads or extra model calls are used.
    """
    if not sql_key(before) or not sql_key(after):
        return ("unsafe_or_invalid",)
    old, new = (sqlglot.parse_one(s, read="sqlite") for s in (before, after))
    if not isinstance(old, exp.Select) or not isinstance(new, exp.Select):
        return ("unsupported_set_operation",)
    columns = {c["name"].casefold() for table in schema for c in table["columns"]}
    old_sig, new_sig = _signature(old, columns), _signature(new, columns)
    reasons = []
    for name, a, b in zip(("literal_set", "inequality_bounds", "limit_offset", "aggregate_family"), old_sig, new_sig):
        if a != b:
            reasons.append(name)
    if bool(old.args.get("distinct")) != bool(new.args.get("distinct")):
        reasons.append("outer_distinct")
    if len(old.expressions) != len(new.expressions):
        reasons.append("projection_arity")
    if bool(old.args.get("group")) != bool(new.args.get("group")):
        reasons.append("group_structure")
    # Protect grouped relations at every nesting level. A scalar outer SELECT
    # can still depend on a grouped child relation through IN/EXISTS.
    if any(s.args.get("group") for s in old.find_all(exp.Select)):
        old_tables = {t.name.casefold() for t in old.find_all(exp.Table)}
        new_tables = {t.name.casefold() for t in new.find_all(exp.Table)}
        if not old_tables <= new_tables:
            reasons.append("grouped_relation_removed")
    return tuple(reasons)
