"""Parse and deduplicate proposals; never execute SQL or access databases."""
from dataclasses import dataclass
from functools import lru_cache

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError, TokenError


@lru_cache(maxsize=4096)
def sql_key(sql):
    """A conservative syntactic key, not a claim of semantic equivalence."""
    if not isinstance(sql, str) or not sql.strip() or len(sql.encode("utf-8")) > 16000:
        return None
    try:
        statements = sqlglot.parse(sql, read="sqlite")
        if len(statements) != 1 or not isinstance(statements[0], (exp.Select, exp.SetOperation)):
            return None
        tree = statements[0]
        forbidden = (exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Drop, exp.Command, exp.Into)
        if any(isinstance(node, forbidden) for node in tree.walk()):
            return None
        return tree.sql(dialect="sqlite", normalize=True, comments=False)
    except (ParseError, TokenError, RecursionError, ValueError):
        return None


@dataclass
class Candidate:
    sql: str
    key: str
    index: int
    votes: int = 0
    from_hint: bool = False


def candidate_pool(original, suggestions):
    # Even an invalid original must remain available as an honest fallback.
    key = sql_key(original) or "original-invalid:" + original
    pool = {key: Candidate(original, key, 0)}
    for suggestion in suggestions:
        if not isinstance(suggestion, str):
            continue
        key = sql_key(suggestion)
        if key is None:
            continue
        if key not in pool:
            pool[key] = Candidate(suggestion, key, len(pool))
        pool[key].votes += 1
        pool[key].from_hint = True
    return list(pool.values())
