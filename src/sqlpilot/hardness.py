"""Spider difficulty rules adapted from taoyds/spider evaluation.py (Apache-2.0)."""

from typing import Any


def difficulty(sql: dict[str, Any]) -> str:
    condition_lists = [sql["from"]["conds"], sql["where"], sql["having"]]
    conditions = [unit for group in condition_lists for unit in group[::2]]
    connectors = [unit for group in condition_lists for unit in group[1::2]]
    clauses = sum(bool(sql[key]) for key in ("where", "groupBy", "orderBy"))
    clauses += int(sql["limit"] is not None)
    clauses += max(0, len(sql["from"]["table_units"]) - 1)
    clauses += connectors.count("or")
    clauses += sum(condition[1] == 9 for condition in conditions)  # LIKE

    nested = sum(isinstance(value, dict) for unit in conditions for value in unit[3:5])
    nested += sum(sql[key] is not None for key in ("intersect", "union", "except"))

    order_columns = (
        [column for unit in sql["orderBy"][1] for column in unit[1:] if column]
        if sql["orderBy"]
        else []
    )
    # Match Spider's counting convention on the parsed structures.
    units = (
        sql["select"][1]
        + sql["where"][::2]
        + sql["groupBy"]
        + order_columns
        + sql["having"]
    )
    aggregates = sum(unit[0] != 0 for unit in units)
    other = sum(
        (
            aggregates > 1,
            len(sql["select"][1]) > 1,
            len(sql["where"]) > 1,
            len(sql["groupBy"]) > 1,
        )
    )

    if clauses <= 1 and other == 0 and nested == 0:
        return "easy"
    if nested == 0 and ((other <= 2 and clauses <= 1) or (clauses <= 2 and other < 2)):
        return "medium"
    if (
        (nested == 0 and other > 2 and clauses <= 2)
        or (nested == 0 and 2 < clauses <= 3 and other <= 2)
        or (clauses <= 1 and other == 0 and nested <= 1)
    ):
        return "hard"
    return "extra"
