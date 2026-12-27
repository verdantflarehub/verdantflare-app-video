"""Match the exact native quote dimensions before calling a video channel."""


def supports_quote(rows, model, operation, unit, spec):
    if not isinstance(rows, list):
        return False
    matches = [row for row in rows if isinstance(row, dict)
               and row.get("model_id") == model and row.get("operation") == operation]
    if len(matches) != 1 or matches[0].get("unit") != unit:
        return False
    for key, value in spec.items():
        choices = matches[0].get(key)
        if not isinstance(choices, list) or not any(type(x) is type(value) and x == value for x in choices):
            return False
    return True
