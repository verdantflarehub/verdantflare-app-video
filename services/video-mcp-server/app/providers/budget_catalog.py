"""Match the exact native quote dimensions before calling a video channel."""


def decode_receipt(response):
    """Reject duplicate fields throughout a channel response, including nested objects."""
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate receipt field")
        return obj

    try:
        value = response.json(object_pairs_hook=unique)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def budget_response(response, source, action):
    """Unusable channel data is an unavailable estimate, not a caller input error."""
    if response.status_code != 200:
        return None
    value = decode_receipt(response)
    if value is None or value.get("source") != source:
        return None
    if action == "list":
        return value if value.keys() == {"source", "models"} and isinstance(value["models"], list) else None
    fields = {"source", "model_id", "operation", "count", "status", "unit", "amount", "reason"}
    if value.get("status") == "partial":
        fields.add("items")
        parts = value.get("items")
        if not isinstance(parts, list) or not parts or any(
                not isinstance(part, dict) or part.keys() != {"unit", "amount"} for part in parts):
            return None
    return value if action == "quote" and value.keys() == fields else None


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
