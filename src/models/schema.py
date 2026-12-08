"""
One JSON schema that every provider's structured output accepts.

Each API can hold the model to a JSON schema while it writes, so the reply is
valid JSON of the right shape by construction. They accept different subsets
of JSON Schema, though: OpenAI's strict mode wants every property required
and every object closed (additionalProperties false), Anthropic wants closed
objects and rejects numeric and length bounds, and $ref support varies.
strict_schema turns a Pydantic model into the part they all accept.
"""

from __future__ import annotations

from functools import cache
from typing import Any

from pydantic import BaseModel

# Keywords some provider rejects. Keep a reply model free of them (no ge=,
# max_length=, pattern=...) and check bounds in code after validation.
UNSUPPORTED = frozenset(
    {
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "pattern",
        "maxItems",
    }
)
# Only for people reading the schema; the APIs don't need them.
DROPPED = frozenset({"title", "default"})


@cache
def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """`model`'s JSON schema with refs inlined, every object closed and every
    property required, and titles and defaults left out.

    A field with a default is still required in the schema: the model must
    write it, even if Python code may leave it out. Cached per model; don't
    change the dict you get back.
    """
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def walk(node: Any, seen: tuple[str, ...] = ()) -> Any:
        if isinstance(node, list):
            return [walk(item, seen) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            name = node["$ref"].rsplit("/", 1)[-1]
            if name in seen:
                raise ValueError(f"{model.__name__}: recursive schemas aren't supported ({name})")
            return walk(defs[name], (*seen, name))
        bad = UNSUPPORTED & node.keys()
        if bad:
            raise ValueError(f"{model.__name__}: some providers reject {sorted(bad)}")
        out: dict[str, Any] = {}
        for key, value in node.items():
            if key in DROPPED:
                continue
            if key == "properties":  # keys here are field names, not keywords
                out[key] = {name: walk(sub, seen) for name, sub in value.items()}
            else:
                out[key] = walk(value, seen)
        if out.get("type") == "object":
            out["additionalProperties"] = False
            out["required"] = list(out.get("properties", {}))
        return out

    return walk(schema)
