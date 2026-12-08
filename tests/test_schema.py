"""strict_schema: one JSON schema every provider's structured output accepts."""

from __future__ import annotations

from typing import Literal

import pytest
from pydantic import BaseModel, Field

from evals.judge import CorrectnessVerdict, SentenceVerdict
from src.agents.planner import Plan
from src.agents.worker import GraderVerdict
from src.models.schema import strict_schema


def objects(node):
    """Every object schema inside `node`."""
    if isinstance(node, dict):
        if node.get("type") == "object":
            yield node
        for value in node.values():
            yield from objects(value)
    elif isinstance(node, list):
        for item in node:
            yield from objects(item)


@pytest.mark.parametrize("model", [Plan, GraderVerdict, CorrectnessVerdict, SentenceVerdict])
def test_every_reply_model_gives_a_closed_self_contained_schema(model):
    schema = strict_schema(model)
    text = repr(schema)
    assert "$ref" not in text and "$defs" not in text
    assert "'title'" not in text and "'default'" not in text
    for obj in objects(schema):
        assert obj["additionalProperties"] is False
        assert obj["required"] == list(obj["properties"])


def test_nested_models_are_inlined_and_defaults_become_required():
    schema = strict_schema(Plan)
    item = schema["properties"]["subquestions"]["items"]
    assert item["required"] == ["id", "question", "depends_on"]  # depends_on has a default
    assert item["properties"]["depends_on"] == {"type": "array", "items": {"type": "string"}}


def test_a_field_named_title_is_kept():
    class Page(BaseModel):
        title: str

    assert strict_schema(Page)["properties"] == {"title": {"type": "string"}}


def test_literals_become_enums():
    assert strict_schema(CorrectnessVerdict)["properties"]["rating"] == {
        "enum": [1, 2, 3, 4, 5],
        "type": "integer",
    }


def test_bounds_some_provider_rejects_are_refused():
    class Bounded(BaseModel):
        rating: int = Field(ge=1, le=5)

    with pytest.raises(ValueError, match="maximum"):
        strict_schema(Bounded)


def test_recursive_models_are_refused():
    class Node(BaseModel):
        kind: Literal["node"]
        children: list[Node]

    with pytest.raises(ValueError, match="recursive"):
        strict_schema(Node)
