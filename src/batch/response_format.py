"""Turns a Pydantic model into the response_format a request asks for.

Strict mode needs `additionalProperties: false` on every object and every field
listed in `required`, which Pydantic's own `model_json_schema()` does not produce.
The openai SDK ships that conversion, so we reuse it instead of hand-rolling one.
Model output is still validated by Pydantic downstream, in the stage's parser.
"""

import re
from importlib import import_module

from openai.lib._pydantic import to_strict_json_schema
from pydantic import BaseModel

DEFAULT_SCHEMA = "schema.EMR:GeneratedEncounterNote"
PLAIN_JSON = {"type": "json_object"}


def strict_schema(schema_path: str = DEFAULT_SCHEMA) -> dict:
    model = import_model(schema_path)
    return {
        "type": "json_schema",
        "json_schema": {
            "name": _snake_case(model.__name__),
            "strict": True,
            "schema": _without_defaults(to_strict_json_schema(model)),
        },
    }


def import_model(schema_path: str) -> type[BaseModel]:
    """schema_path names a Pydantic model as "module:ClassName"."""
    module_name, separator, class_name = schema_path.partition(":")
    if not separator:
        raise ValueError(f'Expected a schema like "{DEFAULT_SCHEMA}", got "{schema_path}"')

    model = getattr(import_module(module_name), class_name, None)
    if not (isinstance(model, type) and issubclass(model, BaseModel)):
        raise ValueError(f"{schema_path} is not a Pydantic model")
    return model


def _snake_case(class_name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", class_name).lower()


def _without_defaults(node):
    """Together rejects `default` keys in a strict schema; the openai converter leaves them."""
    if isinstance(node, dict):
        return {key: _without_defaults(value) for key, value in node.items() if key != "default"}
    if isinstance(node, list):
        return [_without_defaults(item) for item in node]
    return node
