"""Splits this repo's "System: ...\\n\\nUser: ..." prompt-template convention (src/prompts/prompts.py)
into separate (system, user) message contents for the Chat Completions API, and a small helper for
requesting a JSON-object-wrapped array when a stage's natural output is a list (see note in
jobs/eventplan/build_batch_input.py -- OpenAI's `response_format: json_object` mode requires the
top-level response to be a JSON *object*, so a prompt whose instructions say "output a JSON array"
needs a wrapper key when JSON mode is enabled)."""

import json
from typing import Any, Tuple, Type

from pydantic import BaseModel


def render_enum_values(enum_cls: Type) -> str:
    """Renders an enum's exact literal values for embedding in a prompt, e.g.
    '"Stable" | "Mild" | "Moderate"'. The prompt has no access to source files, so any
    field constrained to an enum must have its literal vocabulary spelled out inline
    here rather than referenced by class/file name -- otherwise the model is guessing
    at strings it can never get exactly right, and validation always rejects the result."""
    return " | ".join(f'"{member.value}"' for member in enum_cls)


def _strip_titles(node: Any) -> Any:
    """Removes Pydantic's auto-generated "title" keys (redundant with the property name
    they annotate -- pure token overhead) recursively, without touching anything else."""
    if isinstance(node, dict):
        return {k: _strip_titles(v) for k, v in node.items() if k != "title"}
    if isinstance(node, list):
        return [_strip_titles(v) for v in node]
    return node


def render_json_schema_for_prompt(model_cls: Type[BaseModel], pretty: bool = False) -> str:
    """Dumps model_cls's real Pydantic JSON schema -- every field name, type, enum
    vocabulary, nested object shape, and every Field(description=...) already written on
    the model -- as a JSON string ready to embed directly in a prompt.

    This is the self-contained substitute for `response_format: {"type": "json_schema",
    ...}` structured-output mode (which this pipeline deliberately doesn't use -- see
    jobs/README.md "Structured output, pragmatically") when calling a provider that only
    offers generic `json_object` mode: since the API then enforces nothing about field
    names or enum values beyond "this is syntactically valid JSON," the prompt text
    itself has to be the complete, authoritative contract, not a reference to a source
    file the model was never given. Generating it from the live model means it can never
    drift out of sync with schema/EMR.py the way hand-written prompt text can.

    Compact (no indent) by default -- this is machine-generated per-request and only ever
    read by the model, never by a human eyeballing the prompt file, so the whitespace of
    pretty-printing is pure token cost at batch volume. Pass pretty=True to debug/inspect."""
    schema = _strip_titles(model_cls.model_json_schema())
    return json.dumps(schema, indent=2) if pretty else json.dumps(schema, separators=(",", ":"))


def split_system_user(template: str) -> Tuple[str, str]:
    if "\nUser:" not in template:
        raise ValueError("Prompt template missing a 'User:' section to split on")
    system_part, user_part = template.split("\nUser:", 1)
    system_part = system_part.strip()
    if system_part.startswith("System:"):
        system_part = system_part[len("System:"):].strip()
    return system_part, user_part.strip()


ARRAY_WRAP_KEY = "encounters"

ARRAY_WRAP_INSTRUCTION = (
    "\n\nThe response format requires a single top-level JSON OBJECT, not a bare array. "
    f'Wrap the array described above under the key "{ARRAY_WRAP_KEY}", '
    f'e.g. {{"{ARRAY_WRAP_KEY}": [ ... ]}}.'
)
