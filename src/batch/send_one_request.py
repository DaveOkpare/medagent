"""Send a single request straight to Together, skipping the batch queue.

Use it when a batch sits at 0%: it shows whether the model, the parameters and the
schema work at all. --plain-json swaps the strict schema for plain JSON mode, which
tells you whether the strict schema is what the endpoint is choking on. The reply is
validated against the same model either way.

Run from src/:

    uv run python -m batch.send_one_request [--stage S] [--schema module:ClassName]
                                            [--index N] [--plain-json]
"""

import argparse
import json
import sys
import time

from batch import doubleword_api
from batch.batch_input import build_request_lines
from batch.response_format import DEFAULT_SCHEMA, PLAIN_JSON, import_model, strict_schema
from batch.stage import DEFAULT_STAGE, load_stage, stage_names

PREVIEW_CHARS = 1000


def main() -> None:
    parser = argparse.ArgumentParser(description="Send one request to Together, synchronously.")
    parser.add_argument("--stage", default=DEFAULT_STAGE, choices=stage_names())
    parser.add_argument("--schema", default=DEFAULT_SCHEMA,
                        help='Pydantic model the output must match, as "module:ClassName"')
    parser.add_argument("--index", type=int, default=0, help="which of the built requests to send")
    parser.add_argument("--plain-json", action="store_true", help="use JSON mode instead of the strict schema")
    args = parser.parse_args()

    model = import_model(args.schema)
    response_format = PLAIN_JSON if args.plain_json else strict_schema(args.schema)
    lines = build_request_lines(load_stage(args.stage), response_format, args.index + 1)
    if len(lines) <= args.index:
        sys.exit(f"{args.stage} has only {len(lines)} request(s) to generate, so index {args.index} does not exist.")

    body = lines[args.index]["body"]
    print(f"model: {body['model']}, response_format: {body['response_format']['type']}")

    started = time.time()
    try:
        response = doubleword_api.connect().chat.completions.create(**body)
    except Exception as error:
        print(f"API error after {time.time() - started:.1f}s: {type(error).__name__}: {error}")
        return

    print(f"OK in {time.time() - started:.1f}s, finish_reason={response.choices[0].finish_reason}")
    report(response, model)


def report(response, model) -> None:
    message = response.choices[0].message
    content = message.content or ""
    # The trace field name varies by provider and model.
    trace = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None) or ""
    details = getattr(response.usage, "completion_tokens_details", None)

    print(f"usage: prompt={response.usage.prompt_tokens} completion={response.usage.completion_tokens} "
          f"reasoning={getattr(details, 'reasoning_tokens', None)}")
    print(f"\n--- reasoning ({len(trace)} chars) ---\n{trace[:PREVIEW_CHARS]}")
    print(f"\n--- content ({len(content)} chars) ---\n{content[:PREVIEW_CHARS]}")

    try:
        model.model_validate(json.loads(content))
        print(f"\nValid {model.__name__}")
    except Exception as error:
        print(f"\nInvalid {model.__name__}: {type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
