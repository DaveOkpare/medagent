import json
import os
import time

from openai import APIConnectionError, InternalServerError, OpenAI

PROVIDERS = {
    "openai": {"base_url": os.environ.get("AGENTINSTRUCT_BASE_URL"), "api_key_env": "OPENAI_API_KEY"},
    "together": {"base_url": "https://api.together.xyz/v1", "api_key_env": "TOGETHER_API_KEY"},
}
_clients: dict[str, OpenAI] = {}


def _resolve(model: str) -> tuple[OpenAI, str]:
    """Model strings may carry a provider prefix, e.g. 'together:openai/gpt-oss-120b'; bare names mean openai."""
    provider, _, name = model.partition(":")
    if not name:
        provider, name = "openai", model
    if provider not in _clients:
        settings = PROVIDERS[provider]
        _clients[provider] = OpenAI(base_url=settings["base_url"], api_key=os.environ.get(settings["api_key_env"]))
    return _clients[provider], name


def _create(client: OpenAI, **kwargs):
    for attempt in range(3):
        try:
            return client.chat.completions.create(**kwargs)
        except (APIConnectionError, InternalServerError):
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


def complete(system: str, user: str, model: str, temperature: float = 0.7) -> str:
    client, name = _resolve(model)
    response = _create(
        client,
        model=name,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return response.choices[0].message.content


def chat(messages: list[dict], model: str, temperature: float = 0.7) -> str:
    client, name = _resolve(model)
    response = _create(client, model=name, temperature=temperature, messages=messages)
    return response.choices[0].message.content


def chat_with_tools(messages: list[dict], tools: list[dict], model: str, temperature: float = 0.7, tool_choice: str = "auto"):
    client, name = _resolve(model)
    response = _create(
        client,
        model=name,
        temperature=temperature,
        messages=messages,
        tools=tools,
        tool_choice=tool_choice,
    )
    return response.choices[0].message


def _parse_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return json.loads(text[text.find("{"): text.rfind("}") + 1])


def complete_json(system: str, user: str, model: str, temperature: float = 0.7) -> dict:
    client, name = _resolve(model)
    for attempt in range(2):
        response = _create(
            client,
            model=name,
            temperature=temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        try:
            return _parse_json(response.choices[0].message.content)
        except json.JSONDecodeError:
            if attempt:
                raise
