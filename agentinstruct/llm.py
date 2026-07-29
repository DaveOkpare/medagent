import json
import os

from openai import OpenAI

_client = OpenAI(base_url=os.environ.get("AGENTINSTRUCT_BASE_URL"))


def complete(system: str, user: str, model: str, temperature: float = 0.7) -> str:
    response = _client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return response.choices[0].message.content


def chat(messages: list[dict], model: str, temperature: float = 0.7) -> str:
    response = _client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=messages,
    )
    return response.choices[0].message.content


def chat_with_tools(messages: list[dict], tools: list[dict], model: str, temperature: float = 0.7, tool_choice: str = "auto"):
    response = _client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=messages,
        tools=tools,
        tool_choice=tool_choice,
    )
    return response.choices[0].message


def complete_json(system: str, user: str, model: str, temperature: float = 0.7) -> dict:
    response = _client.chat.completions.create(
        model=model,
        temperature=temperature,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return json.loads(response.choices[0].message.content)
