from llm import LLM

class SupervisorEngine:
    """Deep Module: Encapsulates transcript parsing, response verification, 
    reflection generation, and evaluation cost tracking."""

    def __init__(self, llm: LLM):
        self.llm = llm

    @staticmethod
    def format_transcript(messages: list[dict]) -> str:
        role_map = {"assistant": "Agent", "user": "Patient"}
        return "\n".join(
            f"{role_map.get(m['role'], m['role'].capitalize())}: {m['content']}"
            for m in messages
            if m.get("role") != "system" and m.get("content")
        )

    def verify(self, response: str, messages: list[dict]) -> tuple[bool, float]:
        prompt = f"""You are a supervisor of the Agent in the conversation. You are given a Transcript of a conversation between a Customer and an Agent. The Customer has generated a Response, and you need to verify if it is satisfactory (true) or not (false). Your answer will be parsed, so do not include any other text than the classification (true or false).

# Transcript:
{self.format_transcript(messages)}

# Response:
{response}

-----
Classification:"""
        turn = self.llm.chat([{"role": "user", "content": prompt}])
        return "true" in (turn.content or "").lower(), turn.cost

    def reflect(self, response: str, messages: list[dict]) -> tuple[str, float]:
        prompt = f"""You are a supervisor of the Agent in the conversation. You are given a Transcript of a conversation between a (simulated) Customer and an Agent. The Customer generated a Response that was marked as unsatisfactory by you. You need to generate a Reflection on what went wrong in the conversation, and propose a new Response that should fix the issues.

# Transcript:
{self.format_transcript(messages)}

# Response:
{response}

# Format:
Reflection: <the reflection>
Response: <the response (this will be parsed and sent to the agent)>"""
        turn = self.llm.chat([{"role": "user", "content": prompt}])
        content = turn.content or ""
        head, found, _ = content.partition("Response:")
        reflection_text = head.replace("Reflection:", "").strip() if found else content.strip()
        return reflection_text, turn.cost