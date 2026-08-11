"""User simulation environments, laid out like tau-bench's `tau_bench/envs/user.py`:
one ABC, one subclass per strategy, a `UserStrategy` enum and a `load_user` factory.

Built on `agent.Agent` rather than calling litellm directly, so every strategy
inherits one message history, one accumulating cost counter, and rollback. Roles here
are from the simulator's side of the wire: its own turns are `assistant`, and the
agent's turns arrive as `user`.
"""

import enum

from base import BaseEnvironment
from llm import LLM, Agent
from supervisor import SupervisorEngine
from utils import ModelProvider

STOP = "###STOP###"
GREETING = "Hi! How can I help you today?"



class HumanUserSimulationEnv(BaseEnvironment):
    def reset(self, instruction: str | None = None) -> str:
        return input(f"{instruction}\n")

    def step(self, content: str) -> str:
        return input(f"{content}\n")

    def get_total_cost(self) -> float:
        return 0.0


class LLMUserSimulationEnv(BaseEnvironment):
    def __init__(self, model: str, provider: ModelProvider, instruction: str | None = None):
        self.model = model
        self.provider = provider
        self.instruction = instruction
        self.judge_cost = 0.0
        self.reset(instruction)

    def build_system_prompt(self, instruction: str | None) -> str:
        instruction_display = f"\n\nInstruction: {instruction}\n" if instruction is not None else ""
        return f"""You are a user interacting with an agent.{instruction_display}
Rules:
- Just generate one line at a time to simulate the user's message.
- Do not give away all the instruction at once. Only provide the information that is necessary for the current step.
- Do not hallucinate information that is not provided in the instruction. For example, if the agent asks for the order id but it is not mentioned in the instruction, do not make up an order id, just say you do not remember or have it.
- If the instruction goal is satisified, generate '{STOP}' as a standalone message without anything else to end the conversation.
- Do not repeat the exact instruction in the conversation. Instead, use your own words to convey the same information.
- Try to make the conversation as natural as possible, and stick to the personalities in the instruction."""

    def reset(self, instruction: str | None = None) -> str:
        if instruction is not None:
            self.instruction = instruction
        
        self.agent = Agent(
            name="user_simulator",
            system_prompt=self.build_system_prompt(self.instruction),
            llm=LLM(self.model, self.provider),
        )
        self.judge_cost = 0.0
        return self.step(GREETING)

    def step(self, content: str) -> str:
        return self.agent.step(content)

    def get_total_cost(self) -> float:
        return self.agent.total_cost + self.judge_cost


class ReactUserSimulationEnv(LLMUserSimulationEnv):
    def build_system_prompt(self, instruction: str | None) -> str:
        instruction_display = f"\n\nInstruction: {instruction}\n" if instruction is not None else ""
        return f"""You are a user interacting with an agent.{instruction_display}
Rules:
- First, generate a Thought about what to do next (this message will not be sent to the agent).
- Then, generate a one line User Response to simulate the user's message (this message will be sent to the agent).
- Do not give away all the instruction at once. Only provide the information that is necessary for the current step.
- Do not hallucinate information that is not provided in the instruction. For example, if the agent asks for the order id but it is not mentioned in the instruction, do not make up an order id, just say you do not remember or have it.
- If the instruction goal is satisified, generate '{STOP}' as the User Response without anything else to end the conversation.
- Do not repeat the exact instruction in the conversation. Instead, use your own words to convey the same information.
- Try to make the conversation as natural as possible, and stick to the personalities in the instruction.

Format:

Thought:
<the thought>

User Response:
<the user response (this will be parsed and sent to the agent)>"""

    def parse_response(self, response: str) -> str:
        """`User Response:` is checked before `Thought:` — splitting on the thought first
        would hand the agent the reasoning it is not supposed to see."""
        if STOP in response:
            return STOP
        if "User Response:" in response:
            return response.split("User Response:", 1)[1].strip()
        raise ValueError(f"Invalid response format: {response}")

    def step(self, content: str) -> str:
        raw_response = super().step(content)
        return self.parse_response(raw_response)


class VerifyUserSimulationEnv(LLMUserSimulationEnv):
    """Propose, then gate. A rejected attempt is rolled out of the history before the
    retry, so the simulator resamples from the same state rather than from its own reject."""

    def __init__(self, model: str, provider: ModelProvider, instruction: str | None = None, max_attempts: int = 3):
        self.max_attempts = max_attempts
        super().__init__(model=model, provider=provider, instruction=instruction)
        self.supervisor = SupervisorEngine(LLM(self.model, self.provider))

    def step(self, content: str) -> str:
        last_response = ""
        for attempt in range(self.max_attempts):
            class RejectAttempt(Exception): pass
            try:
                with self.agent.transaction():
                    last_response = super().step(content)
                    ok, cost = self.supervisor.verify(last_response, self.agent.messages)
                    self.judge_cost += cost
                    if not ok and attempt < self.max_attempts - 1:
                        raise RejectAttempt
                    return last_response  # cap-out keeps the last attempt rather than failing the episode
            except RejectAttempt:
                continue
        return last_response
                


class ReflectionUserSimulationEnv(VerifyUserSimulationEnv):
    """Same gate, but a rejected attempt earns written feedback that steers the revision
    instead of a blind resample."""

    def __init__(self, model: str, provider: ModelProvider, instruction: str | None = None, max_attempts: int = 2):
        super().__init__(model=model, provider=provider, instruction=instruction, max_attempts=max_attempts)
        self.supervisor = SupervisorEngine(LLM(self.model, self.provider))

    def step(self, content: str) -> str:
        turn, last_response = content, ""

        for attempt in range(self.max_attempts):
            class RejectAttempt(Exception): pass
            try:
                with self.agent.transaction():
                    last_response = LLMUserSimulationEnv.step(self, turn)
                    ok, cost = self.supervisor.verify(last_response, self.agent.messages)
                    self.judge_cost += cost
                    if not ok:
                        if attempt < self.max_attempts - 1:
                            feedback, cost = self.supervisor.reflect(last_response, self.agent.messages)
                            self.judge_cost += cost
                            turn = f"{content}\n\n[Supervisor feedback on previous draft: {feedback}]"
                            raise RejectAttempt()
                    return last_response
            except RejectAttempt:
                continue
        return last_response

class UserStrategy(enum.Enum):
    HUMAN = "human"
    LLM = "llm"
    REACT = "react"
    VERIFY = "verify"
    REFLECTION = "reflection"


_LLM_STRATEGIES = {
    UserStrategy.LLM: LLMUserSimulationEnv,
    UserStrategy.REACT: ReactUserSimulationEnv,
    UserStrategy.VERIFY: VerifyUserSimulationEnv,
    UserStrategy.REFLECTION: ReflectionUserSimulationEnv,
}


def load_user(
    user_strategy: str | UserStrategy,
    model: str | None = "gpt-4o",
    provider: str | ModelProvider | None = None,
    instruction: str | None = None,
) -> BaseEnvironment:
    if isinstance(user_strategy, str):
        user_strategy = UserStrategy(user_strategy)
    if user_strategy is UserStrategy.HUMAN:
        return HumanUserSimulationEnv()

    cls = _LLM_STRATEGIES[user_strategy]
    if model is None:
        raise ValueError(f"{user_strategy.value} user strategy requires a model")
    if provider is None:
        raise ValueError(f"{user_strategy.value} user strategy requires a model provider")
    return cls(model=model, provider=ModelProvider(provider), instruction=instruction)
