from datetime import datetime
from enum import Enum
import json
import logging
from pathlib import Path

from base import BaseEnvironment
from user import STOP


logger = logging.getLogger(__name__)

class Status(str, Enum):
    COMPLETED = "COMPLETED"
    GOAL_SATISFIED = "GOAL_SATISFIED"
    MAX_TURNS = "MAX_TURNS_EXCEEDED"

class SimulationRunner:
    """Orchestrator: Executes the interactive loop between an Agent and a User Simulator,
    aggregates metrics, and logs traces to disk.
    """

    def __init__(
        self, 
        agent_env: BaseEnvironment, 
        user_env: BaseEnvironment, 
        output_dir: str | Path = "logs"
    ) -> None:
        self.agent_env = agent_env
        self.user_env = user_env
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def run_episode(
        self, 
        instruction: str, 
        max_turns: int = 15, 
        episode_id: str | None = None
    ):
        episode_id = episode_id or datetime.now().strftime("%Y%m%d_%H%M%S")

        self.agent_env.reset(instruction)
        user_message = self.user_env.reset(instruction)

        status = Status.COMPLETED
        logger.info(f"Starting episode {episode_id}")

        for turn_idx in range(1, max_turns + 1):
            if STOP in user_message:
                status = Status.GOAL_SATISFIED
                break
        
            agent_message = self.agent_env.step(user_message)

            user_message = self.user_env.step(agent_message)
        
        if STOP in user_message:
            status = Status.GOAL_SATISFIED
        else:
            status = Status.MAX_TURNS
        
        total_cost = self.agent_env.get_total_cost() + self.user_env.get_total_cost()

        messages = [
            msg for msg in getattr(self.agent_env, "traces", []) 
            if msg.get("content") or msg.get("tool_calls")
        ]

        trace_record = {
            "episode_id": episode_id,
            "timestamp": datetime.now().isoformat(),
            "status": status,
            "instruction": instruction,
            "metrics": {
                "total_turns": turn_idx,
                "total_cost_usd": round(total_cost, 6),
            },
            "messages": messages,
        }

        log_file = self.output_dir / f"trace_{episode_id}.json"
        with open(log_file, "w", encoding="utf-8") as f:
            json.dump(trace_record, f, indent=2)

        logger.info(f"Episode {episode_id} finished with status '{status}'. Trace saved to {log_file}")
        return trace_record


