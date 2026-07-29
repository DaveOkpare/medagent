import argparse
from pathlib import Path

import pipeline
import tooluse

BASE_DIR = Path(__file__).resolve().parent
SKILL_CONFIGS = [
    "reading_comprehension.yaml",
    "text_modification.yaml",
    "tool_use.yaml",
    "tool_use_real.yaml",
    "tool_use_sessions.yaml",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the AgentInstruct demo for all skills")
    parser.add_argument("--max-seeds", type=int, default=1, help="seeds per skill")
    args = parser.parse_args()

    for name in SKILL_CONFIGS:
        config_path = BASE_DIR / "configs" / name
        print(f"=== {name} ===")
        if name.startswith("tool_use"):
            tooluse.run_tool_use(config_path, args.max_seeds)
        else:
            pipeline.run_skill(config_path, args.max_seeds)


if __name__ == "__main__":
    main()
