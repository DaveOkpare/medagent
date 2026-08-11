from agent import ClinicalTriageEnv
from runner import SimulationRunner
from tools import toolset
from user import UserStrategy, load_user
from utils import ModelProvider

# 1. Instantiate the Assistant (Agent under test)
assistant_env = ClinicalTriageEnv(
    model="gpt-4o",
    provider=ModelProvider.OPENAI,
    tools=toolset,
)

# 2. Instantiate the User Simulator
user_env = load_user(
    user_strategy=UserStrategy.LLM,
    model="gpt-4o",
    provider=ModelProvider.OPENAI,
)

# 3. Create the Orchestrator
runner = SimulationRunner(
    agent_env=assistant_env,
    user_env=user_env,
    output_dir="simulation_traces",
)

# 4. Execute the interaction loop and generate trace file
result = runner.run_episode(
    instruction="You have a severe headache and high fever for 3 days. You recently treated malaria, you have your records with them. Ask for advice and request an appointment. When you are asked for your patient ID, provide PT000001.",
    max_turns=10,
    episode_id="triage_test_005",
)