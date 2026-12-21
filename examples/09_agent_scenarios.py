"""Run the full live scenario suite and print a scorecard (live API, ~7 agent runs; --provider claude|openai)."""
import sys

from openagi_lab.display import parse_agent_example
from openagi_lab.scenarios import run_scenario_suite

provider, run_agent, _, model = parse_agent_example()
sys.exit(run_scenario_suite(run_agent, title=f"AGENT SCENARIO SUITE ({provider})", model=model, provider=provider))
