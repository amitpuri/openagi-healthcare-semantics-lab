"""Run the full live scenario suite with structured, readable verbose output (live API, ~7 agent runs; --provider claude|openai)."""
import sys

from openagi_lab.display import parse_agent_example
from openagi_lab.scenarios import run_scenario_suite

if __name__ == "__main__":
    provider, run_agent, _, model = parse_agent_example()
    title = f"AGENT SCENARIO SUITE (VERBOSE | {provider}" + (f" | {model}" if model else "") + ")"
    sys.exit(run_scenario_suite(run_agent, title=title, verbose=True, model=model, provider=provider))
