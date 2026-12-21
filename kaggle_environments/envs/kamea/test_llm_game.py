"""Run a Kamea match with the configured LLM provider."""

from kaggle_environments.local_harness_runner import run_llm_game

if __name__ == "__main__":
    run_llm_game("kamea", caller_file=__file__)
