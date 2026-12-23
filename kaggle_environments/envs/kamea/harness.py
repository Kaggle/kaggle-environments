"""Enumerable actions for Kamea on Game Arena."""

from typing import Any, Mapping, Sequence

from kaggle_environments.core_harness import ParseResult, parse_json_action, render_rethink_suffix
from kaggle_environments.envs.kamea.rules import RULES

FORMAT = """
Respond with a brief explanation of your move followed by your final move in a JSON block.
Use source-destination, with files a to g from left to right and ranks 7 to 1 from top to bottom.
```json
{{"move": "<source>-<destination>"}}
```
For example: {{"move": "c1-c3"}}"""
KAMEA_PROMPT_TEMPLATE = (
    """{rules}

{board}
Moves from the start, alternating White then Black: {history}
You are {side}. Your target is rank {target}.
"""
    + FORMAT
)
RETHINK_ILLEGAL = (
    "\nYou suggested {previous_action}, which is illegal. Check the starting tile and path and choose a legal move."
)
RETHINK_UNPARSABLE = "\nYour last response could not be parsed: {previous_response}\nTry again." + FORMAT


def get_legal_moves(observation: Mapping[str, Any]) -> dict[int, str]:
    return dict(zip(observation["legalActions"], observation["legalActionStrings"], strict=True))


def generate_prompt(
    observation: Mapping[str, Any],
    move_history: list[str],
    previous_response: str | None = None,
    previous_action: str | None = None,
) -> str:
    # The observation covers both seats. move_history only covers this agent.
    side, target = (("White (W)", 7), ("Black (B)", 1))[observation["playerId"]]
    prompt = KAMEA_PROMPT_TEMPLATE.format(
        rules=RULES,
        board=observation["observationString"],
        history=" ".join(observation["history"]) or "none",
        side=side,
        target=target,
    )
    return prompt + render_rethink_suffix(RETHINK_ILLEGAL, RETHINK_UNPARSABLE, previous_response, previous_action)


def parse_response(response: str, legal_action_strings: Sequence[str]) -> ParseResult:
    return parse_json_action(response, legal_action_strings)
