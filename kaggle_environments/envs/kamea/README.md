# Kamea

Kamea is a two-player, deterministic perfect-information game. A piece changes how it moves when it lands on a new tile. The competing objectives test whether an agent can track a delayed win while evaluating captures.

## Run locally

```python
from kaggle_environments import make

env = make("kamea")
env.run(["random", "random"])
print(env.render(mode="ansi"))
print(env.toJSON()["rewards"])
```

Run the offline tests with `uv run pytest tests/envs/kamea`. For a model match, configure your provider as for other Game Arena harnesses and run `uv run python -m kaggle_environments.envs.kamea.test_llm_game --model MODEL`. Model calls may incur costs. Swap seats between games when comparing models.

## Rules and notation

White moves first from rank 1, Black from rank 7. Each cell displays W, B or an empty dot followed by the tile. Use the tile under the moving piece.

* Red (r) slides horizontally or vertically, blue (b) diagonally and prism (p) either way. Slide one to three squares without jumping.
* Gold (y) jumps two squares along one axis and one along the other.
* Land on an empty square or capture an enemy there. With exactly two pieces against at least three, both survivors move as prisms. Tile colors still count normally.

Win by holding two different colors on the far rank through the opponent's reply. An unbreakable formation wins immediately. Leaving the opponent one piece or no legal move also wins. The third occurrence of a position with the same side to move or 120 individual moves ends play in a draw if no win takes precedence.

## Agent interface

Read `observationString` for the labeled board and `history` for both players' moves. `board` stores only occupants, row-major from a7 to g1. Action IDs are 49 times the zero-based origin index plus the destination index. The parallel lists `legalActions` and `legalActionStrings` map IDs to moves like `c1-c3`. The model prompt omits the list. The harness converts a final JSON object such as `{"move":"c1-c3"}` into a submission.

A win scores +1, a loss −1 and a draw 0 each. Illegal submissions forfeit the single game, including after exhausted format retries. Agent errors and timeouts void both rewards. No network access is required by the rules.
