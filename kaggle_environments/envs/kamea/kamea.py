"""Single-game, alternating-turn Kamea for Game Arena."""

import json
import random
from pathlib import Path

from .rules import SQUARES, KameaState, _render, legal_moves, play

specification = json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))
DEFAULT_INVALID_ACTION_REWARD = -1
_FRAMEWORK_FAILURE_STATUSES = ("ERROR", "TIMEOUT")


def _publish(obs, position, label):
    obs.board = position.board
    obs.currentPlayer = position.current_player
    obs.repetitions = position.repetitions
    obs.isTerminal = position.reason is not None
    obs.legalActionStrings = legal_moves(position)
    obs.legalActions = [49 * SQUARES.index(m[:2]) + SQUARES.index(m[-2:]) for m in obs.legalActionStrings]
    obs.observationString = f"{label}\n{_render(position.board)}"


def interpreter(state, env):
    """One seat per side, one game and no cumulative score. Only illegal play forfeits."""
    obs = state[0].observation
    if env.done:
        if not obs.board:
            _publish(obs, KameaState(), "White to move")
        return state

    if any(s.status in _FRAMEWORK_FAILURE_STATUSES for s in state):
        for s in state:
            if s.status != "TIMEOUT":
                s.status = "ERROR"
        obs.isTerminal = True
        obs.legalActions, obs.legalActionStrings = [], []
        cause = "timeout" if any(s.status == "TIMEOUT" for s in state) else "agent error"
        obs.observationString = f"Void ({cause})\n{_render(obs.board)}"
        return state

    seat = obs.currentPlayer
    actor = state[seat]
    action = actor.action
    if isinstance(action, dict):
        action = action.get("submission")
    if actor.status == "INVALID" or type(action) is not int or action not in obs.legalActions:
        for i, s in enumerate(state):
            s.status = "DONE"
            s.reward = DEFAULT_INVALID_ACTION_REWARD if i == seat else -DEFAULT_INVALID_ACTION_REWARD
        obs.isTerminal = True
        obs.legalActions, obs.legalActionStrings = [], []
        obs.observationString = f"{'White' if seat == 0 else 'Black'} forfeits (illegal move)\n{_render(obs.board)}"
        return state

    move = obs.legalActionStrings[obs.legalActions.index(action)]
    position = play(KameaState(obs.board, seat, len(obs.history), obs.repetitions), move)
    obs.history = [*obs.history, move]
    if position.reason:
        for i, s in enumerate(state):
            s.status = "DONE"
            s.reward = 0 if position.winner is None else (1 if position.winner == i else -1)
        result = {None: "Draw", 0: "White wins", 1: "Black wins"}[position.winner]
        label = f"{result} ({position.reason})"
    else:
        actor.status = "INACTIVE"
        state[1 - seat].status = "ACTIVE"
        label = "White to move" if position.current_player == 0 else "Black to move"
    _publish(obs, position, label)
    return state


def renderer(state, env):
    return state[0].observation.observationString + "\n"


def html_renderer():
    return """function renderer({environment, step, parent}) {
      const frame = environment.steps[step][0].observation;
      const board = document.createElement("pre");
      board.style.cssText = "font: bold min(4vw,6vh) monospace; text-align:center";
      board.textContent = frame.observationString;
      parent.replaceChildren(board);
    }"""


def random_agent(observation, configuration):
    return random.choice(observation.legalActions)


agents = {"random": random_agent}
