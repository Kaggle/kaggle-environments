import pytest

from kaggle_environments import make
from kaggle_environments.errors import DeadlineExceeded


def first(obs, config):
    return obs.legalActions[0]


def test_random_match():
    env = make("kamea")
    assert len(env.state[0].observation.legalActions) == 24
    assert "White to move" in env.render(mode="ansi")
    env.run(["random", "random"])
    assert env.toJSON()["statuses"] == ["DONE", "DONE"]
    assert env.toJSON()["rewards"] in ([0, 0], [1, -1], [-1, 1])
    assert 1 < len(env.steps) <= 121
    assert env.state[0].observation.isTerminal
    assert env.steps[0][0].observation.history == []


@pytest.mark.parametrize("seat", [0, 1])
@pytest.mark.parametrize("failure", [RuntimeError, DeadlineExceeded])
def test_provider_failure(seat, failure):
    def crash(obs, config):
        raise failure("unavailable")

    agents = [first, first]
    agents[seat] = crash
    env = make("kamea")
    env.run(agents)
    statuses = ["ERROR", "ERROR"]
    if failure is DeadlineExceeded:
        statuses[seat] = "TIMEOUT"
    assert env.toJSON()["statuses"] == statuses
    assert env.toJSON()["rewards"] == [None, None]
    assert "Void" in env.render(mode="ansi")


@pytest.mark.parametrize("seat", [0, 1])
@pytest.mark.parametrize("bad", [0, {"submission": -1}, {"submission": True}, "bad", None])
def test_illegal_forfeit(seat, bad):
    agents = [first, first]
    agents[seat] = lambda obs, config: bad
    env = make("kamea")
    env.run(agents)
    assert env.toJSON()["statuses"] == ["DONE", "DONE"]
    assert env.toJSON()["rewards"] == ([-1, 1] if seat == 0 else [1, -1])


@pytest.mark.parametrize(
    "moves,rewards,reason",
    [
        ("f1-f3 e7-e4 b1-e4 g7-e5 e4-b7 a7-d4 g1-d4 e5-e2 d4-d7", [1, -1], "territory"),
        ("c1-c4 f7-c4 g1-e3 c4-f1 e1-d3 f1-d1 d3-e2 d1-e3 a1-d4 g7-d4 e2-e3 d4-e3", [-1, 1], "capture"),
        ("f1-f4 b7-b4 f4-f1 b4-b7 " * 2, [0, 0], "repetition"),
    ],
)
def test_play(moves, rewards, reason):
    env = make("kamea")
    for move in moves.split():
        obs = env.state[0].observation
        actions = [None, None]
        actions[obs.currentPlayer] = obs.legalActions[obs.legalActionStrings.index(move)]
        env.step(actions)
    assert env.done
    assert env.toJSON()["rewards"] == rewards
    assert reason in env.render(mode="ansi")
