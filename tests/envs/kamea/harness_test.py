import json

from kaggle_environments import core_harness, make
from kaggle_environments.envs.kamea import harness


class Adapter:
    get_legal_moves = staticmethod(harness.get_legal_moves)
    make_prompt = staticmethod(harness.generate_prompt)

    def parse_response(self, response, legal_action_strings, *, observation=None):
        return harness.parse_response(response, legal_action_strings)


def test_prompt_and_parser():
    obs = make("kamea").state[0].observation
    moves = list(harness.get_legal_moves(obs).values())
    assert len(moves) == 24
    assert harness.parse_response('{"move":"a1-d4"} then {"move":"F1-F3"}', moves).legal_action == "f1-f3"
    assert harness.parse_response("a1-d4", moves).legal_action is None
    assert harness.parse_response('{"move":"a1-a7"}', moves).legal_action is None
    prompt = harness.generate_prompt(obs, [])
    assert "White (W). Your target is rank 7" in prompt
    assert "a1-d4" not in prompt
    assert "could not be parsed" in harness.generate_prompt(obs, [], "oops")
    assert "a1-a7" in harness.generate_prompt(obs, [], "oops", "a1-a7")


def test_mock_match(monkeypatch):
    replies = iter(["a1-a7"] + "f1-f4 b7-b4 f4-f1 b4-b7".split() * 2)
    prompts = []

    def mock_call(prompt, *args):
        prompts.append(prompt)
        return json.dumps({"move": next(replies)}), dict(
            prompt_tokens=1, generation_tokens=1, total_tokens=2, finish_reason="stop", duration_secs=0
        )

    monkeypatch.setattr(core_harness, "_call_llm", mock_call)
    env = make("kamea")
    env.run([core_harness.create_agent_fn(Adapter(), model_override=("mock", {})) for _ in range(2)])
    assert env.toJSON()["rewards"] == [0, 0]
    assert "repetition" in env.render(mode="ansi")
    assert "a1-a7" in prompts[1]
    assert "Black (B). Your target is rank 1" in prompts[2]
    assert "f1-f4 b7-b4" in prompts[3]
