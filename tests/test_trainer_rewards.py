from kaggle_environments import make


def test_trainer_reward_spans_opponent_turns():
    def alternate(state, env):
        if env.done:
            state[0].status, state[1].status = "ACTIVE", "INACTIVE"
            return state
        mover = 0 if state[0].status == "ACTIVE" else 1
        state[mover].reward += 3
        state[1 - mover].reward -= 1
        state[mover].status, state[1 - mover].status = "INACTIVE", "ACTIVE"
        return state

    env = make(
        {"interpreter": alternate, "renderer": str, "html_renderer": str, "specification": {"agents": [2]}},
        configuration={"episodeSteps": 5},
    )
    trainer = env.train([None, lambda obs: 0])
    trainer.reset()
    _, first, done, _ = trainer.step(0)
    assert not done
    _, second, done, _ = trainer.step(0)
    assert done
    assert first == second == 2
    assert first + second == env.toJSON()["rewards"][0]
