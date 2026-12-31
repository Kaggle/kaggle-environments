from unittest.mock import patch

import pytest

from kaggle_environments import make
from kaggle_environments.envs.mab.agents import random_agent


@pytest.mark.parametrize("count", [2, 100])
def test_random_agent_can_select_last_bandit(count):
    env = make("mab", configuration={"banditCount": count})
    env.reset(2)
    with patch("kaggle_environments.envs.mab.agents.random.randrange", side_effect=lambda stop: stop - 1):
        action = random_agent(env.state[0].observation, env.configuration)
    assert action == count - 1
    env.step([action, 0])
    assert env.state[0].observation.lastActions == [count - 1, 0]
