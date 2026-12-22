import json
from collections import deque

from kaggle_environments import make
from kaggle_environments.envs.tide_shift import tide_shift as ts
from kaggle_environments.errors import DeadlineExceeded


def _blank_env(size=12, step=0, **config_overrides):
    cfg = {"episodeSteps": 200, "boardSize": size, "seed": 42, **config_overrides}
    env = make("tide_shift", configuration=cfg)
    obs0 = env.state[0].observation
    obs0.board = {
        "size": size,
        "tiles": [[ts.TILE_WATER for _ in range(size)] for _ in range(size)],
        "currents": [["" for _ in range(size)] for _ in range(size)],
        "fragments": [],
        "stashes": [],
    }
    h0 = ts._new_nursery("h0", (2, 2), "HOME", 0, env.configuration.centralNurseryBatchLimit)
    h1 = ts._new_nursery("h1", (size - 3, size - 3), "HOME", 1, env.configuration.centralNurseryBatchLimit)
    obs0.board["tiles"][2][2] = ts.TILE_NURSERY
    obs0.board["tiles"][size - 3][size - 3] = ts.TILE_NURSERY
    obs0.nurseries = [h0, h1]
    obs0.players = [
        {"score": 0, "units_built": 0, "build_reserve": 0, "claimed_bridges": [], "units": {}},
        {"score": 0, "units_built": 0, "build_reserve": 0, "claimed_bridges": [], "units": {}},
    ]
    cycle = env.configuration.tideCycleTurns
    obs0.tide = {"phase": (step // cycle) % 2, "turns_to_flip": cycle - (step % cycle)}
    obs0._patches = []
    obs0.step = step
    env.steps = [env.state] * (step + 1)
    return env


def _add_unit(env, player, uid, utype, pos, calcium=0, algae=0, bio_cement=0, cooldown=0, docked=None, idle=0):
    unit = ts._new_unit(utype, pos)
    unit["cargo"] = {"calcium": calcium, "algae": algae, "bio_cement": bio_cement}
    unit["move_cooldown"] = cooldown
    unit["docked_nursery"] = docked
    unit["nursery_idle_turns"] = idle
    env.state[0].observation.players[player]["units"][uid] = unit
    if docked is not None:
        nursery = next(n for n in env.state[0].observation.nurseries if n["id"] == docked)
        if player not in nursery["docked_players"]:
            nursery["docked_players"] = sorted(nursery["docked_players"] + [player])
    return unit


def _add_central(env, nid, pos, batches_left=None, dormant_turns=0):
    limit = env.configuration.centralNurseryBatchLimit if batches_left is None else batches_left
    nursery = ts._new_nursery(nid, pos, "CENTRAL", None, limit)
    nursery["dormant_turns"] = dormant_turns
    obs0 = env.state[0].observation
    obs0.nurseries.append(nursery)
    obs0.board["tiles"][pos[1]][pos[0]] = ts.TILE_NURSERY
    return nursery


# --- Smoke & lifecycle ------------------------------------------------------


def test_episode_completes_with_pass_agents():
    env = make("tide_shift", configuration={"episodeSteps": 20, "seed": 7})
    steps = env.run(["pass", "pass"])
    data = env.toJSON()
    assert data["name"] == "tide_shift"
    assert data["statuses"] == ["DONE", "DONE"]
    assert data["rewards"] == [0, 0]
    assert len(steps) == 20


def test_random_and_starter_agents_complete():
    env = make("tide_shift", configuration={"episodeSteps": 40, "seed": 11})
    env.run(["random", "starter"])
    data = env.toJSON()
    assert data["statuses"] == ["DONE", "DONE"]
    assert all(isinstance(r, int) for r in data["rewards"])


def test_renderers_and_train_wrapper():
    env = make("tide_shift", configuration={"episodeSteps": 6, "seed": 3})
    env.run(["pass", "pass"])
    ansi = env.render(mode="ansi")
    assert isinstance(ansi, str) and "Step" in ansi
    assert isinstance(ts.html_renderer(), str)
    parsed = json.loads(env.render(mode="json"))
    assert parsed["name"] == "tide_shift"

    trainer = env.train([None, "pass"])
    obs = trainer.reset()
    assert obs["player"] == 0
    obs2, reward, done, _ = trainer.step({"units": {}, "build": []})
    assert obs2["step"] == 1
    assert reward == 0
    assert not done


def test_seed_scrubbed_and_deterministic():
    e1 = make("tide_shift", configuration={"episodeSteps": 5, "seed": 999})
    e1.run(["pass", "pass"])
    assert e1.toJSON()["configuration"].get("seed") is None
    assert e1.info.get("seed") == 999

    e2 = make("tide_shift", configuration={"episodeSteps": 5, "seed": 999})
    e2.run(["pass", "pass"])
    assert dict(e1.state[0].observation.board) == dict(e2.state[0].observation.board)
    assert list(e1.state[0].observation.nurseries) == list(e2.state[0].observation.nurseries)


def test_agent_observations_hide_patches_and_match_across_players():
    seen = {}

    def recorder(obs):
        if obs["step"] == 0:
            seen[obs["player"]] = dict(obs)
        return {"units": {}, "build": []}

    env = make("tide_shift", configuration={"episodeSteps": 3, "seed": 5})
    env.run([recorder, recorder])
    assert "_patches" not in seen[0]
    assert "_patches" not in seen[1]
    assert seen[0]["player"] == 0
    assert seen[1]["player"] == 1
    for key in ("step", "tide", "board", "nurseries", "players"):
        assert seen[0][key] == seen[1][key]


# --- Map generation ---------------------------------------------------------


def test_generated_map_symmetry_and_connectivity():
    env = make("tide_shift", configuration={"boardSize": 32, "seed": 123})
    obs = env.state[0].observation
    size = obs.board["size"]
    tiles = obs.board["tiles"]
    currents = obs.board["currents"]

    for y in range(size):
        for x in range(size):
            mx, my = size - 1 - x, size - 1 - y
            assert tiles[y][x] == tiles[my][mx]
            assert currents[my][mx] == ts.OPPOSITE_CURRENT[currents[y][x]]

    frags = {(f["pos"][0], f["pos"][1]): (f["kind"], f["count"]) for f in obs.board["fragments"]}
    assert len(frags) > 0
    for (x, y), (kind, count) in frags.items():
        mx, my = size - 1 - x, size - 1 - y
        assert tiles[y][x] == ts.TILE_WATER
        assert 1 <= count <= ts.MAX_FRAGMENTS_PER_TILE
        assert frags[(mx, my)] == (kind, count)
        assert ts._fragment_band(x, y, size) == kind

    assert len(obs.nurseries) == 6
    ring_anchors = []
    for n in obs.nurseries:
        nx, ny = n["pos"]
        assert tiles[ny][nx] == ts.TILE_NURSERY
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                assert tiles[ny + dy][nx + dx] == ts.TILE_WATER
        ring_anchors.append((nx, ny - 1))

    visited = {ring_anchors[0]}
    queue = deque([ring_anchors[0]])
    while queue:
        cx, cy = queue.popleft()
        for dx, dy in ts.DIRS.values():
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < size and 0 <= ny < size and (nx, ny) not in visited and ts._walkable(tiles[ny][nx]):
                visited.add((nx, ny))
                queue.append((nx, ny))
    for anchor in ring_anchors:
        assert anchor in visited
    for pl in obs.players:
        assert len(pl["units"]) == 2
        for unit in pl["units"].values():
            assert tuple(unit["pos"]) in visited
    for uid in ("u0", "u1"):
        p0_pos = tuple(obs.players[0]["units"][uid]["pos"])
        p1_pos = tuple(obs.players[1]["units"][uid]["pos"])
        assert p1_pos == (size - 1 - p0_pos[0], size - 1 - p0_pos[1])

    # Restoring all bleached coral links player 0's home and all 4 central nurseries, with no single-tile cut vertices.
    bleached_tiles = [
        [ts.TILE_CORAL_0 if tiles[y][x] == ts.TILE_BLEACHED else tiles[y][x] for x in range(size)] for y in range(size)
    ]
    cfg = ts._read_cfg(env.configuration)

    def _claimed_bridge_count(grid):
        probe_players = [
            {"score": 0, "units_built": 0, "build_reserve": 0, "claimed_bridges": [], "units": {}},
            {"score": 0, "units_built": 0, "build_reserve": 0, "claimed_bridges": [], "units": {}},
        ]
        ts._score_restorations(probe_players, obs.nurseries, grid, size, [], [(0, (0, 0))], cfg)
        return len(probe_players[0]["claimed_bridges"])

    assert _claimed_bridge_count(bleached_tiles) == 4
    for y in range(size):
        for x in range(size):
            if bleached_tiles[y][x] == ts.TILE_CORAL_0:
                bleached_tiles[y][x] = ts.TILE_WATER
                assert _claimed_bridge_count(bleached_tiles) == 4
                bleached_tiles[y][x] = ts.TILE_CORAL_0


# --- Invalid actions & framework failures -----------------------------------


def test_malformed_inner_actions_default_to_pass():
    env = make("tide_shift", configuration={"episodeSteps": 4, "seed": 1})
    bad_inner = {"units": {"u0": ["BOGUS"], "u1": 123, "missing": ["NORTH"]}, "build": "not-a-list"}
    env.step([bad_inner, {"units": "nope", "build": ["INVALID_TYPE", 99]}])
    assert [s.status for s in env.state] == ["ACTIVE", "ACTIVE"]


def test_non_object_action_coerced_and_invalid_status_ends_episode():
    env = _blank_env()
    # kaggle-environments' default_schema replaces non-dict values with the object default before interpreter runs.
    env.step(["not-a-dict", {"units": {}, "build": []}])
    assert [s.status for s in env.state] == ["ACTIVE", "ACTIVE"]

    env.state[0].status = "INVALID"
    out = ts.interpreter(env.state, env)
    assert [s.status for s in out] == ["INVALID", "DONE"]


def test_agent_error_and_timeout_end_episode():
    env = _blank_env()
    env.step([RuntimeError("boom"), {"units": {}, "build": []}])
    assert [s.status for s in env.state] == ["ERROR", "DONE"]
    assert [s.reward for s in env.state] == [None, 0]

    env2 = _blank_env()
    env2.step([{"units": {}, "build": []}, DeadlineExceeded("slow")])
    assert [s.status for s in env2.state] == ["DONE", "TIMEOUT"]
    assert [s.reward for s in env2.state] == [0, None]


# --- Movement & collisions --------------------------------------------------


def test_current_dash_and_blocking():
    env = _blank_env()
    obs = env.state[0].observation
    obs.board["currents"][5][4] = "E"
    _add_unit(env, 0, "u0", "PARROTFISH", (4, 5))
    env.step([{"units": {"u0": ["EAST"]}}, {}])
    assert env.state[0].observation.players[0]["units"]["u0"]["pos"] == [6, 5]

    # Tile 2 blocked by stationary unit -> stop on tile 1.
    env2 = _blank_env()
    env2.state[0].observation.board["currents"][5][4] = "E"
    _add_unit(env2, 0, "u0", "PARROTFISH", (4, 5))
    _add_unit(env2, 1, "u0", "PARROTFISH", (6, 5))
    env2.step([{"units": {"u0": ["EAST"]}}, {}])
    assert env2.state[0].observation.players[0]["units"]["u0"]["pos"] == [5, 5]

    # Tile 1 occupied pre-move -> downgraded to 1-tile move even if tile 1 occupant leaves.
    env3 = _blank_env()
    env3.state[0].observation.board["currents"][5][4] = "E"
    _add_unit(env3, 0, "u0", "PARROTFISH", (4, 5))
    _add_unit(env3, 0, "u1", "PARROTFISH", (5, 5))
    env3.step([{"units": {"u0": ["EAST"], "u1": ["SOUTH"]}}, {}])
    assert env3.state[0].observation.players[0]["units"]["u0"]["pos"] == [5, 5]
    assert env3.state[0].observation.players[0]["units"]["u1"]["pos"] == [5, 6]

    # Rival coral on tile 1 cancels boost and applies cooldown 1.
    env4 = _blank_env()
    env4.state[0].observation.board["currents"][5][4] = "E"
    env4.state[0].observation.board["tiles"][5][5] = ts.TILE_CORAL_1
    _add_unit(env4, 0, "u0", "WRASSE", (4, 5))
    env4.step([{"units": {"u0": ["EAST"]}}, {}])
    u0 = env4.state[0].observation.players[0]["units"]["u0"]
    assert u0["pos"] == [5, 5]
    assert u0["move_cooldown"] == 1


def test_crab_cooldowns_still_current_and_rival_coral():
    env = _blank_env()
    obs = env.state[0].observation
    obs.board["tiles"][5][5] = ts.TILE_CORAL_0
    obs.board["currents"][5][6] = "E"
    obs.board["currents"][5][7] = "E"
    obs.board["tiles"][5][8] = ts.TILE_CORAL_1
    obs.board["fragments"] = [{"pos": [4, 5], "kind": "CALCIUM", "count": 3}]
    _add_unit(env, 0, "u0", "CRAB", (4, 5))

    # Bulk harvest takes 2 fragments per turn.
    env.step([{"units": {"u0": ["HARVEST"]}}, {}])
    obs = env.state[0].observation
    assert obs.players[0]["units"]["u0"]["cargo"]["calcium"] == 2
    assert obs.board["fragments"] == [{"pos": [4, 5], "kind": "CALCIUM", "count": 1}]

    # Stepping onto friendly blooming coral skips cooldown without a current.
    env.step([{"units": {"u0": ["EAST"]}}, {}])
    u0 = env.state[0].observation.players[0]["units"]["u0"]
    assert u0["pos"] == [5, 5]
    assert u0["move_cooldown"] == 0

    # Stepping off friendly coral onto still water sets cooldown 1.
    env.step([{"units": {"u0": ["EAST"]}}, {}])
    assert env.state[0].observation.players[0]["units"]["u0"]["move_cooldown"] == 1

    # Cannot move during cooldown; passing clears it.
    env.step([{"units": {"u0": ["EAST"]}}, {}])
    u0 = env.state[0].observation.players[0]["units"]["u0"]
    assert u0["pos"] == [6, 5]
    assert u0["move_cooldown"] == 0

    # Moving with current onto water skips cooldown.
    env.step([{"units": {"u0": ["EAST"]}}, {}])
    u0 = env.state[0].observation.players[0]["units"]["u0"]
    assert u0["pos"] == [7, 5]
    assert u0["move_cooldown"] == 0

    # Moving with current onto rival coral cancels boost and sets cooldown 2.
    env.step([{"units": {"u0": ["EAST"]}}, {}])
    u0 = env.state[0].observation.players[0]["units"]["u0"]
    assert u0["pos"] == [8, 5]
    assert u0["move_cooldown"] == 2


def test_collisions_swaps_and_weights():
    env = _blank_env()
    # Friendly adjacent swap succeeds.
    _add_unit(env, 0, "u0", "PARROTFISH", (4, 4))
    _add_unit(env, 0, "u1", "CRAB", (5, 4))
    # Friendly tie (even different weights) bounces both.
    _add_unit(env, 0, "u2", "CRAB", (4, 7))
    _add_unit(env, 0, "u3", "PARROTFISH", (6, 7))
    # Enemy collision: Crab beats Parrotfish.
    _add_unit(env, 0, "u4", "CRAB", (7, 4))
    _add_unit(env, 1, "u0", "PARROTFISH", (9, 4))
    # Enemy head-on swap bounces both.
    _add_unit(env, 0, "u5", "CRAB", (7, 7))
    _add_unit(env, 1, "u1", "PARROTFISH", (8, 7))

    env.step(
        [
            {
                "units": {
                    "u0": ["EAST"],
                    "u1": ["WEST"],
                    "u2": ["EAST"],
                    "u3": ["WEST"],
                    "u4": ["EAST"],
                    "u5": ["EAST"],
                }
            },
            {"units": {"u0": ["WEST"], "u1": ["WEST"]}},
        ]
    )
    p0 = env.state[0].observation.players[0]["units"]
    p1 = env.state[0].observation.players[1]["units"]
    assert p0["u0"]["pos"] == [5, 4] and p0["u1"]["pos"] == [4, 4]
    assert p0["u2"]["pos"] == [4, 7] and p0["u3"]["pos"] == [6, 7]
    assert p0["u4"]["pos"] == [8, 4] and p1["u0"]["pos"] == [9, 4]
    assert p0["u5"]["pos"] == [7, 7] and p1["u1"]["pos"] == [8, 7]


# --- Gathering, stashing, poaching ------------------------------------------


def test_harvest_drop_and_poach():
    env = _blank_env()
    obs = env.state[0].observation
    obs.board["fragments"] = [{"pos": [5, 5], "kind": "CALCIUM", "count": 1}]
    obs.board["tiles"][6][5] = ts.TILE_CORAL_0
    _add_unit(env, 0, "u0", "PARROTFISH", (5, 5))
    _add_unit(env, 0, "u1", "WRASSE", (5, 6), calcium=1)
    _add_unit(env, 1, "u0", "PARROTFISH", (6, 6))

    env.step([{"units": {"u0": ["HARVEST"], "u1": ["DROP", "CALCIUM"]}}, {}])
    obs = env.state[0].observation
    assert obs.players[0]["units"]["u0"]["cargo"]["calcium"] == 1
    assert obs.board["fragments"] == []
    assert obs.board["stashes"] == [{"pos": [5, 6], "calcium": 1, "algae": 0, "bio_cement": 0}]

    env.step([{"units": {"u1": ["WEST"]}}, {"units": {"u0": ["WEST"]}}])
    # Rival stands on P0's coral with cooldown 1, still allowed to poach.
    assert env.state[0].observation.players[1]["units"]["u0"]["move_cooldown"] == 1
    env.step([{}, {"units": {"u0": ["PICKUP", "CALCIUM"]}}])
    obs = env.state[0].observation
    assert obs.players[1]["units"]["u0"]["cargo"]["calcium"] == 1
    assert obs.players[1]["units"]["u0"]["move_cooldown"] == 0
    assert obs.board["stashes"] == []


# --- Nurseries, docking, dormancy, idle pulse -------------------------------


def test_nursery_pairing_half_slot_cap_and_rival_tie():
    env = _blank_env(centralNurserySlots=2)
    _add_central(env, "c0", (6, 6))
    # Two matching friendly deposits pair into 1 slot; rival tie on the last open slot bounces both.
    _add_unit(env, 0, "u0", "PARROTFISH", (5, 6), calcium=1)
    _add_unit(env, 0, "u1", "PARROTFISH", (6, 5), algae=1)
    _add_unit(env, 0, "u2", "PARROTFISH", (5, 5), calcium=1)
    _add_unit(env, 1, "u0", "PARROTFISH", (7, 6), algae=1)
    _add_unit(env, 1, "u1", "PARROTFISH", (6, 7), algae=1)

    env.step(
        [
            {
                "units": {
                    "u0": ["DEPOSIT", "CALCIUM", "c0"],
                    "u1": ["DEPOSIT", "ALGAE", "c0"],
                    "u2": ["DEPOSIT", "CALCIUM", "c0"],
                }
            },
            {"units": {"u0": ["DEPOSIT", "ALGAE", "c0"], "u1": ["DEPOSIT", "ALGAE", "c0"]}},
        ]
    )
    obs = env.state[0].observation
    c0 = next(n for n in obs.nurseries if n["id"] == "c0")
    assert len(c0["slots"]) == 2
    assert c0["slots"][0]["owner"] == 0 and c0["slots"][0]["turns_left"] == 2
    assert c0["slots"][1]["owner"] == 1 and c0["slots"][1]["turns_left"] == -1
    assert obs.players[0]["units"]["u2"]["cargo"]["calcium"] == 1
    assert obs.players[1]["units"]["u1"]["cargo"]["algae"] == 1

    # Rival tie on last open slot: half vs. half bounces both, while full pair beats a lone half-slot.
    env2 = _blank_env(centralNurserySlots=1)
    _add_central(env2, "c0", (6, 6))
    _add_unit(env2, 0, "u0", "PARROTFISH", (5, 6), calcium=1)
    _add_unit(env2, 1, "u0", "PARROTFISH", (7, 6), algae=1)
    env2.step([{"units": {"u0": ["DEPOSIT", "CALCIUM", "c0"]}}, {"units": {"u0": ["DEPOSIT", "ALGAE", "c0"]}}])
    c0_2 = next(n for n in env2.state[0].observation.nurseries if n["id"] == "c0")
    assert c0_2["slots"] == []
    assert env2.state[0].observation.players[0]["units"]["u0"]["cargo"]["calcium"] == 1
    assert env2.state[0].observation.players[1]["units"]["u0"]["cargo"]["algae"] == 1

    _add_unit(env2, 0, "u1", "PARROTFISH", (6, 5), algae=1)
    env2.step(
        [
            {"units": {"u0": ["DEPOSIT", "CALCIUM", "c0"], "u1": ["DEPOSIT", "ALGAE", "c0"]}},
            {"units": {"u0": ["DEPOSIT", "ALGAE", "c0"]}},
        ]
    )
    c0_2 = next(n for n in env2.state[0].observation.nurseries if n["id"] == "c0")
    assert len(c0_2["slots"]) == 1 and c0_2["slots"][0]["owner"] == 0 and c0_2["slots"][0]["turns_left"] == 2
    assert env2.state[0].observation.players[1]["units"]["u0"]["cargo"]["algae"] == 1


def test_docking_and_same_turn_boost_and_withdraw_fallback():
    env = _blank_env()
    _add_unit(env, 0, "u0", "WRASSE", (2, 1), algae=1)
    _add_unit(env, 0, "u1", "PARROTFISH", (1, 2), calcium=1)
    _add_unit(env, 0, "u2", "PARROTFISH", (3, 2), bio_cement=1)

    env.step(
        [
            {
                "units": {
                    "u0": ["DOCK", "h0"],
                    "u1": ["DEPOSIT", "CALCIUM", "h0"],
                    "u2": ["DEPOSIT", "BIO_CEMENT", "h0"],
                }
            },
            {},
        ]
    )
    obs = env.state[0].observation
    assert obs.players[0]["build_reserve"] == 1
    assert obs.nurseries[0]["docked_players"] == [0]

    # Wrasse deposits algae while docked -> completes 3-turn batch (ticks to 2) and stays docked.
    env.step([{"units": {"u0": ["DEPOSIT", "ALGAE", "h0"], "u1": ["WITHDRAW", "h0"]}}, {}])
    obs = env.state[0].observation
    assert obs.nurseries[0]["slots"][0]["turns_left"] == 2
    assert obs.players[0]["units"]["u0"]["docked_nursery"] == "h0"
    assert obs.players[0]["build_reserve"] == 0
    assert obs.players[0]["units"]["u1"]["cargo"]["bio_cement"] == 1


def test_play_example_turns_99_to_101():
    env = _blank_env(step=99)
    obs = env.state[0].observation
    obs.board["currents"][5][4] = "E"
    obs.board["currents"][8][8] = "E"
    obs.board["tiles"][2][5] = ts.TILE_CORAL_0
    obs.board["tiles"][2][6] = ts.TILE_CORAL_1
    obs.board["tiles"][2][7] = ts.TILE_BLEACHED
    obs._patches = [[[5, 2], [6, 2], [7, 2]]]
    obs.board["tiles"][3][5] = ts.TILE_CORAL_0
    obs.board["stashes"] = [{"pos": [5, 3], "calcium": 1, "algae": 0, "bio_cement": 0}]
    obs.board["fragments"] = [
        {"pos": [6, 6], "kind": "ALGAE", "count": 1},
        {"pos": [8, 8], "kind": "CALCIUM", "count": 1},
    ]

    c0 = _add_central(env, "c0", (5, 7), batches_left=1)
    c0["slots"] = [
        {"owner": 1, "calcium": 1, "algae": 1, "turns_left": 1, "expires_in": -1},
        {"owner": 0, "calcium": 1, "algae": 1, "turns_left": 2, "expires_in": -1},
    ]
    c0["outputs"] = [{"owner": 0, "unlocks_in": 6}]
    obs.nurseries[0]["slots"] = [{"owner": 0, "calcium": 1, "algae": 0, "turns_left": -1, "expires_in": 4}]

    obs.players[0]["score"] = 18
    obs.players[0]["build_reserve"] = 4
    obs.players[0]["units_built"] = 2
    obs.players[1]["score"] = 19
    obs.players[1]["build_reserve"] = 1
    obs.players[1]["units_built"] = 2

    _add_unit(env, 0, "u0", "PARROTFISH", (7, 1), bio_cement=1)
    _add_unit(env, 0, "u1", "PARROTFISH", (4, 5), calcium=1)
    _add_unit(env, 0, "u2", "CRAB", (4, 6), calcium=2, algae=1)
    _add_unit(env, 0, "u3", "WRASSE", (2, 1), algae=1, docked="h0")

    _add_unit(env, 1, "u0", "PARROTFISH", (6, 6))
    _add_unit(env, 1, "u1", "PARROTFISH", (5, 4))
    _add_unit(env, 1, "u2", "CRAB", (8, 8), calcium=1)
    _add_unit(env, 1, "u3", "WRASSE", (6, 8), docked="c0")

    # Turn 99
    env.step(
        [
            {
                "units": {
                    "u0": ["RESTORE", "SOUTH"],
                    "u1": ["EAST"],
                    "u2": ["WITHDRAW", "c0"],
                    "u3": ["DEPOSIT", "ALGAE", "h0"],
                },
                "build": ["PARROTFISH"],
            },
            {"units": {"u0": ["HARVEST"], "u1": ["NORTH"], "u2": ["HARVEST"], "u3": ["PASS"]}},
        ]
    )
    obs = env.state[0].observation
    c0 = next(n for n in obs.nurseries if n["id"] == "c0")
    assert obs.players[0]["score"] == 24
    assert obs.players[0]["build_reserve"] == 2
    assert obs.players[0]["units_built"] == 3
    assert obs.players[0]["units"]["u1"]["pos"] == [6, 5]
    assert obs.players[0]["units"]["u2"]["cargo"]["bio_cement"] == 1
    assert obs.players[0]["units"]["u3"]["docked_nursery"] == "h0"
    assert obs.players[0]["units"]["u4"]["pos"] == [1, 2]
    assert obs.nurseries[0]["slots"][0]["turns_left"] == 2
    assert c0["dormant_turns"] == 25
    assert c0["docked_players"] == [1]
    assert c0["slots"] == [{"owner": 0, "calcium": 1, "algae": 1, "turns_left": 1, "expires_in": -1}]
    assert c0["outputs"] == [{"owner": 1, "unlocks_in": 8}]
    assert obs.players[1]["units"]["u1"]["move_cooldown"] == 1
    assert obs.players[1]["units"]["u3"]["docked_nursery"] == "c0"
    assert obs.tide == {"phase": 1, "turns_to_flip": 100}
    assert obs.board["currents"][8][8] == "W"

    # Turn 100
    env.step(
        [
            {"units": {"u2": ["WEST"]}},
            {"units": {"u1": ["PICKUP", "CALCIUM"], "u2": ["WEST"], "u3": ["WITHDRAW", "c0"]}},
        ]
    )
    obs = env.state[0].observation
    c0 = next(n for n in obs.nurseries if n["id"] == "c0")
    assert obs.players[0]["units"]["u2"]["move_cooldown"] == 1
    assert obs.players[1]["units"]["u1"]["cargo"]["calcium"] == 1
    assert obs.players[1]["units"]["u1"]["move_cooldown"] == 0
    assert obs.players[1]["units"]["u2"]["pos"] == [7, 8]
    assert obs.players[1]["units"]["u2"]["move_cooldown"] == 0
    assert obs.players[1]["units"]["u3"]["cargo"]["bio_cement"] == 1
    assert c0["dormant_turns"] == 23
    assert c0["outputs"] == [{"owner": 0, "unlocks_in": 8}]
    assert obs.nurseries[0]["slots"][0]["turns_left"] == 1

    # Turn 101
    env.step([{}, {}])
    obs = env.state[0].observation
    c0 = next(n for n in obs.nurseries if n["id"] == "c0")
    assert c0["dormant_turns"] == 21
    assert c0["outputs"] == [{"owner": 0, "unlocks_in": 6}]
    assert obs.nurseries[0]["outputs"] == [{"owner": 0, "unlocks_in": 8}]
    assert obs.players[0]["units"]["u2"]["move_cooldown"] == 0


def test_half_slot_expiry_output_unlock_and_rival_withdraw_tie():
    env = _blank_env(recipeExpiryTurns=2, outputClaimTurns=2)
    c0 = _add_central(env, "c0", (6, 6))
    c0["slots"] = [{"owner": 0, "calcium": 1, "algae": 0, "turns_left": -1, "expires_in": 2}]
    c0["outputs"] = [{"owner": 0, "unlocks_in": 2}]

    env.step([{}, {}])
    env.step([{}, {}])
    c0 = next(n for n in env.state[0].observation.nurseries if n["id"] == "c0")
    assert c0["slots"] == []
    assert c0["outputs"] == [{"owner": None, "unlocks_in": 0}]

    _add_unit(env, 0, "u0", "PARROTFISH", (5, 6))
    _add_unit(env, 1, "u0", "PARROTFISH", (7, 6))
    env.step([{"units": {"u0": ["WITHDRAW", "c0"]}}, {"units": {"u0": ["WITHDRAW", "c0"]}}])
    obs = env.state[0].observation
    c0 = next(n for n in obs.nurseries if n["id"] == "c0")
    assert len(c0["outputs"]) == 1
    assert obs.players[0]["units"]["u0"]["cargo"]["bio_cement"] == 0
    assert obs.players[1]["units"]["u0"]["cargo"]["bio_cement"] == 0


def test_idle_current_pulse_and_docked_exemption():
    env = _blank_env(nurseryIdleLimit=3)
    _add_unit(env, 0, "u0", "PARROTFISH", (3, 2))
    _add_unit(env, 0, "u1", "WRASSE", (2, 1), docked="h0")
    _add_unit(env, 0, "u2", "PARROTFISH", (1, 1))
    _add_unit(env, 0, "u3", "PARROTFISH", (2, 3), idle=2)

    # Shuffling along the same ring still ticks idle; stepping off the ring resets it.
    env.step([{"units": {"u2": ["SOUTH"], "u3": ["SOUTH"]}}, {}])
    p0 = env.state[0].observation.players[0]["units"]
    assert p0["u2"]["nursery_idle_turns"] == 1
    assert p0["u3"]["nursery_idle_turns"] == 0

    # Arriving onto a ring from open water starts at 0.
    env.step([{"units": {"u2": ["SOUTH"], "u3": ["NORTH"]}}, {}])
    p0 = env.state[0].observation.players[0]["units"]
    assert p0["u2"]["nursery_idle_turns"] == 2
    assert p0["u3"]["nursery_idle_turns"] == 0

    env.step([{"units": {"u2": ["NORTH"]}}, {}])
    p0 = env.state[0].observation.players[0]["units"]
    assert p0["u0"]["pos"] == [4, 2]
    assert p0["u0"]["nursery_idle_turns"] == 0
    assert p0["u1"]["pos"] == [2, 1]
    assert p0["u1"]["nursery_idle_turns"] == 0
    assert p0["u2"]["pos"] == [0, 2]
    assert p0["u2"]["nursery_idle_turns"] == 0
    assert p0["u3"]["pos"] == [2, 3]
    assert p0["u3"]["nursery_idle_turns"] == 1


# --- Build & scoring --------------------------------------------------------


def test_wrasse_dormancy_wakeup_and_output_lock_control():
    env = _blank_env()
    c0 = _add_central(env, "c0", (6, 6), batches_left=0, dormant_turns=5)
    c0["outputs"] = [{"owner": 0, "unlocks_in": 6}, {"owner": 1, "unlocks_in": 6}]
    _add_unit(env, 0, "u0", "WRASSE", (5, 6))
    _add_unit(env, 1, "u0", "WRASSE", (7, 6))

    # P0 docks on a dormant nursery: ticks dormancy by 2, freezes own lock, and drains rival lock by 2.
    env.step([{"units": {"u0": ["DOCK", "c0"]}}, {}])
    c0 = next(n for n in env.state[0].observation.nurseries if n["id"] == "c0")
    assert c0["docked_players"] == [0]
    assert c0["dormant_turns"] == 3
    assert c0["outputs"] == [{"owner": 0, "unlocks_in": 6}, {"owner": 1, "unlocks_in": 4}]

    # P1 also docks: dormancy still ticks by 2 (capped), and both lock effects cancel to normal -1/turn.
    env.step([{}, {"units": {"u0": ["DOCK", "c0"]}}])
    c0 = next(n for n in env.state[0].observation.nurseries if n["id"] == "c0")
    assert c0["docked_players"] == [0, 1]
    assert c0["dormant_turns"] == 1
    assert c0["outputs"] == [{"owner": 0, "unlocks_in": 5}, {"owner": 1, "unlocks_in": 3}]

    # Dormancy clamps cleanly at 0 and resets batches_left; P0 leaves so P1 drains P0's lock by 2.
    env.step([{"units": {"u0": ["WEST"]}}, {}])
    c0 = next(n for n in env.state[0].observation.nurseries if n["id"] == "c0")
    assert c0["dormant_turns"] == 0
    assert c0["batches_left"] == env.configuration.centralNurseryBatchLimit
    assert c0["outputs"] == [{"owner": 0, "unlocks_in": 3}, {"owner": 1, "unlocks_in": 3}]


def test_build_order_surcharge_and_skipping():
    env = _blank_env(maxUnitsPerPlayer=4)
    env.state[0].observation.players[0]["build_reserve"] = 9
    env.state[0].observation.players[1]["build_reserve"] = 9
    # Builds 1-3 pay base (2,2,2 -> reserve 3); build 4 adds +1 so CRAB (4) skips and PARROTFISH (3) fits.
    queue = {"build": ["PARROTFISH", "PARROTFISH", "PARROTFISH", "CRAB", "PARROTFISH", "PARROTFISH"]}
    env.step([queue, queue])
    p0 = env.state[0].observation.players[0]
    p1 = env.state[0].observation.players[1]
    assert p0["build_reserve"] == 0
    assert p0["units_built"] == 4
    assert p0["units"]["u0"]["pos"] == [2, 1]
    assert p0["units"]["u1"]["pos"] == [1, 2]
    assert p0["units"]["u2"]["pos"] == [2, 3]
    assert p0["units"]["u3"]["pos"] == [3, 2]
    assert p1["build_reserve"] == 0
    assert p1["units_built"] == 4
    assert p1["units"]["u0"]["pos"] == [9, 10]
    assert p1["units"]["u1"]["pos"] == [10, 9]
    assert p1["units"]["u2"]["pos"] == [9, 8]
    assert p1["units"]["u3"]["pos"] == [8, 9]


def test_restore_tie_patch_tie_and_bridge_bonus():
    env = _blank_env()
    obs = env.state[0].observation
    _add_central(env, "c0", (6, 2))
    _add_central(env, "c1", (10, 2))
    # Contested bleached tile -> rival tie bounces both.
    obs.board["tiles"][5][5] = ts.TILE_BLEACHED
    _add_unit(env, 0, "u0", "PARROTFISH", (4, 5), bio_cement=1)
    _add_unit(env, 1, "u0", "PARROTFISH", (6, 5), bio_cement=1)

    # 4-tile patch split 2-2 -> 0 patchBonus.
    for x in (4, 5, 6, 7):
        obs.board["tiles"][8][x] = ts.TILE_CORAL_0 if x < 6 else ts.TILE_CORAL_1
    obs.board["tiles"][8][7] = ts.TILE_BLEACHED
    obs._patches = [[[4, 8], [5, 8], [6, 8], [7, 8]]]
    _add_unit(env, 1, "u1", "PARROTFISH", (7, 7), bio_cement=1)

    # Single tile merges h0 (2,2), c0 (6,2), and c1 (10,2) via existing chains around (6,2).
    obs.board["tiles"][2][3] = ts.TILE_CORAL_0
    obs.board["tiles"][2][4] = ts.TILE_BLEACHED
    obs.board["tiles"][2][5] = ts.TILE_CORAL_0
    obs.board["tiles"][2][7] = ts.TILE_CORAL_0
    obs.board["tiles"][2][8] = ts.TILE_CORAL_0
    obs.board["tiles"][2][9] = ts.TILE_CORAL_0
    _add_unit(env, 0, "u1", "PARROTFISH", (4, 3), bio_cement=1)

    env.step(
        [
            {"units": {"u0": ["RESTORE", "EAST"], "u1": ["RESTORE", "NORTH"]}},
            {"units": {"u0": ["RESTORE", "WEST"], "u1": ["RESTORE", "SOUTH"]}},
        ]
    )
    obs = env.state[0].observation
    assert obs.board["tiles"][5][5] == ts.TILE_BLEACHED
    assert obs.players[0]["units"]["u0"]["cargo"]["bio_cement"] == 1
    assert obs.players[1]["units"]["u0"]["cargo"]["bio_cement"] == 1
    assert obs.players[1]["score"] == 1
    # P0 restored 1 tile (+1) and merged c0-h0 (+15) and c0-c1 (+15).
    assert obs.players[0]["score"] == 31
    assert len(obs.players[0]["claimed_bridges"]) == 2
