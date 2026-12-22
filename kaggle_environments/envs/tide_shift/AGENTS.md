# Tide Shift: Agent Guide

This guide covers the observation schema, action format, built-in agents, and local execution for `tide_shift`. For complete mechanics, collision tie-breaks, map-generation constants, and configuration defaults, see [README.md](README.md).

## Quick Start

```python
from kaggle_environments import make


def my_agent(obs):
    me = obs["players"][obs["player"]]
    return {"units": {uid: ["PASS"] for uid in me["units"]}, "build": []}


env = make("tide_shift", configuration={"seed": 42})
env.run([my_agent, "random"])
print(env.render(mode="ansi"))
```

Built-in agents registered under `tide_shift`:

- `"pass"` — submits `{"units": {}, "build": []}` every turn.
- `"random"` — samples uniformly among candidate unit actions (including `PASS`; `DEPOSIT` may still no-op if a nursery has no eligible slot) using a local `random.Random()` instance, and builds an affordable random unit with probability `0.25`.
- `"starter"` — harvests whichever raw ingredient (`CALCIUM` or `ALGAE`) is lower across pending home half-slots and carried cargo, deposits at home (skipping an ingredient that already occupies a pending half-slot), withdraws ready bio-cement, and moves greedily toward the nearest bleached coral while avoiding tiles claimed earlier that turn by teammates.

## Observation Format

Both players receive identical observations except `player` (`0` or `1`) and the framework-managed `remainingOverageTime` (default `12`). Shared fields (`tide`, `board`, `nurseries`, `players`, `step`) are stored on `state[0].observation` and injected into player 1's observation by the framework. Internal patch tracking (`_patches`) is marked `hidden` and stripped from agent observations.

```python
{
    "player": 0,                      # int: 0 or 1
    "step": 0,                        # int: 0-indexed turn (0..max(0, episodeSteps-2) for active turns)
    "remainingOverageTime": 12,       # int | float: banked overage seconds (framework-injected)
    "tide": {
        "phase": 0,                   # 0 or 1
        "turns_to_flip": 100,         # turns until next current reversal (1..tideCycleTurns)
    },
    "board": {
        "size": 32,                   # int: grid side length
        "tiles": [[0]],               # [y][x]: 0 water, 1 bleached, 2/3 team 0/1 coral, 4 nursery
        "currents": [[""]],           # [y][x]: "N", "S", "E", "W", or ""
        "fragments": [                # sorted by (y, x); count in 1..5
            {"pos": [x, y], "kind": "CALCIUM", "count": 1},
        ],
        "stashes": [                  # sorted by (y, x); non-empty entries only
            {"pos": [x, y], "calcium": 0, "algae": 0, "bio_cement": 0},
        ],
    },
    "nurseries": [
        {
            "id": "h0",               # "h0", "h1", "c0", "c1", ...
            "pos": [3, 3],            # [x, y]
            "kind": "HOME",           # "HOME" or "CENTRAL"
            "owner": 0,               # 0, 1, or None
            "slots": [                # turns_left == -1 while waiting; expires_in == -1 while active
                {"owner": 0, "calcium": 1, "algae": 0, "turns_left": -1, "expires_in": 7},
            ],
            "outputs": [              # owner is None and unlocks_in == 0 once unlocked
                {"owner": 0, "unlocks_in": 8},
            ],
            "batches_left": -1,       # -1 for HOME; remaining batches before dormancy for CENTRAL
            "dormant_turns": 0,       # 0 when active
            "docked_players": [],     # sorted player indices with a docked WRASSE
        },
    ],
    "players": [
        {
            "score": 0,
            "units_built": 0,
            "build_reserve": 0,
            "claimed_bridges": [],    # list of [nursery_id_a, nursery_id_b] pairs
            "units": {
                "u0": {
                    "type": "PARROTFISH",  # "PARROTFISH", "CRAB", or "WRASSE"
                    "pos": [3, 2],
                    "cargo": {"calcium": 0, "algae": 0, "bio_cement": 0},
                    "move_cooldown": 0,
                    "nursery_idle_turns": 0,
                    "docked_nursery": None,  # nursery id or None
                },
            },
        },
    ],
}
```

## Action Format

```python
{
    "units": {
        "u0": ["NORTH"],              # NORTH | SOUTH | EAST | WEST | PASS
        "u1": ["HARVEST"],            # current tile fragment (PARROTFISH: 1, CRAB: up to 2)
        "u2": ["DROP", "CALCIUM"],    # friendly blooming coral (CALCIUM | ALGAE | BIO_CEMENT)
        "u3": ["PICKUP", "ALGAE"],    # any blooming coral (CALCIUM | ALGAE | BIO_CEMENT)
        "u4": ["DEPOSIT", "CALCIUM", "h0"],  # adjacent (Chebyshev 1); BIO_CEMENT at home only
        "u5": ["WITHDRAW", "h0"],     # adjacent; own output -> unlocked -> home build_reserve
        "u6": ["DOCK", "h0"],         # adjacent nursery (WRASSE only; 1 per team; dormant central OK)
        "u7": ["RESTORE", "EAST"],    # orthogonally adjacent bleached tile (PARROTFISH only)
    },
    "build": ["PARROTFISH", "CRAB"],  # ordered queue of PARROTFISH | CRAB | WRASSE
}
```

Agent functions accept `(obs)` or `(obs, config)`. Invalid or omitted unit actions become `["PASS"]`. Unaffordable, invalid, over-cap, or blocked-spawn entries in `build` are skipped without spending `build_reserve`. `None` and non-dict return values are coerced to `{"units": {}, "build": []}` by the framework schema layer.

## Running Locally

```bash
uv sync && uv run pytest tests/envs/tide_shift/test_tide_shift.py -v
```

`seed` passed in `configuration` is cleared into `env.info["seed"]` on initialization so agents cannot inspect it via `config`.
