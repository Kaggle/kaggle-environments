import random

_DIRS = (
    ("NORTH", (0, -1)),
    ("SOUTH", (0, 1)),
    ("EAST", (1, 0)),
    ("WEST", (-1, 0)),
)
_CARGO_CAP = {"PARROTFISH": 2, "CRAB": 6, "WRASSE": 2}
_BASE_COST = {"PARROTFISH": 2, "CRAB": 3, "WRASSE": 3}
_BUILD_SURCHARGE_INTERVAL = 3
_BUILD_SURCHARGE_STEP = 1
_ITEMS = ("CALCIUM", "ALGAE", "BIO_CEMENT")
_ITEM_KEY = {"CALCIUM": "calcium", "ALGAE": "algae", "BIO_CEMENT": "bio_cement"}

_TILE_BLEACHED = 1
_TILE_NURSERY = 4


def _chebyshev(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def _manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _cargo_total(cargo):
    return cargo.get("calcium", 0) + cargo.get("algae", 0) + cargo.get("bio_cement", 0)


def _step_toward(src, dst, tiles, size, blocked=()):
    sx, sy = src
    dx = dst[0] - sx
    dy = dst[1] - sy
    preferred = []
    if abs(dx) >= abs(dy):
        if dx != 0:
            preferred.append("EAST" if dx > 0 else "WEST")
        if dy != 0:
            preferred.append("SOUTH" if dy > 0 else "NORTH")
    else:
        if dy != 0:
            preferred.append("SOUTH" if dy > 0 else "NORTH")
        if dx != 0:
            preferred.append("EAST" if dx > 0 else "WEST")
    for name, _ in _DIRS:
        if name not in preferred:
            preferred.append(name)
    deltas = dict(_DIRS)
    for name in preferred:
        ox, oy = deltas[name]
        nx, ny = sx + ox, sy + oy
        if (
            0 <= nx < size
            and 0 <= ny < size
            and (nx, ny) not in blocked
            and tiles[ny][nx] not in (_TILE_BLEACHED, _TILE_NURSERY)
        ):
            return [name]
    return ["PASS"]


def pass_agent(obs, config=None):
    return {"units": {}, "build": []}


def random_agent(obs, config=None):
    rng = random.Random()
    player = obs.get("player", 0)
    board = obs.get("board") or {}
    players = obs.get("players") or []
    nurseries = obs.get("nurseries") or []
    if not board or player >= len(players):
        return {"units": {}, "build": []}

    size = board["size"]
    tiles = board["tiles"]
    frags = {tuple(f["pos"]): f["kind"] for f in board.get("fragments", [])}
    stashes = {tuple(s["pos"]): s for s in board.get("stashes", [])}
    me = players[player]
    own_coral = 2 + player
    unit_actions = {}

    for uid, unit in me.get("units", {}).items():
        ux, uy = unit["pos"]
        pos = (ux, uy)
        utype = unit["type"]
        cargo = unit["cargo"]
        used = _cargo_total(cargo)
        cap = _CARGO_CAP.get(utype, 2)
        tile = tiles[uy][ux]

        choices = [["PASS"]]
        if unit.get("move_cooldown", 0) == 0:
            for name, (dx, dy) in _DIRS:
                nx, ny = ux + dx, uy + dy
                if 0 <= nx < size and 0 <= ny < size and tiles[ny][nx] not in (_TILE_BLEACHED, _TILE_NURSERY):
                    choices.append([name])

        if utype in ("PARROTFISH", "CRAB") and used < cap and pos in frags:
            choices.append(["HARVEST"])

        if tile == own_coral:
            for item in _ITEMS:
                if cargo.get(_ITEM_KEY[item], 0) > 0:
                    choices.append(["DROP", item])

        if tile in (2, 3) and used < cap and pos in stashes:
            stash = stashes[pos]
            for item in _ITEMS:
                if stash.get(_ITEM_KEY[item], 0) > 0:
                    choices.append(["PICKUP", item])

        if utype == "PARROTFISH" and cargo.get("bio_cement", 0) > 0:
            for name, (dx, dy) in _DIRS:
                nx, ny = ux + dx, uy + dy
                if 0 <= nx < size and 0 <= ny < size and tiles[ny][nx] == _TILE_BLEACHED:
                    choices.append(["RESTORE", name])

        for nursery in nurseries:
            if _chebyshev(pos, nursery["pos"]) != 1:
                continue
            is_home = nursery["kind"] == "HOME"
            if is_home and nursery["owner"] != player:
                continue
            if used < cap:
                has_out = any(o["owner"] in (player, None) or o["unlocks_in"] == 0 for o in nursery["outputs"])
                if has_out or (is_home and me.get("build_reserve", 0) > 0):
                    choices.append(["WITHDRAW", nursery["id"]])
            if utype == "WRASSE" and player not in nursery.get("docked_players", []):
                choices.append(["DOCK", nursery["id"]])
            if nursery.get("dormant_turns", 0) == 0:
                if cargo.get("calcium", 0) > 0:
                    choices.append(["DEPOSIT", "CALCIUM", nursery["id"]])
                if cargo.get("algae", 0) > 0:
                    choices.append(["DEPOSIT", "ALGAE", nursery["id"]])
                if is_home and cargo.get("bio_cement", 0) > 0:
                    choices.append(["DEPOSIT", "BIO_CEMENT", nursery["id"]])

        unit_actions[uid] = rng.choice(choices)

    build = []
    reserve = me.get("build_reserve", 0)
    built = me.get("units_built", 0)
    max_units = config.get("maxUnitsPerPlayer", 12) if isinstance(config, dict) else 12
    if len(me.get("units", {})) < max_units and rng.random() < 0.25:
        surcharge = _BUILD_SURCHARGE_STEP * (built // _BUILD_SURCHARGE_INTERVAL)
        affordable = [t for t, base in _BASE_COST.items() if base + surcharge <= reserve]
        if affordable:
            build.append(rng.choice(affordable))

    return {"units": unit_actions, "build": build}


def starter_agent(obs, config=None):
    """Gather balanced ingredients, refine at home, withdraw bio-cement, and restore nearest bleached coral."""
    player = obs.get("player", 0)
    board = obs.get("board") or {}
    players = obs.get("players") or []
    nurseries = obs.get("nurseries") or []
    if not board or player >= len(players):
        return {"units": {}, "build": []}

    size = board["size"]
    tiles = board["tiles"]
    me = players[player]
    home = next((n for n in nurseries if n["kind"] == "HOME" and n["owner"] == player), None)
    if home is None:
        return {"units": {}, "build": []}

    home_pos = tuple(home["pos"])
    fragments = board.get("fragments", [])
    frag_map = {tuple(f["pos"]): f["kind"] for f in fragments}
    bleached = [(x, y) for y in range(size) for x in range(size) if tiles[y][x] == _TILE_BLEACHED]

    pending_cal = sum(s["calcium"] for s in home["slots"] if s["turns_left"] == -1)
    pending_alg = sum(s["algae"] for s in home["slots"] if s["turns_left"] == -1)
    carried_cal = sum(u["cargo"]["calcium"] for u in me["units"].values())
    carried_alg = sum(u["cargo"]["algae"] for u in me["units"].values())
    home_ready = sum(1 for o in home["outputs"] if o["owner"] in (player, None) or o["unlocks_in"] == 0)

    deltas = dict(_DIRS)
    claimed = set()

    def _move(pos, dst, cooldown):
        if cooldown != 0:
            return ["PASS"]
        return _step_toward(pos, dst, tiles, size, claimed)

    unit_actions = {}
    for uid, unit in sorted(me.get("units", {}).items()):
        ux, uy = unit["pos"]
        pos = (ux, uy)
        utype = unit["type"]
        cargo = unit["cargo"]
        used = _cargo_total(cargo)
        cap = _CARGO_CAP.get(utype, 2)
        cooldown = unit["move_cooldown"]
        adj_home = _chebyshev(pos, home_pos) == 1
        action = None

        if utype == "PARROTFISH" and cargo["bio_cement"] > 0:
            for name, (dx, dy) in _DIRS:
                nx, ny = ux + dx, uy + dy
                if 0 <= nx < size and 0 <= ny < size and tiles[ny][nx] == _TILE_BLEACHED:
                    action = ["RESTORE", name]
                    break
            if action is None and bleached:
                target = min(bleached, key=lambda t: _manhattan(pos, t))
                action = _move(pos, target, cooldown)

        if action is None and adj_home and used < cap and home_ready > 0 and utype == "PARROTFISH":
            action = ["WITHDRAW", home["id"]]
            home_ready -= 1

        if action is None and adj_home and (cargo["calcium"] > 0 or cargo["algae"] > 0):
            if cargo["calcium"] > 0 and pending_cal == 0:
                action = ["DEPOSIT", "CALCIUM", home["id"]]
            elif cargo["algae"] > 0 and pending_alg == 0:
                action = ["DEPOSIT", "ALGAE", home["id"]]

        if action is None and (used >= cap or (cargo["calcium"] > 0 and cargo["algae"] > 0)):
            action = _move(pos, home_pos, cooldown)

        if action is None:
            want = "CALCIUM" if (pending_cal + carried_cal) <= (pending_alg + carried_alg) else "ALGAE"
            if frag_map.get(pos) == want and utype in ("PARROTFISH", "CRAB"):
                action = ["HARVEST"]
            elif home_ready > 0 and utype == "PARROTFISH" and used < cap:
                action = _move(pos, home_pos, cooldown)
            else:
                candidates = [tuple(f["pos"]) for f in fragments if f["kind"] == want]
                if not candidates:
                    candidates = [tuple(f["pos"]) for f in fragments]
                action = (
                    _move(pos, min(candidates, key=lambda t: _manhattan(pos, t)), cooldown) if candidates else ["PASS"]
                )

        unit_actions[uid] = action
        if action[0] in deltas:
            dx, dy = deltas[action[0]]
            claimed.add((ux + dx, uy + dy))
        else:
            claimed.add(pos)

    return {"units": unit_actions, "build": []}


agents = {
    "pass": pass_agent,
    "random": random_agent,
    "starter": starter_agent,
}
