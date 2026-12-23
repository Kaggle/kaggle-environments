import heapq
import json
import math
import random
from collections import deque
from os import path

from kaggle_environments.utils import resolve_episode_seed

from .agents import agents

__all__ = ["agents", "html_renderer", "interpreter", "renderer", "specification"]

dirpath = path.dirname(__file__)
with open(path.join(dirpath, "tide_shift.json"), encoding="utf-8") as _spec_file:
    specification = json.load(_spec_file)

TILE_WATER = 0
TILE_BLEACHED = 1
TILE_CORAL_0 = 2
TILE_CORAL_1 = 3
TILE_NURSERY = 4

DIRS = {
    "NORTH": (0, -1),
    "SOUTH": (0, 1),
    "EAST": (1, 0),
    "WEST": (-1, 0),
}
DIR_TO_CURRENT = {"NORTH": "N", "SOUTH": "S", "EAST": "E", "WEST": "W"}
OPPOSITE_CURRENT = {"N": "S", "S": "N", "E": "W", "W": "E", "": ""}

# Order matches the specification: N, W, S, E, then NE, NW, SE, SW.
SPAWN_OFFSETS = (
    (0, -1),
    (-1, 0),
    (0, 1),
    (1, 0),
    (1, -1),
    (-1, -1),
    (1, 1),
    (-1, 1),
)

ITEM_TO_KEY = {
    "CALCIUM": "calcium",
    "ALGAE": "algae",
    "BIO_CEMENT": "bio_cement",
}
RAW_ITEMS = ("CALCIUM", "ALGAE")

BUILD_SURCHARGE_INTERVAL = 3
BUILD_SURCHARGE_STEP = 1

UNIT_SPECS = {
    "PARROTFISH": {
        "base_cost": 2,
        "cargo": 2,
        "weight": 1,
        "harvest_amount": 1,
        "current_dash": True,
        "can_harvest": True,
        "can_dock": False,
        "can_restore": True,
    },
    "CRAB": {
        "base_cost": 3,
        "cargo": 6,
        "weight": 2,
        "harvest_amount": 2,
        "current_dash": False,
        "can_harvest": True,
        "can_dock": False,
        "can_restore": False,
    },
    "WRASSE": {
        "base_cost": 3,
        "cargo": 2,
        "weight": 1,
        "harvest_amount": 0,
        "current_dash": True,
        "can_harvest": False,
        "can_dock": True,
        "can_restore": False,
    },
}

# Initial map-generation and replenishment tuning constants (not in JSON config yet).
BLEACHED_CORAL_RATIO = 0.16
PATCH_MIN_SIZE = 3
PATCH_MAX_SIZE = 7
PATCH_BONUS_MIN_TILES = 3
PATCH_GEN_MAX_ATTEMPTS = 400
INITIAL_FRAGMENT_PAIRS_PER_KIND = 16
SPAWN_PAIRS_PER_KIND = 6
MAX_FRAGMENTS_PER_TILE = 5
CENTER_RICH_RADIUS_FRACTION = 0.45
CENTER_WEIGHT_BOOST = 3.0

# Normalized (x, y) anchor pairs for central nurseries (mirrored via 180-degree rotation).
CENTRAL_ANCHORS = (
    (0.66, 0.34),
    (0.38, 0.44),
    (0.50, 0.22),
    (0.22, 0.50),
)

_FRAMEWORK_FAILURE_STATUSES = ("ERROR", "INVALID", "TIMEOUT")
_CURRENT_GLYPHS = {"N": "^", "S": "v", "E": ">", "W": "<"}
_UNIT_GLYPHS = {"PARROTFISH": "P", "CRAB": "C", "WRASSE": "W"}


def _get(obj, key, default):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _set_field(obj, key, value):
    if type(obj) is dict:
        obj[key] = value
    else:
        setattr(obj, key, value)


def _read_cfg(cfg):
    return {
        "episodeSteps": int(_get(cfg, "episodeSteps", 500)),
        "boardSize": int(_get(cfg, "boardSize", 32)),
        "startingParrotfish": int(_get(cfg, "startingParrotfish", 2)),
        "maxUnitsPerPlayer": int(_get(cfg, "maxUnitsPerPlayer", 12)),
        "centralNurseryCount": int(_get(cfg, "centralNurseryCount", 4)),
        "homeNurserySlots": int(_get(cfg, "homeNurserySlots", 2)),
        "homeNurseryProcessTurns": int(_get(cfg, "homeNurseryProcessTurns", 6)),
        "centralNurserySlots": int(_get(cfg, "centralNurserySlots", 3)),
        "centralNurseryProcessTurns": int(_get(cfg, "centralNurseryProcessTurns", 3)),
        "centralNurseryBatchLimit": int(_get(cfg, "centralNurseryBatchLimit", 10)),
        "centralNurseryDormantTurns": int(_get(cfg, "centralNurseryDormantTurns", 25)),
        "recipeExpiryTurns": int(_get(cfg, "recipeExpiryTurns", 8)),
        "outputClaimTurns": int(_get(cfg, "outputClaimTurns", 8)),
        "nurseryIdleLimit": int(_get(cfg, "nurseryIdleLimit", 5)),
        "tideCycleTurns": int(_get(cfg, "tideCycleTurns", 100)),
        "fragmentSpawnInterval": int(_get(cfg, "fragmentSpawnInterval", 15)),
        "patchBonus": int(_get(cfg, "patchBonus", 5)),
        "bridgeBonus": int(_get(cfg, "bridgeBonus", 15)),
    }


def _in_bounds(x, y, size):
    return 0 <= x < size and 0 <= y < size


def _walkable(tile):
    return tile in (TILE_WATER, TILE_CORAL_0, TILE_CORAL_1)


def _coral_tile(player):
    return TILE_CORAL_0 + player


def _rival_coral_tile(player):
    return TILE_CORAL_1 - player


def _chebyshev(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def _manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _mirror(x, y, size):
    return (size - 1 - x, size - 1 - y)


def _unit_sort_key(uid):
    if uid.startswith("u") and uid[1:].isdigit():
        return (0, int(uid[1:]), uid)
    return (1, 0, uid)


def _cargo_total(cargo):
    return cargo["calcium"] + cargo["algae"] + cargo["bio_cement"]


def _new_unit(unit_type, pos):
    return {
        "type": unit_type,
        "pos": [pos[0], pos[1]],
        "cargo": {"calcium": 0, "algae": 0, "bio_cement": 0},
        "move_cooldown": 0,
        "nursery_idle_turns": 0,
        "docked_nursery": None,
    }


def _new_nursery(nid, pos, kind, owner, batch_limit):
    return {
        "id": nid,
        "pos": [pos[0], pos[1]],
        "kind": kind,
        "owner": owner,
        "slots": [],
        "outputs": [],
        "batches_left": -1 if kind == "HOME" else batch_limit,
        "dormant_turns": 0,
        "docked_players": [],
    }


def _batch_duration(nursery, player, cfg):
    docked = player in nursery["docked_players"]
    if nursery["kind"] == "HOME":
        base = cfg["homeNurseryProcessTurns"]
        return max(1, base // 2) if docked else base
    base = cfg["centralNurseryProcessTurns"]
    return max(1, base - 1) if docked else base


def _nursery_ring_tiles(nurseries, size):
    ring = set()
    for nursery in nurseries:
        nx, ny = nursery["pos"]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                tx, ty = nx + dx, ny + dy
                if _in_bounds(tx, ty, size):
                    ring.add((tx, ty))
    return ring


def _fragment_band(x, y, size):
    """Partition the board into 180-degree-invariant mirrored bands: top/bottom calcium, left/right algae."""
    dx = abs(2 * x - (size - 1))
    dy = abs(2 * y - (size - 1))
    if dx < dy:
        return "CALCIUM"
    if dx > dy:
        return "ALGAE"
    return None


def _place_central_nurseries(size, pair_count, existing_positions, rng):
    placed = []
    occupied = list(existing_positions)
    offsets = [(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]

    def _valid(x, y, min_dist, margin):
        if not (margin <= x <= size - 1 - margin and margin <= y <= size - 1 - margin):
            return False
        mx, my = _mirror(x, y, size)
        if _chebyshev((x, y), (mx, my)) < min_dist:
            return False
        return all(_chebyshev((x, y), pos) >= min_dist and _chebyshev((mx, my), pos) >= min_dist for pos in occupied)

    for idx in range(pair_count):
        ax_f, ay_f = CENTRAL_ANCHORS[idx % len(CENTRAL_ANCHORS)]
        ax = round(ax_f * (size - 1))
        ay = round(ay_f * (size - 1))
        chosen = None

        for min_dist, margin in ((5, 3), (4, 2), (3, 2), (3, 1)):
            jitter = list(offsets)
            rng.shuffle(jitter)
            for dx, dy in jitter:
                if _valid(ax + dx, ay + dy, min_dist, margin):
                    chosen = (ax + dx, ay + dy)
                    break
            if chosen is not None:
                break

        if chosen is None:
            candidates = [
                (x, y)
                for y in range(1, size - 1)
                for x in range(1, size - 1)
                if (x, y) < _mirror(x, y, size) and _valid(x, y, 3, 1)
            ]
            if candidates:
                chosen = min(candidates, key=lambda p: (_manhattan(p, (ax, ay)), p[1], p[0]))

        if chosen is None:
            break
        mirror_pos = _mirror(chosen[0], chosen[1], size)
        placed.append(chosen)
        placed.append(mirror_pos)
        occupied.extend((chosen, mirror_pos))

    return placed


def _find_bleached_patches(tiles, size):
    visited = set()
    patches = []
    for y in range(size):
        for x in range(size):
            if tiles[y][x] != TILE_BLEACHED or (x, y) in visited:
                continue
            comp = []
            queue = deque([(x, y)])
            visited.add((x, y))
            while queue:
                cx, cy = queue.popleft()
                comp.append((cx, cy))
                for dx, dy in DIRS.values():
                    nx, ny = cx + dx, cy + dy
                    if _in_bounds(nx, ny, size) and (nx, ny) not in visited and tiles[ny][nx] == TILE_BLEACHED:
                        visited.add((nx, ny))
                        queue.append((nx, ny))
            if len(comp) >= PATCH_BONUS_MIN_TILES:
                comp.sort(key=lambda p: (p[1], p[0]))
                patches.append([[px, py] for px, py in comp])
    patches.sort(key=lambda patch: (patch[0][1], patch[0][0]))
    return patches


def _spawn_fragments(tiles, frag_map, ring_tiles, size, pairs_per_kind, rng):
    center = (size - 1) / 2.0
    max_dist = math.hypot(center, center) or 1.0

    for kind in RAW_ITEMS:
        candidates = []
        weights = []
        for y in range(size):
            for x in range(size):
                mx, my = _mirror(x, y, size)
                if (x, y) >= (mx, my):
                    continue
                if _fragment_band(x, y, size) != kind:
                    continue
                if (x, y) in ring_tiles or (mx, my) in ring_tiles:
                    continue
                if tiles[y][x] != TILE_WATER or tiles[my][mx] != TILE_WATER:
                    continue
                entry_a = frag_map.get((x, y))
                entry_b = frag_map.get((mx, my))
                if entry_a is not None and (entry_a["kind"] != kind or entry_a["count"] >= MAX_FRAGMENTS_PER_TILE):
                    continue
                if entry_b is not None and (entry_b["kind"] != kind or entry_b["count"] >= MAX_FRAGMENTS_PER_TILE):
                    continue
                dist = math.hypot(x - center, y - center)
                weight = 1.0 + CENTER_WEIGHT_BOOST * max(0.0, 1.0 - dist / max_dist)
                candidates.append((x, y, dist))
                weights.append(weight)

        total_weight = sum(weights)
        picks = min(pairs_per_kind, len(candidates))
        for _ in range(picks):
            if total_weight <= 0:
                break
            roll = rng.random() * total_weight
            acc = 0.0
            chosen_idx = len(candidates) - 1
            for idx, w in enumerate(weights):
                acc += w
                if roll <= acc:
                    chosen_idx = idx
                    break
            total_weight -= weights.pop(chosen_idx)
            x, y, dist = candidates.pop(chosen_idx)
            amount = 2 if dist < max_dist * CENTER_RICH_RADIUS_FRACTION else 1
            for px, py in ((x, y), _mirror(x, y, size)):
                entry = frag_map.get((px, py))
                if entry is None:
                    frag_map[(px, py)] = {"kind": kind, "count": min(MAX_FRAGMENTS_PER_TILE, amount)}
                else:
                    entry["count"] = min(MAX_FRAGMENTS_PER_TILE, entry["count"] + amount)


def _serialize_fragments(frag_map):
    out = [
        {"pos": [x, y], "kind": data["kind"], "count": data["count"]}
        for (x, y), data in frag_map.items()
        if data["count"] > 0
    ]
    out.sort(key=lambda item: (item["pos"][1], item["pos"][0]))
    return out


def _serialize_stashes(stash_map):
    out = [
        {
            "pos": [x, y],
            "calcium": data["calcium"],
            "algae": data["algae"],
            "bio_cement": data["bio_cement"],
        }
        for (x, y), data in stash_map.items()
        if data["calcium"] > 0 or data["algae"] > 0 or data["bio_cement"] > 0
    ]
    out.sort(key=lambda item: (item["pos"][1], item["pos"][0]))
    return out


def _rings_connected(tiles, nurseries, size):
    anchors = []
    for n in nurseries:
        nx, ny = n["pos"]
        anchor = next(
            (
                (nx + dx, ny + dy)
                for dx, dy in SPAWN_OFFSETS
                if _in_bounds(nx + dx, ny + dy, size) and _walkable(tiles[ny + dy][nx + dx])
            ),
            None,
        )
        if anchor is None:
            return False
        anchors.append(anchor)

    visited = {anchors[0]}
    queue = deque([anchors[0]])
    while queue:
        cx, cy = queue.popleft()
        for dx, dy in DIRS.values():
            nx, ny = cx + dx, cy + dy
            if _in_bounds(nx, ny, size) and (nx, ny) not in visited and _walkable(tiles[ny][nx]):
                visited.add((nx, ny))
                queue.append((nx, ny))
    return all(a in visited for a in anchors)


def _spawn_offsets(player):
    # Mirror player 1's spawn order so starting and built units preserve 180-degree symmetry.
    return SPAWN_OFFSETS if player == 0 else tuple((-dx, -dy) for dx, dy in SPAWN_OFFSETS)


def _thicken_reef_spine(
    tiles,
    currents,
    nurseries,
    ring_tiles,
    corridor_tiles,
    size,
    path_cells,
    starts,
    goals,
    excluded,
):
    """Widen a 1-tile spine to eliminate single-tile cut vertices while keeping symmetry and water connectivity."""

    def _valid_thick(tx, ty):
        mx, my = _mirror(tx, ty, size)
        return (
            _in_bounds(tx, ty, size)
            and (tx, ty) not in ring_tiles
            and (tx, ty) not in excluded
            and (tx, ty) != (mx, my)
        )

    def _spine_cuts():
        def _conn(skip=None):
            q = deque(p for p in sorted(starts) if p != skip and tiles[p[1]][p[0]] == TILE_BLEACHED)
            vis = set(q)
            while q:
                cx, cy = q.popleft()
                if (cx, cy) in goals:
                    return True
                for dx, dy in DIRS.values():
                    nx, ny = cx + dx, cy + dy
                    nxt = (nx, ny)
                    if (
                        _in_bounds(nx, ny, size)
                        and nxt != skip
                        and nxt not in vis
                        and tiles[ny][nx] == TILE_BLEACHED
                    ):
                        vis.add(nxt)
                        q.append(nxt)
            return False

        if not _conn():
            return []
        q = deque(p for p in sorted(starts) if tiles[p[1]][p[0]] == TILE_BLEACHED)
        prev_c = {p: None for p in q}
        end_c = None
        while q:
            cur_c = q.popleft()
            if cur_c in goals:
                end_c = cur_c
                break
            cx, cy = cur_c
            for dx, dy in DIRS.values():
                nx, ny = cx + dx, cy + dy
                nxt = (nx, ny)
                if _in_bounds(nx, ny, size) and nxt not in prev_c and tiles[ny][nx] == TILE_BLEACHED:
                    prev_c[nxt] = cur_c
                    q.append(nxt)
        cuts = []
        cur_c = end_c
        while cur_c is not None:
            if not _conn(skip=cur_c):
                cuts.append(cur_c)
            cur_c = prev_c[cur_c]
        return cuts

    if not _spine_cuts():
        return 0

    cand_sets = []
    if len(path_cells) == 1:
        px, py = path_cells[0]
        for dx, dy in DIRS.values():
            cand_sets.append([(px + dx, py + dy)])
    else:
        for sx in (1, -1):
            for sy in (1, -1):
                extra = set()
                for i in range(len(path_cells) - 1):
                    x0, y0 = path_cells[i]
                    x1, y1 = path_cells[i + 1]
                    if y0 == y1:
                        extra.add((x0, y0 + sy))
                        extra.add((x1, y1 + sy))
                    else:
                        extra.add((x0 + sx, y0))
                        extra.add((x1 + sx, y1))
                # Fill outer corners of L-bends so the parallel lane stays orthogonally connected.
                for i in range(1, len(path_cells) - 1):
                    x0, y0 = path_cells[i - 1]
                    x1, y1 = path_cells[i]
                    x2, y2 = path_cells[i + 1]
                    if (x1 - x0) != (x2 - x1):
                        if (x1 + sx, y1) not in ((x0, y0), (x2, y2)) and (x1, y1 + sy) not in ((x0, y0), (x2, y2)):
                            extra.add((x1 + sx, y1 + sy))
                # Ensure the parallel lane also touches both nursery perimeters so endpoints are not cut vertices.
                for ep, perim in ((path_cells[0], goals), (path_cells[-1], starts)):
                    ex, ey = ep
                    touches_perim = any(
                        (ex + dx, ey + dy) in extra and (ex + dx, ey + dy) in perim for dx, dy in DIRS.values()
                    )
                    if not touches_perim:
                        for dx, dy in DIRS.values():
                            c = (ex + dx, ey + dy)
                            if (
                                c in perim
                                and _valid_thick(*c)
                                and any((c[0] + adx, c[1] + ady) in extra for adx, ady in DIRS.values())
                            ):
                                extra.add(c)
                                break
                cand_sets.append(sorted(extra))

    best_choice = None
    best_rank = None
    for extra_cells in cand_sets:
        thick_added = []
        for px, py in extra_cells:
            if not _valid_thick(px, py):
                continue
            for tx, ty in ((px, py), _mirror(px, py, size)):
                if tiles[ty][tx] == TILE_WATER:
                    tiles[ty][tx] = TILE_BLEACHED
                    thick_added.append((tx, ty))
        ok = _rings_connected(tiles, nurseries, size)
        cuts = len(_spine_cuts()) if ok else 999
        cur_pen = sum(1 for tx, ty in thick_added if currents[ty][tx])
        cor_pen = sum(1 for tx, ty in thick_added if (tx, ty) in corridor_tiles)
        for tx, ty in thick_added:
            tiles[ty][tx] = TILE_WATER
        if ok:
            rank = (cuts, cur_pen, cor_pen, len(thick_added))
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_choice = extra_cells

    added_count = 0
    if best_choice is not None:
        for px, py in best_choice:
            if not _valid_thick(px, py):
                continue
            for tx, ty in ((px, py), _mirror(px, py, size)):
                if tiles[ty][tx] == TILE_WATER:
                    tiles[ty][tx] = TILE_BLEACHED
                    added_count += 1

    # Patch any remaining cut vertices where nursery rings or corridors pinched the parallel lane.
    for _ in range(8):
        rem_cuts = _spine_cuts()
        if not rem_cuts:
            break
        improved = False
        for cx, cy in rem_cuts:
            cands = [
                (cx + dx, cy + dy)
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
                if (dx, dy) != (0, 0) and _valid_thick(cx + dx, cy + dy) and tiles[cy + dy][cx + dx] == TILE_WATER
            ]
            for px, py in cands:
                pair = []
                for tx, ty in ((px, py), _mirror(px, py, size)):
                    if tiles[ty][tx] == TILE_WATER:
                        tiles[ty][tx] = TILE_BLEACHED
                        pair.append((tx, ty))
                if _rings_connected(tiles, nurseries, size) and len(_spine_cuts()) < len(rem_cuts):
                    added_count += len(pair)
                    improved = True
                    break
                for tx, ty in pair:
                    tiles[ty][tx] = TILE_WATER
            if improved:
                break
            for side_cells in (
                [(cx + 1, cy), (cx + 1, cy - 1), (cx + 1, cy + 1)],
                [(cx - 1, cy), (cx - 1, cy - 1), (cx - 1, cy + 1)],
                [(cx, cy + 1), (cx - 1, cy + 1), (cx + 1, cy + 1)],
                [(cx, cy - 1), (cx - 1, cy - 1), (cx + 1, cy - 1)],
            ):
                pair = []
                for px, py in side_cells:
                    if not _valid_thick(px, py):
                        continue
                    for tx, ty in ((px, py), _mirror(px, py, size)):
                        if tiles[ty][tx] == TILE_WATER:
                            tiles[ty][tx] = TILE_BLEACHED
                            pair.append((tx, ty))
                if pair and _rings_connected(tiles, nurseries, size) and len(_spine_cuts()) < len(rem_cuts):
                    added_count += len(pair)
                    improved = True
                    break
                for tx, ty in pair:
                    tiles[ty][tx] = TILE_WATER
            if improved:
                break
        if not improved:
            break

    return added_count


def _carve_reef_spines(tiles, currents, nurseries, ring_tiles, corridor_tiles, size):
    """Place symmetric 2-wide bleached-coral spines between nursery perimeters while keeping water connected."""
    if len(nurseries) <= 2:
        return 0

    # Nurseries are ordered [h0, h1, c0, c1, c2, c3, ...] where each even/odd pair are 180-degree mirrors.
    def _mirror_idx(idx):
        return idx ^ 1

    def _perimeter(pos, excluded):
        px, py = pos
        out = set()
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                if max(abs(dx), abs(dy)) != 2:
                    continue
                tx, ty = px + dx, py + dy
                if (
                    _in_bounds(tx, ty, size)
                    and (tx, ty) not in ring_tiles
                    and (tx, ty) not in excluded
                    and (tx, ty) != _mirror(tx, ty, size)
                ):
                    out.add((tx, ty))
        return out

    home_perims = {
        0: {(nurseries[0]["pos"][0] + dx, nurseries[0]["pos"][1] + dy) for dy in range(-2, 3) for dx in range(-2, 3)},
        1: {(nurseries[1]["pos"][0] + dx, nurseries[1]["pos"][1] + dy) for dy in range(-2, 3) for dx in range(-2, 3)},
    }

    edges = []
    central_indices = list(range(2, len(nurseries)))
    nearest_central = min(
        central_indices,
        key=lambda i: (_manhattan(nurseries[0]["pos"], nurseries[i]["pos"]), i),
    )
    edges.append((0, nearest_central))

    parent = {i: i for i in central_indices}

    def _find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def _union(a, b):
        ra, rb = _find(a), _find(b)
        if ra == rb:
            return False
        parent[rb] = ra
        return True

    central_pairs = [
        (_manhattan(nurseries[a]["pos"], nurseries[b]["pos"]), a, b)
        for idx, a in enumerate(central_indices)
        for b in central_indices[idx + 1 :]
    ]
    central_pairs.sort()
    for _, a, b in central_pairs:
        if _find(a) != _find(b):
            edges.append((a, b))
            _union(a, b)
            _union(_mirror_idx(a), _mirror_idx(b))

    placed = 0
    for a, b in edges:
        excluded = set()
        if a == 0 or b == 0:
            excluded |= home_perims[1]
        if a == 1 or b == 1:
            excluded |= home_perims[0]
        starts = _perimeter(nurseries[a]["pos"], excluded)
        goals = _perimeter(nurseries[b]["pos"], excluded)
        if not starts or not goals:
            continue

        dist = {}
        prev = {}
        heap = []
        for s in sorted(starts):
            cost = 1 if tiles[s[1]][s[0]] == TILE_WATER else 0
            dist[s] = cost
            heapq.heappush(heap, (cost, s[1], s[0]))

        end = None
        while heap:
            d, cy, cx = heapq.heappop(heap)
            cur = (cx, cy)
            if d > dist.get(cur, 10**9):
                continue
            if cur in goals:
                end = cur
                break
            for dx, dy in DIRS.values():
                nx, ny = cx + dx, cy + dy
                nxt = (nx, ny)
                if not _in_bounds(nx, ny, size) or nxt in ring_tiles or nxt in excluded or nxt == _mirror(nx, ny, size):
                    continue
                if tiles[ny][nx] == TILE_BLEACHED:
                    step_cost = 1
                elif nxt in corridor_tiles:
                    step_cost = 7
                elif currents[ny][nx]:
                    step_cost = 5
                else:
                    step_cost = 2
                nd = d + step_cost
                if nd < dist.get(nxt, 10**9):
                    dist[nxt] = nd
                    prev[nxt] = cur
                    heapq.heappush(heap, (nd, ny, nx))

        if end is None:
            continue

        path_cells = []
        cur = end
        while cur is not None:
            path_cells.append(cur)
            cur = prev.get(cur)

        added = []
        for px, py in path_cells:
            for tx, ty in ((px, py), _mirror(px, py, size)):
                if tiles[ty][tx] == TILE_WATER:
                    tiles[ty][tx] = TILE_BLEACHED
                    added.append((tx, ty))

        if _rings_connected(tiles, nurseries, size):
            placed += len(added)
            placed += _thicken_reef_spine(
                tiles,
                currents,
                nurseries,
                ring_tiles,
                corridor_tiles,
                size,
                path_cells,
                starts,
                goals,
                excluded,
            )
        else:
            for tx, ty in added:
                tiles[ty][tx] = TILE_WATER

    return placed


def _generate_map(cfg, seed):
    rng = random.Random(seed)
    size = cfg["boardSize"]
    tiles = [[TILE_WATER for _ in range(size)] for _ in range(size)]
    currents = [["" for _ in range(size)] for _ in range(size)]

    h_off = max(2, size // 10)
    h0 = (h_off, h_off)
    h1 = _mirror(h_off, h_off, size)
    central_positions = _place_central_nurseries(size, max(0, cfg["centralNurseryCount"] // 2), (h0, h1), rng)

    nurseries = [
        _new_nursery("h0", h0, "HOME", 0, cfg["centralNurseryBatchLimit"]),
        _new_nursery("h1", h1, "HOME", 1, cfg["centralNurseryBatchLimit"]),
    ]
    for idx, pos in enumerate(central_positions):
        nurseries.append(_new_nursery(f"c{idx}", pos, "CENTRAL", None, cfg["centralNurseryBatchLimit"]))

    nursery_positions = set()
    for nursery in nurseries:
        nx, ny = nursery["pos"]
        tiles[ny][nx] = TILE_NURSERY
        nursery_positions.add((nx, ny))

    # Reserved cells never receive scattered coral patches, keeping 3x3 rings, corridors, and current lanes open.
    ring_tiles = _nursery_ring_tiles(nurseries, size)
    corridor_tiles = set()
    reserved = set(ring_tiles)

    def _carve_symmetric_corridor(a, b):
        ax, ay = a
        bx, by = b
        sx = 1 if bx >= ax else -1
        sy = 1 if by >= ay else -1
        for x in range(ax, bx + sx, sx):
            corridor_tiles.add((x, ay))
            corridor_tiles.add(_mirror(x, ay, size))
        for y in range(ay, by + sy, sy):
            corridor_tiles.add((bx, y))
            corridor_tiles.add(_mirror(bx, y, size))

    for nursery in nurseries[1:]:
        _carve_symmetric_corridor(h0, tuple(nursery["pos"]))
    reserved |= corridor_tiles

    def _set_current_pair(x, y, direction):
        mx, my = _mirror(x, y, size)
        if (x, y) == (mx, my):
            return
        if (x, y) in nursery_positions or (mx, my) in nursery_positions:
            return
        if currents[y][x] != "" or currents[my][mx] != "":
            return
        currents[y][x] = direction
        currents[my][mx] = OPPOSITE_CURRENT[direction]
        reserved.add((x, y))
        reserved.add((mx, my))

    y_outer = max(h_off + 2, size // 4)
    for x in range(h_off, size - h_off):
        _set_current_pair(x, y_outer, "E")
    for y in range(y_outer + 1, size - 1 - y_outer):
        _set_current_pair(y_outer, y, "S")
    if size >= 16:
        y_inner = size // 2 - 2
        if y_inner != y_outer:
            for x in range(h_off + 2, size - h_off - 2):
                _set_current_pair(x, y_inner, "W")

    placed = _carve_reef_spines(tiles, currents, nurseries, ring_tiles, corridor_tiles, size)

    def _touches_bleached(x, y):
        for dx, dy in DIRS.values():
            nx, ny = x + dx, y + dy
            if _in_bounds(nx, ny, size) and tiles[ny][nx] == TILE_BLEACHED:
                return True
        return False

    canonical_open = [
        (x, y) for y in range(size) for x in range(size) if (x, y) < _mirror(x, y, size) and (x, y) not in reserved
    ]
    target_bleached = int(size * size * BLEACHED_CORAL_RATIO)
    for _ in range(PATCH_GEN_MAX_ATTEMPTS):
        if placed >= target_bleached or not canonical_open:
            break
        sx, sy = rng.choice(canonical_open)
        if tiles[sy][sx] != TILE_WATER or _touches_bleached(sx, sy):
            continue
        msx, msy = _mirror(sx, sy, size)
        if _manhattan((sx, sy), (msx, msy)) <= 1:
            continue

        patch_target = rng.randint(PATCH_MIN_SIZE, PATCH_MAX_SIZE)
        patch = [(sx, sy)]
        patch_set = {(sx, sy)}
        mirror_set = {(msx, msy)}
        frontier = set()
        for dx, dy in DIRS.values():
            nx, ny = sx + dx, sy + dy
            if _in_bounds(nx, ny, size):
                frontier.add((nx, ny))

        while len(patch) < patch_target and frontier:
            cand = rng.choice(sorted(frontier))
            frontier.remove(cand)
            cx, cy = cand
            mc = _mirror(cx, cy, size)
            if cand == mc or cand in reserved or cand in patch_set or cand in mirror_set:
                continue
            if tiles[cy][cx] != TILE_WATER or _touches_bleached(cx, cy):
                continue
            if any((mc[0] + dx, mc[1] + dy) in patch_set for dx, dy in DIRS.values()):
                continue
            patch.append(cand)
            patch_set.add(cand)
            mirror_set.add(mc)
            for dx, dy in DIRS.values():
                nx, ny = cx + dx, cy + dy
                if _in_bounds(nx, ny, size) and (nx, ny) not in patch_set:
                    frontier.add((nx, ny))

        if len(patch) < PATCH_MIN_SIZE:
            continue
        for px, py in patch:
            mx, my = _mirror(px, py, size)
            tiles[py][px] = TILE_BLEACHED
            tiles[my][mx] = TILE_BLEACHED
        placed += 2 * len(patch)

    patches = _find_bleached_patches(tiles, size)

    frag_map = {}
    _spawn_fragments(tiles, frag_map, ring_tiles, size, INITIAL_FRAGMENT_PAIRS_PER_KIND, rng)

    board = {
        "size": size,
        "tiles": tiles,
        "currents": currents,
        "fragments": _serialize_fragments(frag_map),
        "stashes": [],
    }
    return board, nurseries, patches


def _initialize(state, env):
    cfg = _read_cfg(env.configuration)
    seed = resolve_episode_seed(env)
    board, nurseries, patches = _generate_map(cfg, seed)
    size = cfg["boardSize"]
    tiles = board["tiles"]

    players = []
    start_count = min(cfg["startingParrotfish"], cfg["maxUnitsPerPlayer"], len(SPAWN_OFFSETS))
    for p in range(len(state)):
        home = nurseries[p]
        hx, hy = home["pos"]
        offsets = _spawn_offsets(p)
        units = {}
        for dx, dy in offsets:
            if len(units) >= start_count:
                break
            sx, sy = hx + dx, hy + dy
            if _in_bounds(sx, sy, size) and _walkable(tiles[sy][sx]):
                uid = f"u{len(units)}"
                units[uid] = _new_unit("PARROTFISH", (sx, sy))
        players.append(
            {
                "score": 0,
                "units_built": 0,
                "build_reserve": 0,
                "claimed_bridges": [],
                "units": units,
            }
        )

    obs0 = state[0].observation
    _set_field(obs0, "tide", {"phase": 0, "turns_to_flip": cfg["tideCycleTurns"]})
    _set_field(obs0, "board", board)
    _set_field(obs0, "nurseries", nurseries)
    _set_field(obs0, "players", players)
    _set_field(obs0, "_patches", patches)

    for p in range(len(state)):
        _set_field(state[p].observation, "player", p)
        state[p].reward = 0


def _validate_unit_action(p, unit, raw_act, tiles, size, frag_map, stash_map, nursery_by_id):
    if not isinstance(raw_act, list) or not raw_act or not isinstance(raw_act[0], str):
        return ["PASS"]

    op = raw_act[0]
    ux, uy = unit["pos"]
    pos = (ux, uy)
    spec = UNIT_SPECS[unit["type"]]
    cargo = unit["cargo"]
    used = _cargo_total(cargo)

    if op == "PASS" and len(raw_act) == 1:
        return ["PASS"]

    if op in DIRS and len(raw_act) == 1:
        if unit["move_cooldown"] > 0:
            return ["PASS"]
        dx, dy = DIRS[op]
        nx, ny = ux + dx, uy + dy
        if _in_bounds(nx, ny, size) and _walkable(tiles[ny][nx]):
            return [op]
        return ["PASS"]

    if op == "HARVEST" and len(raw_act) == 1:
        frag = frag_map.get(pos)
        if spec["can_harvest"] and used < spec["cargo"] and frag is not None and frag["count"] > 0:
            return ["HARVEST"]
        return ["PASS"]

    if op == "DROP" and len(raw_act) == 2 and isinstance(raw_act[1], str):
        item = raw_act[1]
        key = ITEM_TO_KEY.get(item)
        if key is not None and cargo[key] > 0 and tiles[uy][ux] == _coral_tile(p):
            return ["DROP", item]
        return ["PASS"]

    if op == "PICKUP" and len(raw_act) == 2 and isinstance(raw_act[1], str):
        item = raw_act[1]
        key = ITEM_TO_KEY.get(item)
        stash = stash_map.get(pos)
        if (
            key is not None
            and used < spec["cargo"]
            and tiles[uy][ux] in (TILE_CORAL_0, TILE_CORAL_1)
            and stash is not None
            and stash[key] > 0
        ):
            return ["PICKUP", item]
        return ["PASS"]

    if op == "DEPOSIT" and len(raw_act) == 3 and isinstance(raw_act[1], str) and isinstance(raw_act[2], str):
        item, nid = raw_act[1], raw_act[2]
        key = ITEM_TO_KEY.get(item)
        nursery = nursery_by_id.get(nid)
        if key is None or nursery is None or cargo[key] <= 0 or _chebyshev(pos, nursery["pos"]) != 1:
            return ["PASS"]
        if nursery["kind"] == "HOME":
            return ["DEPOSIT", item, nid] if nursery["owner"] == p else ["PASS"]
        if nursery["dormant_turns"] == 0 and item in RAW_ITEMS:
            return ["DEPOSIT", item, nid]
        return ["PASS"]

    if op == "WITHDRAW" and len(raw_act) == 2 and isinstance(raw_act[1], str):
        nid = raw_act[1]
        nursery = nursery_by_id.get(nid)
        if nursery is None or used >= spec["cargo"] or _chebyshev(pos, nursery["pos"]) != 1:
            return ["PASS"]
        if nursery["kind"] == "HOME" and nursery["owner"] != p:
            return ["PASS"]
        return ["WITHDRAW", nid]

    if op == "DOCK" and len(raw_act) == 2 and isinstance(raw_act[1], str):
        nid = raw_act[1]
        nursery = nursery_by_id.get(nid)
        if not spec["can_dock"] or nursery is None or _chebyshev(pos, nursery["pos"]) != 1:
            return ["PASS"]
        if nursery["kind"] == "HOME" and nursery["owner"] != p:
            return ["PASS"]
        return ["DOCK", nid]

    if op == "RESTORE" and len(raw_act) == 2 and isinstance(raw_act[1], str):
        direction = raw_act[1]
        if not spec["can_restore"] or cargo["bio_cement"] <= 0 or direction not in DIRS:
            return ["PASS"]
        dx, dy = DIRS[direction]
        nx, ny = ux + dx, uy + dy
        if _in_bounds(nx, ny, size) and tiles[ny][nx] == TILE_BLEACHED:
            return ["RESTORE", direction]
        return ["PASS"]

    return ["PASS"]


def _resolve_movement(players, actions, tiles, currents, size):
    all_units = {}
    start = {}
    for p, pl in enumerate(players):
        for uid, unit in pl["units"].items():
            key = (p, uid)
            all_units[key] = unit
            start[key] = (unit["pos"][0], unit["pos"][1])

    initial_occupied = set(start.values())
    moving = set()
    target = {}
    fallback_t1 = {}
    with_current = {}

    for key, unit in all_units.items():
        act = actions[key]
        if act[0] not in DIRS:
            continue
        p, _ = key
        sx, sy = start[key]
        dx, dy = DIRS[act[0]]
        t1 = (sx + dx, sy + dy)
        rode = currents[sy][sx] == DIR_TO_CURRENT[act[0]]
        spec = UNIT_SPECS[unit["type"]]

        moving.add(key)
        with_current[key] = rode
        target[key] = t1
        fallback_t1[key] = None

        # Dashes inspect tile 1 against pre-move positions; rival coral on tile 1 cancels the boost.
        if spec["current_dash"] and rode and tiles[t1[1]][t1[0]] != _rival_coral_tile(p) and t1 not in initial_occupied:
            t2 = (sx + 2 * dx, sy + 2 * dy)
            if _in_bounds(t2[0], t2[1], size) and _walkable(tiles[t2[1]][t2[0]]):
                target[key] = t2
                fallback_t1[key] = t1

    def _reject(key):
        if fallback_t1[key] is not None:
            target[key] = fallback_t1[key]
            fallback_t1[key] = None
        else:
            moving.discard(key)

    while True:
        stationary_pos = {start[k] for k in all_units if k not in moving}
        hit_stationary = [k for k in moving if target[k] in stationary_pos]
        if hit_stationary:
            for k in hit_stationary:
                _reject(k)
            continue

        by_target = {}
        for k in moving:
            by_target.setdefault(target[k], []).append(k)

        losers = []
        for group in by_target.values():
            if len(group) <= 1:
                continue
            if len({k[0] for k in group}) == 1:
                losers.extend(group)
                continue
            max_w = max(UNIT_SPECS[all_units[k]["type"]]["weight"] for k in group)
            top = [k for k in group if UNIT_SPECS[all_units[k]["type"]]["weight"] == max_w]
            if len(top) == 1:
                winner = top[0]
                losers.extend(k for k in group if k != winner)
            else:
                losers.extend(group)

        if losers:
            for k in losers:
                _reject(k)
            continue

        # Every target now has a single claimant and is not stationary, so components are paths or cycles.
        mover_at = {start[k]: k for k in moving}
        visited = set()
        cycle_losers = []
        for k in sorted(moving, key=lambda item: (item[0], _unit_sort_key(item[1]))):
            if k in visited:
                continue
            path_nodes = []
            path_idx = {}
            cur = k
            while cur is not None and cur not in visited:
                if cur in path_idx:
                    cycle = path_nodes[path_idx[cur] :]
                    is_friendly_swap = (
                        len(cycle) == 2
                        and cycle[0][0] == cycle[1][0]
                        and _manhattan(start[cycle[0]], start[cycle[1]]) == 1
                    )
                    if not is_friendly_swap:
                        cycle_losers.extend(cycle)
                    break
                path_idx[cur] = len(path_nodes)
                path_nodes.append(cur)
                cur = mover_at.get(target[cur])
            visited.update(path_nodes)

        if cycle_losers:
            for k in cycle_losers:
                _reject(k)
            continue

        break

    moved_units = set()
    for key in moving:
        p, _ = key
        unit = all_units[key]
        tx, ty = target[key]
        unit["pos"] = [tx, ty]
        moved_units.add(key)

        on_rival = tiles[ty][tx] == _rival_coral_tile(p)
        on_friendly = tiles[ty][tx] == _coral_tile(p)
        if unit["type"] == "CRAB":
            unit["move_cooldown"] = 2 if on_rival else (0 if with_current[key] or on_friendly else 1)
        else:
            unit["move_cooldown"] = 1 if on_rival else 0

    return moved_units


def _resolve_interactions(players, actions, tiles, frag_map, stash_map, nurseries, nursery_by_id, cfg):
    nursery_interacted = set()
    restored = []
    restore_reqs = {}
    dock_reqs = {}
    deposit_reqs = {}
    withdraw_reqs = {}

    for p, pl in enumerate(players):
        for uid in sorted(pl["units"], key=_unit_sort_key):
            key = (p, uid)
            unit = pl["units"][uid]
            act = actions[key]
            op = act[0]
            pos = (unit["pos"][0], unit["pos"][1])

            if op == "HARVEST":
                frag = frag_map[pos]
                spec = UNIT_SPECS[unit["type"]]
                free = spec["cargo"] - _cargo_total(unit["cargo"])
                taken = min(spec["harvest_amount"], free, frag["count"])
                unit["cargo"][ITEM_TO_KEY[frag["kind"]]] += taken
                frag["count"] -= taken
                if frag["count"] == 0:
                    del frag_map[pos]
            elif op == "DROP":
                item_key = ITEM_TO_KEY[act[1]]
                unit["cargo"][item_key] -= 1
                stash = stash_map.setdefault(pos, {"calcium": 0, "algae": 0, "bio_cement": 0})
                stash[item_key] += 1
            elif op == "PICKUP":
                item_key = ITEM_TO_KEY[act[1]]
                stash = stash_map[pos]
                stash[item_key] -= 1
                unit["cargo"][item_key] += 1
                if stash["calcium"] == 0 and stash["algae"] == 0 and stash["bio_cement"] == 0:
                    del stash_map[pos]
            elif op == "RESTORE":
                dx, dy = DIRS[act[1]]
                restore_reqs.setdefault((pos[0] + dx, pos[1] + dy), []).append(key)
            elif op == "DOCK":
                dock_reqs.setdefault((act[1], p), []).append(key)
            elif op == "DEPOSIT":
                deposit_reqs.setdefault(act[2], []).append((key, act[1]))
            elif op == "WITHDRAW":
                withdraw_reqs.setdefault(act[1], []).append(key)

    for (tx, ty), reqs in sorted(restore_reqs.items()):
        if len({p for p, _ in reqs}) > 1:
            continue
        winner = min(reqs, key=lambda item: _unit_sort_key(item[1]))
        p, uid = winner
        players[p]["units"][uid]["cargo"]["bio_cement"] -= 1
        tiles[ty][tx] = _coral_tile(p)
        restored.append((p, (tx, ty)))

    # Resolve DOCK before DEPOSIT so a Wrasse docking this turn boosts a batch completed on the same turn.
    for (nid, p), reqs in sorted(dock_reqs.items()):
        nursery = nursery_by_id[nid]
        if p in nursery["docked_players"]:
            continue
        _, uid = min(reqs, key=lambda item: _unit_sort_key(item[1]))
        unit = players[p]["units"][uid]
        nursery["docked_players"] = sorted(set(nursery["docked_players"]) | {p})
        unit["docked_nursery"] = nid
        unit["nursery_idle_turns"] = 0

    for nursery in nurseries:
        nid = nursery["id"]
        reqs = deposit_reqs.get(nid)
        if not reqs:
            continue
        max_slots = cfg["homeNurserySlots"] if nursery["kind"] == "HOME" else cfg["centralNurserySlots"]

        raw_by_player = {0: {"CALCIUM": [], "ALGAE": []}, 1: {"CALCIUM": [], "ALGAE": []}}
        for (p, uid), item in sorted(reqs, key=lambda entry: (entry[0][0], _unit_sort_key(entry[0][1]))):
            if item == "BIO_CEMENT":
                players[p]["units"][uid]["cargo"]["bio_cement"] -= 1
                players[p]["build_reserve"] += 1
                nursery_interacted.add((p, uid))
            else:
                raw_by_player[p][item].append(uid)

        # Fill each player's existing unmatched half-slot before allocating new slots.
        for p in (0, 1):
            half_slot = next((s for s in nursery["slots"] if s["owner"] == p and s["turns_left"] == -1), None)
            if half_slot is None:
                continue
            needed = "ALGAE" if half_slot["calcium"] == 1 else "CALCIUM"
            if raw_by_player[p][needed]:
                uid = raw_by_player[p][needed].pop(0)
                players[p]["units"][uid]["cargo"][ITEM_TO_KEY[needed]] -= 1
                half_slot[ITEM_TO_KEY[needed]] = 1
                half_slot["turns_left"] = _batch_duration(nursery, p, cfg)
                half_slot["expires_in"] = -1
                nursery_interacted.add((p, uid))

        queues = {0: deque(), 1: deque()}
        for p in (0, 1):
            cals = raw_by_player[p]["CALCIUM"]
            algs = raw_by_player[p]["ALGAE"]
            pair_count = min(len(cals), len(algs))
            for idx in range(pair_count):
                queues[p].append(("PAIR", cals[idx], algs[idx]))
            has_half = any(s["owner"] == p and s["turns_left"] == -1 for s in nursery["slots"])
            if not has_half:
                if len(cals) > pair_count:
                    queues[p].append(("HALF", "CALCIUM", cals[pair_count]))
                elif len(algs) > pair_count:
                    queues[p].append(("HALF", "ALGAE", algs[pair_count]))

        def _commit_slot(p, entry):
            if entry[0] == "PAIR":
                _, cal_uid, alg_uid = entry
                players[p]["units"][cal_uid]["cargo"]["calcium"] -= 1
                players[p]["units"][alg_uid]["cargo"]["algae"] -= 1
                nursery["slots"].append(
                    {
                        "owner": p,
                        "calcium": 1,
                        "algae": 1,
                        "turns_left": _batch_duration(nursery, p, cfg),
                        "expires_in": -1,
                    }
                )
                nursery_interacted.add((p, cal_uid))
                nursery_interacted.add((p, alg_uid))
            else:
                _, item, uid = entry
                players[p]["units"][uid]["cargo"][ITEM_TO_KEY[item]] -= 1
                nursery["slots"].append(
                    {
                        "owner": p,
                        "calcium": 1 if item == "CALCIUM" else 0,
                        "algae": 1 if item == "ALGAE" else 0,
                        "turns_left": -1,
                        "expires_in": cfg["recipeExpiryTurns"],
                    }
                )
                nursery_interacted.add((p, uid))

        open_slots = max(0, max_slots - len(nursery["slots"]))
        while open_slots > 0 and (queues[0] or queues[1]):
            if queues[0] and queues[1]:
                if open_slots == 1:
                    k0, k1 = queues[0][0][0], queues[1][0][0]
                    if k0 == k1:
                        break
                    winner = 0 if k0 == "PAIR" else 1
                    _commit_slot(winner, queues[winner].popleft())
                    open_slots -= 1
                    break
                _commit_slot(0, queues[0].popleft())
                _commit_slot(1, queues[1].popleft())
                open_slots -= 2
            elif queues[0]:
                _commit_slot(0, queues[0].popleft())
                open_slots -= 1
            else:
                _commit_slot(1, queues[1].popleft())
                open_slots -= 1

    for nursery in nurseries:
        nid = nursery["id"]
        reqs = withdraw_reqs.get(nid)
        if not reqs:
            continue
        by_player = {0: [], 1: []}
        for p, uid in sorted(reqs, key=lambda item: (item[0], _unit_sort_key(item[1]))):
            by_player[p].append(uid)

        remaining = {0: deque(), 1: deque()}
        for p in (0, 1):
            for uid in by_player[p]:
                own_indices = [
                    i for i, out in enumerate(nursery["outputs"]) if out["owner"] == p and out["unlocks_in"] > 0
                ]
                if own_indices:
                    pick = min(own_indices, key=lambda i: (nursery["outputs"][i]["unlocks_in"], i))
                    nursery["outputs"].pop(pick)
                    players[p]["units"][uid]["cargo"]["bio_cement"] += 1
                    nursery_interacted.add((p, uid))
                else:
                    remaining[p].append(uid)

        def _take_unlocked(p, uid):
            idx = next(i for i, out in enumerate(nursery["outputs"]) if out["owner"] is None or out["unlocks_in"] == 0)
            nursery["outputs"].pop(idx)
            players[p]["units"][uid]["cargo"]["bio_cement"] += 1
            nursery_interacted.add((p, uid))

        unlocked_count = sum(1 for out in nursery["outputs"] if out["owner"] is None or out["unlocks_in"] == 0)
        while unlocked_count > 0 and (remaining[0] or remaining[1]):
            if remaining[0] and remaining[1]:
                if unlocked_count == 1:
                    break
                _take_unlocked(0, remaining[0].popleft())
                _take_unlocked(1, remaining[1].popleft())
                unlocked_count -= 2
            elif remaining[0]:
                _take_unlocked(0, remaining[0].popleft())
                unlocked_count -= 1
            else:
                _take_unlocked(1, remaining[1].popleft())
                unlocked_count -= 1

        if nursery["kind"] == "HOME":
            owner = nursery["owner"]
            while remaining[owner] and players[owner]["build_reserve"] > 0:
                uid = remaining[owner].popleft()
                players[owner]["build_reserve"] -= 1
                players[owner]["units"][uid]["cargo"]["bio_cement"] += 1
                nursery_interacted.add((owner, uid))

    return nursery_interacted, restored


def _resolve_builds(players, build_queues, nurseries, tiles, size, cfg):
    if not any(build_queues.values()):
        return set()
    occupied = {(u["pos"][0], u["pos"][1]) for pl in players for u in pl["units"].values()}
    homes = {n["owner"]: n for n in nurseries if n["kind"] == "HOME"}
    spawned = set()

    for p, pl in enumerate(players):
        home = homes.get(p)
        if home is None:
            continue
        hx, hy = home["pos"]
        offsets = _spawn_offsets(p)
        for utype in build_queues[p]:
            if not isinstance(utype, str) or utype not in UNIT_SPECS:
                continue
            if len(pl["units"]) >= cfg["maxUnitsPerPlayer"]:
                continue
            surcharge = BUILD_SURCHARGE_STEP * (pl["units_built"] // BUILD_SURCHARGE_INTERVAL)
            cost = UNIT_SPECS[utype]["base_cost"] + surcharge
            if pl["build_reserve"] < cost:
                continue
            spawn_pos = None
            for dx, dy in offsets:
                sx, sy = hx + dx, hy + dy
                if _in_bounds(sx, sy, size) and _walkable(tiles[sy][sx]) and (sx, sy) not in occupied:
                    spawn_pos = (sx, sy)
                    break
            if spawn_pos is None:
                continue
            pl["build_reserve"] -= cost
            pl["units_built"] += 1
            uid = f"u{len(pl['units'])}"
            pl["units"][uid] = _new_unit(utype, spawn_pos)
            occupied.add(spawn_pos)
            spawned.add((p, uid))

    return spawned


def _pulse_destination(unit_pos, nursery_pos, tiles, size, occupied):
    ux, uy = unit_pos
    nx, ny = nursery_pos
    step_x = (ux > nx) - (ux < nx)
    step_y = (uy > ny) - (uy < ny)
    direct = (ux + step_x, uy + step_y)
    if _in_bounds(direct[0], direct[1], size) and _walkable(tiles[direct[1]][direct[0]]) and direct not in occupied:
        return direct

    best = None
    best_key = None
    for y in range(size):
        for x in range(size):
            if (x, y) in occupied or not _walkable(tiles[y][x]):
                continue
            cheb = _chebyshev((x, y), nursery_pos)
            if cheb <= 1:
                continue
            dist_sq = (x - nx) ** 2 + (y - ny) ** 2
            rank = (_manhattan((x, y), unit_pos), cheb, dist_sq, y, x)
            if best_key is None or rank < best_key:
                best_key = rank
                best = (x, y)
    return best


def _tick_world(
    players,
    nurseries,
    tiles,
    currents,
    frag_map,
    tide,
    size,
    next_step,
    seed,
    moved_units,
    prev_adj_nursery,
    nursery_interacted,
    spawned,
    cfg,
):
    # Tick pre-existing output locks and dormancy before ejecting new outputs or starting fresh dormancy.
    for nursery in nurseries:
        docked = set(nursery["docked_players"])
        for out in nursery["outputs"]:
            if out["unlocks_in"] > 0:
                owner = out["owner"]
                delta = 1
                if owner is not None:
                    # Own docked Wrasse holds the lock; rival docked Wrasse drains it twice as fast (both cancel to 1).
                    if owner in docked:
                        delta -= 1
                    if (1 - owner) in docked:
                        delta += 1
                if delta > 0:
                    out["unlocks_in"] = max(0, out["unlocks_in"] - delta)
                    if out["unlocks_in"] == 0:
                        out["owner"] = None

    was_dormant = set()
    for nursery in nurseries:
        if nursery["kind"] == "CENTRAL" and nursery["dormant_turns"] > 0:
            was_dormant.add(nursery["id"])
            step_down = 2 if nursery["docked_players"] else 1
            nursery["dormant_turns"] = max(0, nursery["dormant_turns"] - step_down)
            if nursery["dormant_turns"] == 0:
                nursery["batches_left"] = cfg["centralNurseryBatchLimit"]

    for nursery in nurseries:
        new_slots = []
        finished = 0
        for slot in nursery["slots"]:
            if slot["turns_left"] > 0:
                slot["turns_left"] -= 1
                if slot["turns_left"] == 0:
                    nursery["outputs"].append({"owner": slot["owner"], "unlocks_in": cfg["outputClaimTurns"]})
                    finished += 1
                else:
                    new_slots.append(slot)
            else:
                slot["expires_in"] -= 1
                if slot["expires_in"] > 0:
                    new_slots.append(slot)
        nursery["slots"] = new_slots

        if nursery["kind"] == "CENTRAL" and nursery["id"] not in was_dormant and finished > 0:
            nursery["batches_left"] = max(0, nursery["batches_left"] - finished)
            if nursery["batches_left"] == 0:
                nursery["dormant_turns"] = cfg["centralNurseryDormantTurns"]

    for p, pl in enumerate(players):
        for uid, unit in pl["units"].items():
            if (p, uid) not in moved_units and unit["move_cooldown"] > 0:
                unit["move_cooldown"] -= 1

    occupied = {(u["pos"][0], u["pos"][1]) for pl in players for u in pl["units"].values()}
    sorted_nurseries = sorted(nurseries, key=lambda n: n["id"])
    for p, pl in enumerate(players):
        for uid in sorted(pl["units"], key=_unit_sort_key):
            key = (p, uid)
            unit = pl["units"][uid]
            if key in spawned or key in nursery_interacted or unit["docked_nursery"] is not None:
                unit["nursery_idle_turns"] = 0
                continue
            pos = (unit["pos"][0], unit["pos"][1])
            adj_nursery = next((n for n in sorted_nurseries if _chebyshev(pos, n["pos"]) == 1), None)
            if adj_nursery is None:
                unit["nursery_idle_turns"] = 0
                continue
            if key in moved_units and prev_adj_nursery.get(key) != adj_nursery["id"]:
                unit["nursery_idle_turns"] = 0
                continue
            unit["nursery_idle_turns"] += 1
            if unit["nursery_idle_turns"] >= cfg["nurseryIdleLimit"]:
                dest = _pulse_destination(pos, tuple(adj_nursery["pos"]), tiles, size, occupied)
                if dest is not None:
                    occupied.discard(pos)
                    occupied.add(dest)
                    unit["pos"] = [dest[0], dest[1]]
                    unit["nursery_idle_turns"] = 0
                else:
                    unit["nursery_idle_turns"] = cfg["nurseryIdleLimit"]

    if next_step % cfg["fragmentSpawnInterval"] == 0:
        rng = random.Random((seed * 1_000_003) ^ (next_step * 97 + 1))
        ring_tiles = _nursery_ring_tiles(nurseries, size)
        _spawn_fragments(tiles, frag_map, ring_tiles, size, SPAWN_PAIRS_PER_KIND, rng)

    cycle = cfg["tideCycleTurns"]
    if next_step % cycle == 0:
        for y in range(size):
            row = currents[y]
            for x in range(size):
                if row[x]:
                    row[x] = OPPOSITE_CURRENT[row[x]]
        tide["phase"] = 1 - tide["phase"]
    tide["turns_to_flip"] = cycle - (next_step % cycle)


def _score_restorations(players, nurseries, tiles, size, patches, restored, cfg):
    if not restored:
        return patches

    restored_by_player = {0: False, 1: False}
    for p, _ in restored:
        players[p]["score"] += 1
        restored_by_player[p] = True

    remaining_patches = []
    for patch in patches:
        if any(tiles[py][px] == TILE_BLEACHED for px, py in patch):
            remaining_patches.append(patch)
            continue
        c0 = sum(1 for px, py in patch if tiles[py][px] == TILE_CORAL_0)
        c1 = sum(1 for px, py in patch if tiles[py][px] == TILE_CORAL_1)
        if c0 > c1:
            players[0]["score"] += cfg["patchBonus"]
        elif c1 > c0:
            players[1]["score"] += cfg["patchBonus"]

    for p in (0, 1):
        if not restored_by_player[p]:
            continue
        eligible = sorted(
            (n for n in nurseries if n["kind"] == "CENTRAL" or n["owner"] == p),
            key=lambda n: n["id"],
        )
        parent = {n["id"]: n["id"] for n in eligible}

        def _find(nid):
            while parent[nid] != nid:
                parent[nid] = parent[parent[nid]]
                nid = parent[nid]
            return nid

        def _union(a, b):
            ra, rb = _find(a), _find(b)
            if ra == rb:
                return False
            parent[rb] = ra
            return True

        for a, b in players[p]["claimed_bridges"]:
            if a in parent and b in parent:
                _union(a, b)

        adj_eligible = {}
        for nursery in eligible:
            nx, ny = nursery["pos"]
            nid = nursery["id"]
            # Chebyshev <= 2 lets coral touching a nursery's open 3x3 water ring complete a bridge.
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    if dx == 0 and dy == 0:
                        continue
                    tx, ty = nx + dx, ny + dy
                    if _in_bounds(tx, ty, size):
                        adj_eligible.setdefault((tx, ty), []).append(nid)

        own_coral = _coral_tile(p)
        visited = set()
        for y in range(size):
            for x in range(size):
                if tiles[y][x] != own_coral or (x, y) in visited:
                    continue
                touched = set()
                queue = deque([(x, y)])
                visited.add((x, y))
                while queue:
                    cx, cy = queue.popleft()
                    for nid in adj_eligible.get((cx, cy), ()):
                        touched.add(nid)
                    for dx, dy in DIRS.values():
                        nx, ny = cx + dx, cy + dy
                        if _in_bounds(nx, ny, size) and (nx, ny) not in visited and tiles[ny][nx] == own_coral:
                            visited.add((nx, ny))
                            queue.append((nx, ny))
                if len(touched) >= 2:
                    ordered = sorted(touched)
                    anchor = ordered[0]
                    for other in ordered[1:]:
                        if _union(anchor, other):
                            players[p]["claimed_bridges"].append([anchor, other])
                            players[p]["score"] += cfg["bridgeBonus"]

    return remaining_patches


def interpreter(state, env):
    obs0 = state[0].observation
    if not _get(obs0, "board", None):
        _initialize(state, env)
        return state

    if env.done:
        return state

    players = obs0["players"]
    if any(s.status in _FRAMEWORK_FAILURE_STATUSES for s in state):
        for p, s in enumerate(state):
            if s.status == "ACTIVE":
                s.status = "DONE"
                s.reward = int(players[p]["score"])
        return state

    cfg = _read_cfg(env.configuration)
    board = obs0["board"]
    tide = obs0["tide"]
    nurseries = obs0["nurseries"]
    patches = _get(obs0, "_patches", [])
    size = board["size"]
    tiles = board["tiles"]
    currents = board["currents"]
    nursery_by_id = {n["id"]: n for n in nurseries}
    frag_map = {(f["pos"][0], f["pos"][1]): {"kind": f["kind"], "count": f["count"]} for f in board["fragments"]}
    stash_map = {
        (s["pos"][0], s["pos"][1]): {
            "calcium": s["calcium"],
            "algae": s["algae"],
            "bio_cement": s["bio_cement"],
        }
        for s in board["stashes"]
    }

    # 1. Validate actions.
    validated = {}
    build_queues = {}
    for p, pl in enumerate(players):
        raw = state[p].action if isinstance(state[p].action, dict) else {}
        raw_units = raw.get("units") if isinstance(raw.get("units"), dict) else {}
        build_queues[p] = raw.get("build") if isinstance(raw.get("build"), list) else []
        for uid, unit in pl["units"].items():
            validated[(p, uid)] = _validate_unit_action(
                p, unit, raw_units.get(uid), tiles, size, frag_map, stash_map, nursery_by_id
            )

    # Undock any Wrasse performing a validated action other than PASS, DEPOSIT/WITHDRAW, or re-DOCK at its nursery.
    for p, pl in enumerate(players):
        for uid, unit in pl["units"].items():
            docked_id = unit["docked_nursery"]
            if docked_id is None:
                continue
            act = validated[(p, uid)]
            op = act[0]
            stays = (
                op == "PASS"
                or (op == "DEPOSIT" and act[2] == docked_id)
                or (op in ("WITHDRAW", "DOCK") and act[1] == docked_id)
            )
            if not stays:
                unit["docked_nursery"] = None
                nursery = nursery_by_id.get(docked_id)
                if nursery is not None and p in nursery["docked_players"]:
                    nursery["docked_players"] = [owner for owner in nursery["docked_players"] if owner != p]

    # Track pre-move nursery adjacency so moving along the same ring cannot reset the idle pulse timer.
    sorted_nurseries = sorted(nurseries, key=lambda n: n["id"])
    prev_adj_nursery = {
        (p, uid): next((n["id"] for n in sorted_nurseries if _chebyshev(unit["pos"], n["pos"]) == 1), None)
        for p, pl in enumerate(players)
        for uid, unit in pl["units"].items()
    }

    # 2. Move simultaneously.
    moved_units = _resolve_movement(players, validated, tiles, currents, size)

    # 3. Interact simultaneously.
    nursery_interacted, restored = _resolve_interactions(
        players, validated, tiles, frag_map, stash_map, nurseries, nursery_by_id, cfg
    )

    # 4. Build queues in order.
    spawned = _resolve_builds(players, build_queues, nurseries, tiles, size, cfg)

    # 5. Tick world state.
    step = int(_get(obs0, "step", 0))
    next_step = step + 1
    seed = int(env.info.get("seed", 0)) if hasattr(env, "info") and env.info else 0
    _tick_world(
        players,
        nurseries,
        tiles,
        currents,
        frag_map,
        tide,
        size,
        next_step,
        seed,
        moved_units,
        prev_adj_nursery,
        nursery_interacted,
        spawned,
        cfg,
    )

    # 6. Score & publish observations.
    remaining_patches = _score_restorations(players, nurseries, tiles, size, patches, restored, cfg)
    _set_field(obs0, "_patches", remaining_patches)
    board["fragments"] = _serialize_fragments(frag_map)
    board["stashes"] = _serialize_stashes(stash_map)

    for p in range(len(state)):
        state[p].reward = int(players[p]["score"])

    # core.py increments observation.step after interpreter returns; -2 ends on the final recorded step.
    if step >= cfg["episodeSteps"] - 2:
        for s in state:
            if s.status == "ACTIVE":
                s.status = "DONE"

    return state


def renderer(state, env):
    obs = state[0].observation
    board = _get(obs, "board", None)
    if not board:
        return "Tide Shift (uninitialized)\n"

    size = board["size"]
    tiles = board["tiles"]
    currents = board["currents"]
    tide = _get(obs, "tide", {})
    nurseries = _get(obs, "nurseries", [])
    players = _get(obs, "players", [])

    unit_at = {}
    for p, pl in enumerate(players):
        for unit in pl["units"].values():
            glyph = _UNIT_GLYPHS.get(unit["type"], "?")
            unit_at[(unit["pos"][0], unit["pos"][1])] = glyph if p == 0 else glyph.lower()

    nursery_at = {(n["pos"][0], n["pos"][1]): n for n in nurseries}
    frag_at = {(f["pos"][0], f["pos"][1]): f["kind"] for f in board.get("fragments", [])}
    stash_at = {(s["pos"][0], s["pos"][1]) for s in board.get("stashes", [])}

    lines = [
        f"Step {_get(obs, 'step', 0)} | Tide phase {tide.get('phase', 0)} (flip in {tide.get('turns_to_flip', 0)})"
    ]
    for p, pl in enumerate(players):
        lines.append(
            f"P{p}: score={pl['score']} reserve={pl['build_reserve']} built={pl['units_built']} "
            f"units={len(pl['units'])} bridges={len(pl['claimed_bridges'])}"
        )

    for y in range(size):
        row_chars = []
        for x in range(size):
            pos = (x, y)
            if pos in unit_at:
                row_chars.append(unit_at[pos])
            elif pos in nursery_at:
                n = nursery_at[pos]
                row_chars.append("H" if n["kind"] == "HOME" else ("n" if n["dormant_turns"] > 0 else "N"))
            elif pos in frag_at:
                row_chars.append("+" if frag_at[pos] == "CALCIUM" else "*")
            elif tiles[y][x] == TILE_BLEACHED:
                row_chars.append("#")
            elif tiles[y][x] == TILE_CORAL_0:
                row_chars.append("O" if pos in stash_at else "0")
            elif tiles[y][x] == TILE_CORAL_1:
                row_chars.append("X" if pos in stash_at else "1")
            elif currents[y][x]:
                row_chars.append(_CURRENT_GLYPHS.get(currents[y][x], "."))
            else:
                row_chars.append(".")
        lines.append("".join(row_chars))

    for n in nurseries:
        status = f"dormant={n['dormant_turns']}" if n["dormant_turns"] > 0 else f"batches={n['batches_left']}"
        lines.append(
            f"  {n['id']} ({n['kind']} @{n['pos']}): slots={len(n['slots'])} "
            f"outputs={len(n['outputs'])} {status} docked={n['docked_players']}"
        )

    return "\n".join(lines) + "\n"


def html_renderer():
    jspath = path.join(dirpath, "visualizer", "default", "dist", "index.html")
    if path.exists(jspath):
        with open(jspath, encoding="utf-8") as f:
            return f.read()
    return ""
