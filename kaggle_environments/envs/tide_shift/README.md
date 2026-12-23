# Tide Shift

Two players compete simultaneously on a shared, 180-degree-symmetric square grid with full visibility. Each player harvests calcium and algae, refines them into bio-cement at coral nurseries, and restores bleached coral for points. Highest score when the episode ends wins; ties are possible.

For quick-start code and agent-writing details, see [AGENTS.md](AGENTS.md).

## Object Types

### Units

Each player starts with `min(startingParrotfish, maxUnitsPerPlayer, 8)` Parrotfish (default 2) around their home nursery. Units cannot be destroyed. Unit IDs are per player (`u0`, `u1`, ...). Starting positions use `N, W, S, E, NE, NW, SE, SW` around `h0` for player 0 and the 180-degree-mirrored order (`S, E, N, W, SW, SE, NW, NE`) around `h1` for player 1.

| Type | Base Cost | Speed (Still / Boosted) | Cargo | Weight | Harvest | Drop / Pickup | Deposit / Withdraw | Dock | Restore |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `PARROTFISH` | 2 | 1 / 2 tiles per turn (current) | 2 | 1 | 1 / turn | Yes | Yes | No | Yes |
| `CRAB` | 3 | 1 per 2 turns / 1 per turn (current or friendly coral) | 6 | 2 | 2 / turn | Yes | Yes | No | No |
| `WRASSE` | 3 | 1 / 2 tiles per turn (current) | 2 | 1 | No | Yes | Yes | Yes | No |

Every item (`CALCIUM`, `ALGAE`, `BIO_CEMENT`) occupies 1 cargo slot. Building a unit costs `base_cost + units_built // 3` (surcharge steps up by `+1` every 3 built units: `+0` for builds 1–3, `+1` for 4–6, `+2` for 7–9, `+3` for 10), where `units_built` starts at 0 (starting units are not counted) and increments by 1 after each successful build.

### Resources

- `CALCIUM` and `ALGAE`: raw fragments spawned on deep water in separate mirrored bands, one kind per tile, up to 5 per tile.
- `BIO_CEMENT`: produced by combining 1 `CALCIUM` and 1 `ALGAE` in a nursery slot. Used to restore 1 bleached coral tile or deposited into the home nursery's `build_reserve`.

### Tiles

Board coordinates are `[x, y]` with `y` increasing downward; 2D grids are indexed `[y][x]`.

| Code | Kind | Walkable | Notes |
| --- | --- | --- | --- |
| `0` | Deep water | Yes | Can hold fragments and currents. |
| `1` | Bleached coral | No | Can be restored into blooming coral. |
| `2` | Team 0 blooming coral | Yes | Permanent; Team 0 drop counter; no cooldown for Team 0 Crabs; slows Team 1. |
| `3` | Team 1 blooming coral | Yes | Permanent; Team 1 drop counter; no cooldown for Team 1 Crabs; slows Team 0. |
| `4` | Coral nursery | No | Accessible from all 8 adjacent tiles (Chebyshev distance 1). |

### Coral Nurseries

- Home (`h0` for player 0, `h1` for player 1): placed at `(h_off, h_off)` and `(boardSize - 1 - h_off, boardSize - 1 - h_off)` where `h_off = max(2, boardSize // 10)` (`(3, 3)` and `(28, 28)` at default `boardSize = 32`). Owner-only. Holds `homeNurserySlots` (default 2) slots and `build_reserve`. Batch duration is `homeNurseryProcessTurns` (default 6), or `max(1, homeNurseryProcessTurns // 2)` (3 at default) when the owner has a docked Wrasse. `batches_left` is `-1`; home nurseries never become dormant.
- Central (`c0`, `c1`, ...; `owner` is `None`): placed in 180-degree-symmetric pairs up to `2 * (centralNurseryCount // 2)` (default 4). Shared by both players. Holds `centralNurserySlots` (default 3) slots. Batch duration is `centralNurseryProcessTurns` (default 3), or `max(1, centralNurseryProcessTurns - 1)` (2 at default) when the depositing player has a docked Wrasse. After `centralNurseryBatchLimit` (default 10) batches finish while active, the nursery enters dormancy for `centralNurseryDormantTurns` (default 25) turns. While dormant, `DEPOSIT` is rejected, in-flight batches finish normally without reducing the next cycle's `batches_left`, `WITHDRAW` and `DOCK` remain available, and any docked Wrasse stays docked and ticks `dormant_turns` down by 2 per turn (13 turns at default 25). When `dormant_turns` reaches 0, `batches_left` resets to `centralNurseryBatchLimit`.

## Actions

Each turn, an agent returns an object:

```json
{"units": {"u0": ["NORTH"], "u1": ["HARVEST"]}, "build": ["PARROTFISH"]}
```

Unit actions are lists `[op, ...args]`. Omitted unit IDs, unknown unit IDs, wrong arity, wrong types, or actions failing preconditions become `["PASS"]`. Non-dict `units` values become `{}`; non-list `build` values become `[]`. `kaggle-environments`'s `default_schema` coerces `None` and non-dict top-level actions to `{"units": {}, "build": []}` before calling the interpreter.

### Unit Operations

- `["PASS"]` — no operation.
- `["NORTH"]`, `["SOUTH"]`, `["EAST"]`, `["WEST"]` — move in that cardinal direction (`(0, -1)`, `(0, 1)`, `(1, 0)`, `(-1, 0)`). Invalid if `move_cooldown > 0` or the adjacent tile is out of bounds or not walkable.
- `["HARVEST"]` — `PARROTFISH` (takes 1) and `CRAB` (takes up to 2, limited by free cargo and tile count) from the current tile if cargo is not full.
- `["DROP", item]` — place 1 carried `CALCIUM`, `ALGAE`, or `BIO_CEMENT` onto the current tile's stash. Requires standing on friendly blooming coral.
- `["PICKUP", item]` — take 1 `CALCIUM`, `ALGAE`, or `BIO_CEMENT` from the current tile's stash if cargo is not full. Allowed on either team's blooming coral.
- `["DEPOSIT", item, nursery_id]` — requires Chebyshev distance 1 from `nursery_id` and at least 1 of `item` carried. Home nurseries accept only their owner. Central nurseries reject deposits while dormant and accept only `CALCIUM` or `ALGAE`. At home, `BIO_CEMENT` increments `build_reserve` without using a slot.
- `["WITHDRAW", nursery_id]` — requires Chebyshev distance 1 from `nursery_id` and free cargo space. Home nurseries accept only their owner. Allowed on dormant central nurseries.
- `["DOCK", nursery_id]` — `WRASSE` only. Requires Chebyshev distance 1 from `nursery_id` (including dormant central nurseries); home nurseries accept only their owner. Maximum 1 docked Wrasse per team per nursery. While docked, a Wrasse speeds up newly started friendly batches, ticks dormant central nurseries down twice as fast (by 2 per turn, capped at 2 when both teams dock), holds its team's output locks frozen, and drains rival output locks twice as fast (both docked cancel to the normal 1 per turn).
- `["RESTORE", dir]` — `PARROTFISH` only. Requires at least 1 `BIO_CEMENT` and a bleached coral tile (`1`) orthogonally adjacent in `dir`. Converts that tile to friendly blooming coral.

### Build Queue

`build` is an ordered list of `"PARROTFISH"`, `"CRAB"`, or `"WRASSE"`. Entries are processed sequentially against `build_reserve`, incrementing `units_built` (stepping the cost surcharge up by `+1` after every 3rd build) after each successful build. Invalid names, entries exceeding `maxUnitsPerPlayer`, unaffordable entries, or entries when all 8 tiles around home are blocked or occupied are skipped without spending reserve; later affordable entries in the same list are still checked. Spawn order around home for built units mirrors starting positions: `N`, `W`, `S`, `E`, `NE`, `NW`, `SE`, `SW` for player 0 and `S`, `E`, `N`, `W`, `SW`, `SE`, `NW`, `NE` for player 1.

## Movement, Currents, and Collisions

At most one unit may occupy a tile.

- Current boost: a move whose direction matches `board.currents[y][x]` on the unit's starting tile is boosted. For `PARROTFISH` and `WRASSE`, the unit targets 2 tiles ahead if tile 1 is not rival blooming coral, tile 1 is unoccupied before any moves resolve, and tile 2 is in bounds and walkable; otherwise it targets tile 1. If a 2-tile target is later blocked or lost in collision resolution, the unit falls back to tile 1 and re-enters collision resolution. Because tile 1 is checked against pre-move positions rather than swept paths, a dasher does not collide mid-flight with a unit stepping into tile 1 from another tile.
- Cooldowns: entering rival blooming coral cancels any current boost and sets `move_cooldown` on arrival. After a successful move: `PARROTFISH` and `WRASSE` get `1` on rival coral (else `0`); `CRAB` gets `2` on rival coral (even when moving with a current), `0` when moving onto friendly blooming coral or moving with a current onto water, and `1` otherwise. Bounced moves do not assign cooldown. `move_cooldown` decrements by 1 during Tick only for units that did not move that turn; non-move actions remain available during cooldown.
- Collisions (resolved iteratively to a fixed point):
  - Stationary units hold their tile; movers targeting a stationary tile are rejected.
  - Multiple movers targeting the same tile: if all belong to the same team, all are rejected regardless of weight. If both teams are present, a unique highest-weight mover wins and the rest are rejected; ties at the highest weight reject all.
  - Movement cycles: an adjacent 2-unit swap between teammates succeeds. Enemy head-on swaps, non-adjacent 2-cycles, and all cycles of length 3 or more reject every unit in the cycle.
  - Paths ending in a vacated tile advance simultaneously.

## Turn Processing Order

If any seat enters with status `ERROR`, `INVALID`, or `TIMEOUT`, remaining `ACTIVE` seats are immediately marked `DONE` and the interpreter returns without advancing the world.

1. Validate: convert invalid unit actions to `["PASS"]` and normalize `build`. Undock any docked `WRASSE` whose validated action is not `PASS`, `DEPOSIT` to its docked nursery, `WITHDRAW` from its docked nursery, or `DOCK` to its docked nursery. A validated move that later bounces still undocks; an invalid action converted to `PASS` (such as `DEPOSIT` on a dormant central nursery) does not.
2. Move: resolve swaps, dashes, collisions, and arrival cooldowns simultaneously.
3. Interact: resolve validated non-move actions simultaneously in this sub-order:
   - `HARVEST`, `DROP`, and `PICKUP` (uncontested because tiles hold one unit).
   - `RESTORE`: if both teams target the same bleached tile, all are bounced without spending `BIO_CEMENT`. If only one team targets it, the lowest unit ID succeeds and extra teammates bounce without spending cargo.
   - `DOCK`: resolved before `DEPOSIT` and `Tick` so a same-turn dock immediately applies batch speedup, output-lock effects, and faster dormancy recovery on that turn. If a team has no Wrasse docked at the nursery and multiple request it, the lowest unit ID docks.
   - `DEPOSIT`: `BIO_CEMENT` at home moves directly into `build_reserve`. For raw items at each nursery: (a) each player's existing unmatched half-slot is filled first (lowest matching unit ID); (b) remaining matching `CALCIUM` and `ALGAE` requests from the same player pair into single-slot full batches; (c) if the player has no unmatched half-slot, at most one leftover request (lowest unit ID) may request a new half-slot (max 1 unmatched half-slot per player per nursery); (d) open slots are allocated one per player per round (full pairs before the half-slot); if both players want a slot and only 1 open slot remains, a full pair beats a lone half-slot, while equal ties (pair vs. pair or half vs. half) bounce both without spending cargo.
   - `WITHDRAW`: for each nursery, (a) each player takes their own locked outputs first, lowest `unlocks_in` first; (b) unlocked outputs are allocated one per player per round, and if both players want one when only 1 unlocked output remains, both bounce; (c) at a home nursery, remaining requests draw from `build_reserve`. Within a team, lower unit IDs take priority.
4. Build: execute each player's `build` queue in order. Newly spawned units do not act until the next turn.
5. Tick:
   - Decrement `unlocks_in` on existing outputs (by 0 if only the owner's Wrasse is docked, by 2 if only the rival's Wrasse is docked, or by 1 if neither or both are docked; clamped at 0); when it reaches 0, set `owner` to `None`.
   - Decrement `dormant_turns` on already-dormant central nurseries (by 2 if at least one Wrasse is docked, else 1; clamped at 0); when it reaches 0, reset `batches_left` to `centralNurseryBatchLimit`.
   - Advance slots: active slots (`turns_left > 0`) decrement `turns_left` and eject `{"owner": owner, "unlocks_in": outputClaimTurns}` at 0; half-slots (`turns_left == -1`) decrement `expires_in` and dissolve at 0. Newly started batches and half-slots tick down on the same turn they are created; newly ejected outputs keep `outputClaimTurns` until the next turn's Tick (even if a rival Wrasse is docked).
   - For each central nursery that was not already dormant this turn, subtract finished batch count from `batches_left` (clamped at 0). At 0, set `dormant_turns = centralNurseryDormantTurns` (docked Wrasse remain docked).
   - Decrement `move_cooldown` by 1 for units that did not move this turn.
   - Update `nursery_idle_turns` and fire current pulses: units that spawned, completed a `DEPOSIT`/`WITHDRAW`, are docked, are not adjacent (Chebyshev 1) to any nursery, or moved onto a different nursery's ring (including arriving from open water) reset to 0. Moving to another tile on the same nursery's 3x3 ring and failed or no-op `DEPOSIT`/`WITHDRAW` actions do not reset the counter. All other adjacent units increment by 1; upon reaching `nurseryIdleLimit`, the unit is pushed 1 tile outward `(ux + sign(ux - nx), uy + sign(uy - ny))` if in bounds, walkable, and unoccupied, or else to the nearest walkable unoccupied tile with Chebyshev distance `> 1` from the nursery ranked by `(manhattan_from_unit, chebyshev_from_nursery, euclidean_sq_from_nursery, y, x)`. If no such tile exists, the unit stays in place with `nursery_idle_turns` clamped at `nurseryIdleLimit`. Pushed units do not receive `move_cooldown`.
   - If `next_step % fragmentSpawnInterval == 0`, spawn mirrored fragment pairs deterministically from `env.info["seed"]` and `next_step`.
   - If `next_step % tideCycleTurns == 0`, invert every non-empty current direction and toggle `tide.phase`. Set `tide.turns_to_flip = tideCycleTurns - (next_step % tideCycleTurns)`.
6. Score & observe: apply restoration points, patch bonuses, and bridge bonuses; write sorted `fragments` and `stashes`; set `state[p].reward = players[p]["score"]`; if `step >= episodeSteps - 2`, set all `ACTIVE` seats to `DONE`.

## Scoring and Termination

- `+1` per restored tile.
- `+patchBonus` (default 5) when all tiles of an initial orthogonally connected bleached patch of 3 or more tiles have been restored, awarded to the player with strictly more tiles in that patch (ties receive 0; awarded at most once per patch).
- `+bridgeBonus` (default 15) each time a player merges two previously unconnected eligible nurseries (own home nursery plus all central nurseries; rival home excluded) via an orthogonal connected component of that player's blooming coral touching each nursery within Chebyshev distance 2 (adjacent to or inside the nursery's 3x3 ring). Maximum `centralNurseryCount` bonuses (4 at default).

Unspent, carried, stashed, and reserved items do not score.

With `episodeSteps` set to `N`, `env.run()` executes `max(1, N - 1)` action turns (`step` `0` through `max(0, N - 2)`) and records `max(2, N)` states (for `N = 1`, the framework still runs one step because `reset()` marks seats `ACTIVE` and checks `episodeSteps` after `step()`). At the default `episodeSteps = 500`, agents act for 499 turns (`step` `0` through `498`) across 500 recorded states. If a seat ends in `ERROR`, `INVALID`, or `TIMEOUT`, `kaggle-environments` sets its reward to `None`.

## Map Generation and Resource Spawns

Maps are generated deterministically from `seed` with 180-degree rotational symmetry (`(x, y)` mirrors to `(boardSize - 1 - x, boardSize - 1 - y)` and currents mirror to opposite directions). `seed` is read once, cleared from `configuration`, and stored on `env.info["seed"]`. Because `Environment.clone()` in `kaggle-environments` does not copy `env.info`, cloned environments fall back to seed `0` for subsequent fragment spawns unless `env.info["seed"]` is copied manually.

- Nurseries: home nurseries plus mirrored central pairs near normalized anchors `(0.66, 0.34)`, `(0.38, 0.44)`, `(0.50, 0.22)`, `(0.22, 0.50)` with `±1` jitter, keeping pairwise Chebyshev distance `>= 3` so 3x3 rings do not overlap.
- Open space: all 3x3 nursery rings stay deep water. Mirrored L-shaped corridors from `h0` to every other nursery and all current tiles are reserved from scattered patches (reef spines may cross them if all nursery rings remain connected by deep water).
- Currents (phase 0): `y_outer = max(h_off + 2, boardSize // 4)` flows `E` over `x in [h_off, boardSize - h_off)` (mirrored `W`); column `y_outer` flows `S` over `y in [y_outer + 1, boardSize - 1 - y_outer)` (mirrored `N`); for `boardSize >= 16`, `y_inner = boardSize // 2 - 2` flows `W` over `x in [h_off + 2, boardSize - h_off - 2)` (mirrored `E`). Nursery tiles and already-assigned tiles are skipped.
- Bleached coral: first, when `centralNurseryCount >= 2`, symmetric 2-wide orthogonal bleached-coral reef spines (thickened to eliminate single-tile cut vertices) link each home nursery's 5x5 perimeter to its nearest central nursery and link all central nurseries into a spanning tree (skipping any spine or thickening tile that would disconnect nursery rings over deep water). Then up to 400 attempts place mirrored, orthogonally connected patches of 3–7 tiles, stopping once total bleached tiles are at least `int(boardSize * boardSize * 0.16)` (`163` at default 32). Scattered patches do not touch existing bleached coral, their own mirror, or reserved tiles.
- Fragment spawns: using `dx = |2x - (boardSize - 1)|` and `dy = |2y - (boardSize - 1)|`, `dx < dy` (top/bottom) spawns `CALCIUM`, `dx > dy` (left/right) spawns `ALGAE`, and `dx == dy` spawns neither. Candidates must exclude 3x3 nursery rings, have `TILE_WATER` on both mirrored tiles, contain no conflicting kind, and have count `< 5` on both tiles. Sampling picks without replacement weighted by `1.0 + 3.0 * (1.0 - dist / max_dist)` from board center: 16 pairs per kind at turn 0 and 6 pairs per kind every `fragmentSpawnInterval` turns. Each spawned tile gains 2 fragments when `dist < 0.45 * max_dist`, else 1, capped at 5.

## Configuration

| Parameter | Default | Constraints | Description |
| --- | --- | --- | --- |
| `episodeSteps` | `500` | integer, `>= 1` | Episode length (`max(1, episodeSteps - 1)` action turns). |
| `actTimeout` | `1` | number, `>= 0` | Per-turn agent timeout in seconds (`remainingOverageTime` defaults to `12`). |
| `boardSize` | `32` | integer, `>= 12` | Square grid side length. |
| `startingParrotfish` | `2` | integer, `1..8` | Starting Parrotfish per player (clamped by `maxUnitsPerPlayer`). |
| `maxUnitsPerPlayer` | `12` | integer, `>= 1` | Unit cap per player. |
| `centralNurseryCount` | `4` | even integer, `0..8` | Shared central nurseries. |
| `homeNurserySlots` | `2` | integer, `>= 1` | Processing slots per home nursery. |
| `homeNurseryProcessTurns` | `6` | integer, `>= 1` | Turns per batch at home (docked: `max(1, value // 2)`). |
| `centralNurserySlots` | `3` | integer, `>= 1` | Processing slots per central nursery. |
| `centralNurseryProcessTurns` | `3` | integer, `>= 1` | Turns per batch at central (docked: `max(1, value - 1)`). |
| `centralNurseryBatchLimit` | `10` | integer, `>= 1` | Completed batches before a central nursery becomes dormant. |
| `centralNurseryDormantTurns` | `25` | integer, `>= 1` | Dormancy duration in turns (ticks by 2 per turn when any Wrasse is docked; 13 turns at default 25). |
| `recipeExpiryTurns` | `8` | integer, `>= 1` | Turns until an unmatched half-slot dissolves. |
| `outputClaimTurns` | `8` | integer, `>= 1` | Turns an ejected output stays owner-locked (frozen while only owner's Wrasse is docked; ticks by 2 per turn while only rival's is docked). |
| `nurseryIdleLimit` | `5` | integer, `>= 1` | Consecutive turns on the same nursery's 3x3 ring without deposit/withdraw before a current pulse. |
| `tideCycleTurns` | `100` | integer, `>= 1` | Turns between current reversals. |
| `fragmentSpawnInterval` | `15` | integer, `>= 1` | Turns between fragment replenishment spawns. |
| `patchBonus` | `5` | integer, `>= 0` | Majority bonus per completed initial 3+ tile bleached patch. |
| `bridgeBonus` | `15` | integer, `>= 0` | Bonus per newly merged pair of eligible nursery components. |
| `seed` | `null` | integer or `null` | RNG seed; scrubbed from `configuration` into `env.info["seed"]`. |
