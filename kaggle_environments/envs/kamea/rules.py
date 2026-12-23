"""Kamea 7×7. White is seat 0. Squares run from a7 to g1."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

TILES = "".join(("bryyrbb", "ryyrbyb", "yyrbrbr", "yrbpbry", "rbrbryy", "bybryyr", "bbryyrb"))
SQUARES = [f"{file}{rank}" for rank in range(7, 0, -1) for file in "abcdefg"]
PIECES = ("W", "B")
GOALS = (range(7), range(42, 49))
STRAIGHT = ((1, 0), (-1, 0), (0, 1), (0, -1))
DIAGONAL = ((1, 1), (-1, -1), (1, -1), (-1, 1))
LEAP = ((1, 2), (1, -2), (-1, 2), (-1, -2), (2, 1), (2, -1), (-2, 1), (-2, -1))
DIRECTIONS = {"r": STRAIGHT, "b": DIAGONAL, "p": STRAIGHT + DIAGONAL, "y": LEAP}
PLY_LIMIT = 120
INITIAL = "B" * 7 + "." * 35 + "W" * 7
RULES = """Kamea. White (W) starts on rank 1 and moves first. Black (B) starts on rank 7. Each cell
shows a piece or . for empty, then its permanent tile. Move one piece using its starting
tile. Red r slides horizontally or vertically, blue b diagonally, prism p either way.
Slide 1–3 squares without jumping. Gold y jumps two squares along one axis and one along
the other, like a chess knight. Land on an empty cell or capture by landing on an enemy.
In Last Stand, while you have exactly two pieces against three or more, both move as
prisms. Printed colors still count for victory. Win by occupying two different tile
colors on the enemy starting rank through one opponent reply. An unbreakable formation
wins immediately. You also win by leaving the opponent with one piece or no legal move.
Draw on the third occurrence of a position with the same side to move or after 120
individual moves."""


@dataclass(frozen=True)
class KameaState:
    """A position includes the side to move and counts for threefold repetition."""

    board: str = INITIAL
    current_player: int = 0
    ply: int = 0
    repetitions: dict[str, int] = field(default_factory=lambda: {"0" + INITIAL: 1})
    winner: int | None = None
    reason: str | None = None


def _last_stand(board: str, player: int) -> bool:
    return board.count(PIECES[player]) == 2 and board.count(PIECES[1 - player]) > 2


def _formation(board: str, player: int) -> bool:
    colors = {TILES[i] for i in GOALS[player] if board[i] == PIECES[player]}
    return len(colors) >= 2


def _moves(board: str, player: int) -> dict[str, tuple[int, int]]:
    """Map the same coordinate strings used in prompts to source and target indices."""
    moves = {}
    prism = _last_stand(board, player)
    for start, piece in enumerate(board):
        if piece != PIECES[player]:
            continue
        row, col = divmod(start, 7)
        tile = "p" if prism else TILES[start]
        reach = 1 if tile == "y" else 3
        for dr, dc in DIRECTIONS[tile]:
            for distance in range(1, reach + 1):
                r, c = row + dr * distance, col + dc * distance
                if not (0 <= r < 7 and 0 <= c < 7):
                    break
                end = 7 * r + c
                if board[end] == piece:
                    break
                moves[f"{SQUARES[start]}-{SQUARES[end]}"] = (start, end)
                if board[end] != ".":
                    break
    return moves


def _move_piece(board: str, start: int, end: int) -> str:
    pieces = list(board)
    pieces[start], pieces[end] = ".", pieces[start]
    return "".join(pieces)


def _result(state: KameaState) -> tuple[int | None, str | None]:
    """Adjudicate after a move, in the same order as the Kamea arena."""
    board, turn = state.board, state.current_player
    mover = 1 - turn
    if board.count(PIECES[turn]) <= 1:
        return mover, "capture"
    # If the player to move still has two colors, they survived the reply.
    if _formation(board, turn):
        return turn, "territory"
    replies = _moves(board, turn)
    if not replies:
        return mover, "stalemate"
    if state.repetitions[f"{turn}{board}"] >= 3:
        return None, "repetition"
    if _formation(board, mover):
        # Only a capture can break a formation. A quiet reply always loses.
        captures = ((a, b) for a, b in replies.values() if board[b] != ".")
        if all(_formation(_move_piece(board, a, b), mover) for a, b in captures):
            return mover, "territory"
    if state.ply >= PLY_LIMIT:
        return None, "move limit"
    return None, None


def _render(board: str) -> str:
    rows = ["  a  b  c  d  e  f  g"]
    for row in range(7):
        cells = [board[i] + TILES[i] for i in range(7 * row, 7 * row + 7)]
        rows.append(f"{7 - row} " + " ".join(cells))
    return "\n".join(rows)


def legal_moves(state: KameaState) -> list[str]:
    if state.reason is not None:
        return []
    return list(_moves(state.board, state.current_player))


def play(state: KameaState, move: str) -> KameaState:
    """Advance one ply without modifying the prior position or its repetition counts."""
    turn = state.current_player
    if state.reason is not None:
        raise ValueError("Game over")
    moves = _moves(state.board, turn)
    if not isinstance(move, str) or move not in moves:
        raise ValueError("Choose a legal move such as a1-d4")
    board = _move_piece(state.board, *moves[move])
    key = f"{1 - turn}{board}"
    counts = state.repetitions.copy()
    counts[key] = counts.get(key, 0) + 1
    after = KameaState(board, 1 - turn, state.ply + 1, counts)
    winner, reason = _result(after)
    return replace(after, winner=winner, reason=reason)
