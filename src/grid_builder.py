"""Deterministic 9x9, 8-word connected crossword grid builder.

Strictly guarantees every constraint verified by check_puzzle.py:
- 9x9 grid of A-Z and '#'
- Exactly 8 unique words (length >= 3)
- 4-directionally connected component
- Zero accidental 2+ letter runs or parallel adjacencies
- Exact standard crossword numbering (1A, 1D, ...)
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .config import GRID_SIZE, MIN_WORD_LEN, WORD_COUNT


@dataclass(frozen=True)
class PlacedWord:
    answer: str
    direction: str  # "across" or "down"
    row: int        # 0-indexed internally
    col: int        # 0-indexed internally
    meta: dict      # original candidate metadata (clue, topic, source, etc.)


def normalize_answer(raw: str) -> str:
    """Keep uppercase ASCII letters A-Z only."""
    return re.sub(r"[^A-Z]", "", raw.upper())


def _in_bounds(r: int, c: int, size: int = GRID_SIZE) -> bool:
    return 0 <= r < size and 0 <= c < size


def _can_place(
    grid: List[List[str]],
    word: str,
    r: int,
    c: int,
    direction: str,
    require_intersection: bool,
) -> Optional[int]:
    """Return intersection count if word can be placed legally, else None.

    Enforces no accidental touching:
    - Cell immediately before start and after end must be '#' (or OOB).
    - Non-intersecting cells must have '#' on both perpendicular neighbors.
    - Intersecting cells must match the existing letter.
    """
    dr, dc = (0, 1) if direction == "across" else (1, 0)
    pr, pc = (1, 0) if direction == "across" else (0, 1)
    n = len(word)

    # Check word fits in grid
    end_r = r + dr * (n - 1)
    end_c = c + dc * (n - 1)
    if not (_in_bounds(r, c) and _in_bounds(end_r, end_c)):
        return None

    # Check endcaps are clear
    br, bc = r - dr, c - dc
    ar, ac = r + dr * n, c + dc * n
    if _in_bounds(br, bc) and grid[br][bc] != "#":
        return None
    if _in_bounds(ar, ac) and grid[ar][ac] != "#":
        return None

    intersections = 0
    for i, ch in enumerate(word):
        rr, cc = r + dr * i, c + dc * i
        cur = grid[rr][cc]
        if cur != "#":
            if cur != ch:
                return None
            intersections += 1
        else:
            # Perpendicular neighbors must be empty to prevent accidental 2+ letter runs
            for sign in (-1, 1):
                nr, nc = rr + sign * pr, cc + sign * pc
                if _in_bounds(nr, nc) and grid[nr][nc] != "#":
                    return None

    if require_intersection and intersections == 0:
        return None
    return intersections


def _place(grid: List[List[str]], word: str, r: int, c: int, direction: str) -> List[Tuple[int, int]]:
    dr, dc = (0, 1) if direction == "across" else (1, 0)
    changed = []
    for i, ch in enumerate(word):
        rr, cc = r + dr * i, c + dc * i
        if grid[rr][cc] == "#":
            grid[rr][cc] = ch
            changed.append((rr, cc))
    return changed


def _undo(grid: List[List[str]], changed: List[Tuple[int, int]]) -> None:
    for rr, cc in changed:
        grid[rr][cc] = "#"


def _is_connected(grid: List[List[str]]) -> bool:
    cells = {(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE) if grid[r][c] != "#"}
    if not cells:
        return False
    seen = set()
    stack = [next(iter(cells))]
    while stack:
        r, c = stack.pop()
        if (r, c) in seen or (r, c) not in cells:
            continue
        seen.add((r, c))
        stack.extend([(r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)])
    return seen == cells


def _extract_runs(grid: List[str]) -> Dict[str, Tuple[str, int, int, str]]:
    """Identical numbering logic to check_puzzle.py."""
    at = lambda r, c: grid[r][c] if 0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE else "#"
    runs: Dict[str, Tuple[str, int, int, str]] = {}
    n = 0
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            if at(r, c) == "#":
                continue
            starts = []
            for d, dr, dc in (("across", 0, 1), ("down", 1, 0)):
                if at(r - dr, c - dc) == "#" and at(r + dr, c + dc) != "#":
                    w, y, x = "", r, c
                    while at(y, x) != "#":
                        w += at(y, x)
                        y += dr
                        x += dc
                    starts.append((d, w))
            if starts:
                n += 1
                for d, w in starts:
                    runs[f"{n}{d[0].upper()}"] = (d, r + 1, c + 1, w)
    return runs


def _format_solution(
    grid: List[List[str]],
    placed: List[PlacedWord],
) -> Optional[Tuple[List[str], List[dict]]]:
    grid_rows = ["".join(row) for row in grid]
    runs = _extract_runs(grid_rows)
    if len(runs) != WORD_COUNT:
        return None
    if not _is_connected(grid):
        return None

    meta_by_answer = {pw.answer: pw.meta for pw in placed}
    words_out: List[dict] = []
    for wid, (direction, row1, col1, answer) in runs.items():
        meta = meta_by_answer.get(answer)
        if meta is None:
            return None
        words_out.append({
            "id": wid,
            "direction": direction,
            "row": row1,
            "col": col1,
            "answer": answer,
            "clue": meta["clue"],
            "topic": meta["topic"],
            "source": meta["source"],
        })
    return grid_rows, words_out


def build_grid(
    candidates: List[dict],
    target_count: int = WORD_COUNT,
    max_restarts: int = 80,
    max_steps_per_restart: int = 4000,
    seed: int = 42,
) -> Optional[Tuple[List[str], List[dict]]]:
    """Build a valid 9x9 grid containing exactly `target_count` connected words.

    Each item in `candidates` must have keys:
      answer (str), clue (str), topic (str), source (dict)

    Returns (grid_rows, formatted_words) or None if no valid layout was found.
    """
    rng = random.Random(seed)

    # Deduplicate and filter valid answers
    unique: List[dict] = []
    seen_answers = set()
    for c in candidates:
        ans = normalize_answer(c["answer"])
        if MIN_WORD_LEN <= len(ans) <= GRID_SIZE and ans not in seen_answers:
            seen_answers.add(ans)
            item = dict(c)
            item["answer"] = ans
            unique.append(item)

    if len(unique) < target_count:
        return None

    # Sort pool slightly toward good length & vowel density while keeping caller priority
    common = set("AEIOURSTLN")

    def score_word(item: dict) -> float:
        ans = item["answer"]
        overlap = sum(1 for ch in ans if ch in common)
        priority = item.get("priority", 0.0)
        return priority * 2.0 + overlap + 0.3 * len(ans)

    anchor_order = sorted(unique, key=score_word, reverse=True)

    for restart in range(max_restarts):
        pool = list(unique)
        if restart == 0:
            pool.sort(key=score_word, reverse=True)
        else:
            # Weighted shuffle to explore diverse valid subsets/layouts
            pool.sort(key=lambda x: score_word(x) + rng.uniform(-3.0, 3.0), reverse=True)

        # Cycle through anchors so restarts explore different words as well as layouts.
        first = anchor_order[restart % len(anchor_order)]
        pool.remove(first)
        rest = pool
        grid = [["#" for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]
        placed: List[PlacedWord] = []

        first_dir = "across" if restart % 2 == 0 else "down"
        ans0 = first["answer"]
        if first_dir == "across":
            positions = [
                (r, c)
                for r in range(GRID_SIZE)
                for c in range(GRID_SIZE - len(ans0) + 1)
            ]
        else:
            positions = [
                (r, c)
                for r in range(GRID_SIZE - len(ans0) + 1)
                for c in range(GRID_SIZE)
            ]
        positions.sort(
            key=lambda pos: (
                abs(pos[0] - GRID_SIZE // 2) + abs(pos[1] - GRID_SIZE // 2),
                pos[0],
                pos[1],
            )
        )
        r0, c0 = positions[restart % len(positions)]

        _place(grid, ans0, r0, c0, first_dir)
        placed.append(PlacedWord(ans0, first_dir, r0, c0, first))

        steps = 0

        def backtrack(remaining: List[dict]) -> bool:
            nonlocal steps
            steps += 1
            if steps > max_steps_per_restart:
                return False
            if len(placed) == target_count:
                return True

            # Try candidate words that intersect existing letters
            best_moves: List[Tuple[int, int, dict, int, int, str]] = []
            # Map existing letters to coordinates for fast intersection search
            letter_positions: Dict[str, List[Tuple[int, int]]] = {}
            for r in range(GRID_SIZE):
                for c in range(GRID_SIZE):
                    ch = grid[r][c]
                    if ch != "#":
                        letter_positions.setdefault(ch, []).append((r, c))

            for idx, cand in enumerate(remaining[:30]):
                ans = cand["answer"]
                cand_moves = set()
                for i, ch in enumerate(ans):
                    for lr, lc in letter_positions.get(ch, ()):
                        for direction in ("across", "down"):
                            sr = lr if direction == "across" else lr - i
                            sc = lc - i if direction == "across" else lc
                            if (sr, sc, direction) in cand_moves:
                                continue
                            cand_moves.add((sr, sc, direction))
                            inter = _can_place(grid, ans, sr, sc, direction, require_intersection=True)
                            if inter is not None:
                                best_moves.append((inter, idx, cand, sr, sc, direction))

            if not best_moves:
                return False

            # Prefer placements with more intersections, slight randomness on restarts
            if restart == 0:
                best_moves.sort(key=lambda m: (m[0], m[2].get("priority", 0.0)), reverse=True)
            else:
                best_moves.sort(
                    key=lambda m: (m[0] + rng.uniform(0.0, 0.8), m[2].get("priority", 0.0)),
                    reverse=True,
                )

            # Cap branching factor for speed
            for _, idx, cand, sr, sc, direction in best_moves[:18]:
                changed = _place(grid, cand["answer"], sr, sc, direction)
                placed.append(PlacedWord(cand["answer"], direction, sr, sc, cand))
                next_rem = remaining[:idx] + remaining[idx + 1 :]
                if backtrack(next_rem):
                    return True
                placed.pop()
                _undo(grid, changed)
            return False

        if backtrack(rest):
            formatted = _format_solution(grid, placed)
            if formatted is not None:
                return formatted

    return None
