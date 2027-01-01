"""Stateless 3-persona Player Agent.

Strict invariants from the assignment brief:
- No memory between puzzles
- Never changes across rounds
- Never sees ground-truth answers
- For topics inside the persona's interest set: receives full article text.
- For all other topics: receives headline ONLY.
- Stops immediately when consecutive misses reach the persona's miss limit
  (sports_fan: 3, entertainment_fan: 4, current_affairs_fan: 6).
"""
from __future__ import annotations

import hashlib
from typing import Dict, List, Set, Tuple

from .config import GRID_SIZE, PERSONAS
from .grid_builder import normalize_answer
from .llm import LLMClient


def _word_cells(word: dict) -> List[Tuple[int, int]]:
    dr, dc = (0, 1) if word["direction"] == "across" else (1, 0)
    r0, c0 = word["row"] - 1, word["col"] - 1
    return [(r0 + dr * i, c0 + dc * i) for i in range(len(word["answer"]))]


def _pattern_for_word(word: dict, filled_cells: Dict[Tuple[int, int], str]) -> str:
    return "".join(filled_cells.get(cell, "_") for cell in _word_cells(word))


def _build_persona_reading_pack(
    persona_name: str,
    articles: List[dict],
) -> str:
    """Give full articles for the persona's topic, headlines only for everything else."""
    full_topics: Set[str] = PERSONAS[persona_name]["full_article_topics"]
    lines = []
    for art in articles:
        if art["topic"] in full_topics:
            lines.append(f"[{art['topic']} - FULL] {art['title']} :: {art.get('summary', '')[:600]}")
        else:
            lines.append(f"[{art['topic']} - HEADLINE ONLY] {art['title']}")
    return "\n".join(lines)


def _choose_attempt_order(words: List[dict], persona_name: str) -> List[dict]:
    """Like a human fan, start with clues inside their comfort zone first."""
    full_topics = PERSONAS[persona_name]["full_article_topics"]
    return sorted(words, key=lambda w: (0 if w["topic"] in full_topics else 1, w["id"]))


def _dry_run_guess(
    persona_name: str,
    word: dict,
    policy_difficulty: int,
    crossing_ratio: float,
) -> str:
    """Deterministic offline player simulation for smoke-testing the loop."""
    full_topics = PERSONAS[persona_name]["full_article_topics"]
    in_domain = word["topic"] in full_topics
    # Stable pseudo-random roll in [0, 1)
    h = hashlib.sha256(f"{persona_name}:{word['id']}:{word['answer']}".encode()).hexdigest()
    roll = int(h[:8], 16) / float(0xFFFFFFFF)

    # Higher difficulty reduces solve probability; crossing letters help
    if in_domain:
        p_solve = 0.92 - 0.08 * (policy_difficulty - 1) + 0.12 * crossing_ratio
    else:
        p_solve = 0.72 - 0.13 * (policy_difficulty - 1) + 0.18 * crossing_ratio

    p_solve = max(0.05, min(0.98, p_solve))
    return word["answer"] if roll < p_solve else ""


def _llm_guess(
    persona_name: str,
    word: dict,
    pattern: str,
    reading_pack: str,
    llm: LLMClient,
) -> str:
    """Ask the frozen LLM persona to solve a single clue without seeing the answer."""
    info = PERSONAS[persona_name]
    prompt = f"""You are playing a news crossword as persona `{persona_name}`.
Profile: {info['description']}
You must ONLY use your reading material below and the clue pattern. Verify the exact letter count against the pattern before guessing, and ensure the guess matches every revealed letter. Never invent random words if you don't know; return empty string "" to pass.

Reading material:
{reading_pack}

Clue ({word['id']}, {word['direction']}, length {len(word['answer'])}, topic={word['topic']}):
"{word['clue']}"
Current letter pattern (from solved crossings): {pattern}

Return ONLY JSON: {{"reasoning": "short check of reading pack evidence and exact letter count", "guess": "WORD_OR_EMPTY"}}"""
    try:
        res = llm.generate_json(prompt, temperature=0.1)
        raw = str(res.get("guess", "")).strip()
        guess = normalize_answer(raw)
        return guess if len(guess) == len(word["answer"]) else ""
    except Exception:
        return ""


def play_puzzle(
    puzzle: dict,
    articles: List[dict],
    llm: LLMClient,
    dry_run: bool = False,
    policy_difficulty: int = 3,
) -> List[dict]:
    """Run all three personas on `puzzle` and return the `plays` list."""
    plays: List[dict] = []
    words = puzzle["words"]

    for persona_name, info in PERSONAS.items():
        miss_limit = info["miss_limit"]
        reading_pack = _build_persona_reading_pack(persona_name, articles)
        order = _choose_attempt_order(words, persona_name)

        filled_cells: Dict[Tuple[int, int], str] = {}
        attempts: List[dict] = []
        streak = 0
        solved_count = 0

        for w in order:
            if streak >= miss_limit:
                break
            pattern = _pattern_for_word(w, filled_cells)
            crossing_ratio = (len(pattern) - pattern.count("_")) / max(1, len(pattern))

            if dry_run:
                guess = _dry_run_guess(persona_name, w, policy_difficulty, crossing_ratio)
            else:
                guess = _llm_guess(persona_name, w, pattern, reading_pack, llm)

            attempts.append({"word": w["id"], "guess": guess})
            if guess == w["answer"]:
                solved_count += 1
                streak = 0
                for cell, ch in zip(_word_cells(w), w["answer"]):
                    filled_cells[cell] = ch
            else:
                streak += 1

        plays.append({
            "persona": persona_name,
            "attempts": attempts,
            "gave_up": streak >= miss_limit,
            "words_solved": solved_count,
        })
    return plays
