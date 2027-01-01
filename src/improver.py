"""Autonomous self-improvement Critic.

After each round, reads how each persona played (solved counts, give-ups, and
per-topic solve rates—without modifying any code or prompts by hand) and updates
`policy.json` for the next round.
"""
from __future__ import annotations

import json
from copy import deepcopy
from typing import Dict, List, Tuple

from .config import TARGET_MAX, TARGET_MIN, VALID_TOPICS, WORD_COUNT
from .llm import LLMClient


def compute_metrics(puzzle: dict) -> dict:
    """Summarize how close all three personas landed to the [5, 6] target band."""
    words_by_id = {w["id"]: w for w in puzzle["words"]}
    persona_scores = {}
    gave_up = {}
    total_error = 0
    in_band = 0

    topic_attempts: Dict[str, int] = {t: 0 for t in VALID_TOPICS}
    topic_solved: Dict[str, int] = {t: 0 for t in VALID_TOPICS}

    for p in puzzle["plays"]:
        who = p["persona"]
        solved = int(p["words_solved"])
        persona_scores[who] = solved
        gave_up[who] = bool(p["gave_up"])
        if solved < TARGET_MIN:
            total_error += TARGET_MIN - solved
        elif solved > TARGET_MAX:
            total_error += solved - TARGET_MAX
        else:
            in_band += 1

        for a in p["attempts"]:
            w = words_by_id.get(a["word"])
            if not w:
                continue
            t = w["topic"]
            topic_attempts[t] += 1
            if a["guess"] == w["answer"]:
                topic_solved[t] += 1

    topic_rates = {
        t: (round(topic_solved[t] / topic_attempts[t], 2) if topic_attempts[t] else None)
        for t in VALID_TOPICS
    }

    return {
        "persona_scores": persona_scores,
        "gave_up": gave_up,
        "avg_solved": round(sum(persona_scores.values()) / max(1, len(persona_scores)), 2),
        "target_error": total_error,
        "personas_in_target_band": in_band,
        "topic_solve_rates": topic_rates,
    }


def _clamp_policy(policy: dict, prev_version: int) -> dict:
    """Keep critic updates strictly within valid puzzle constraints."""
    out = deepcopy(policy)
    out["version"] = prev_version + 1
    out["clue_difficulty"] = max(1, min(5, int(out.get("clue_difficulty", 3))))
    out["headline_solvable_ratio"] = max(0.0, min(1.0, float(out.get("headline_solvable_ratio", 0.5))))

    # Normalize topic targets to sum to exactly WORD_COUNT (8)
    raw_targets = out.get("topic_targets", {})
    cleaned = {t: max(1, min(4, int(raw_targets.get(t, 2)))) for t in VALID_TOPICS}
    while sum(cleaned.values()) > WORD_COUNT:
        k = max(cleaned, key=lambda x: cleaned[x])
        cleaned[k] -= 1
    while sum(cleaned.values()) < WORD_COUNT:
        k = min(cleaned, key=lambda x: cleaned[x])
        cleaned[k] += 1
    out["topic_targets"] = cleaned

    pl = out.get("preferred_word_length", {})
    pmin = max(3, min(6, int(pl.get("min", 4))))
    pmax = max(pmin + 1, min(9, int(pl.get("max", 8))))
    out["preferred_word_length"] = {"min": pmin, "max": pmax}

    guidelines = [str(g).strip() for g in out.get("clue_guidelines", []) if str(g).strip()]
    out["clue_guidelines"] = guidelines[:8]
    return out


def improve_policy(
    current_policy: dict,
    puzzle: dict,
    metrics: dict,
    llm: LLMClient,
    round_num: int,
    dry_run: bool = False,
) -> Tuple[dict, List[str]]:
    """Return `(new_policy, changes_summary)` after inspecting one round's plays."""
    changes: List[str] = []
    if dry_run:
        new_pol = deepcopy(current_policy)
        avg = metrics["avg_solved"]
        diff = int(new_pol.get("clue_difficulty", 3))
        hl_ratio = float(new_pol.get("headline_solvable_ratio", 0.5))

        if avg < TARGET_MIN:
            new_pol["clue_difficulty"] = max(1, diff - 1)
            new_pol["headline_solvable_ratio"] = round(min(1.0, hl_ratio + 0.15), 2)
            changes.append(
                f"Average solved ({avg}) below target 5-6: lowered clue_difficulty {diff}->{new_pol['clue_difficulty']} "
                f"and raised headline_solvable_ratio to {new_pol['headline_solvable_ratio']}."
            )
            new_pol.setdefault("clue_guidelines", []).append(
                f"Round {round_num} learning: add clearer headline-level context so non-fans don't stall."
            )
        elif avg > TARGET_MAX:
            new_pol["clue_difficulty"] = min(5, diff + 1)
            new_pol["headline_solvable_ratio"] = round(max(0.0, hl_ratio - 0.15), 2)
            changes.append(
                f"Average solved ({avg}) above target 5-6: raised clue_difficulty {diff}->{new_pol['clue_difficulty']} "
                f"and lowered headline_solvable_ratio to {new_pol['headline_solvable_ratio']}."
            )
            new_pol.setdefault("clue_guidelines", []).append(
                f"Round {round_num} learning: use tighter, less obvious phrasing to avoid 7-8/8 sweeps."
            )
        else:
            changes.append(
                f"Average solved ({avg}) landed in target band 5-6: kept clue_difficulty={diff} steady."
            )

        # Nudge topic mix slightly if one persona lagged behind
        scores = metrics["persona_scores"]
        if scores.get("sports_fan", 5) < TARGET_MIN:
            new_pol["topic_targets"]["sports"] = min(4, new_pol["topic_targets"]["sports"] + 1)
            changes.append("Boosted sports target slightly to help sports_fan avoid 3-miss quit.")
        elif scores.get("entertainment_fan", 5) < TARGET_MIN:
            new_pol["topic_targets"]["entertainment"] = min(4, new_pol["topic_targets"]["entertainment"] + 1)
            changes.append("Boosted entertainment target slightly for entertainment_fan.")

        new_pol = _clamp_policy(new_pol, current_policy.get("version", 0))
        new_pol["notes"] = "; ".join(changes)
        return new_pol, changes

    attempts_by_persona = {
        play["persona"]: {attempt["word"]: attempt["guess"] for attempt in play["attempts"]}
        for play in puzzle["plays"]
    }
    word_breakdown = []
    for word in puzzle["words"]:
        persona_guesses = {}
        for play in puzzle["plays"]:
            guess = attempts_by_persona[play["persona"]].get(word["id"])
            persona_guesses[play["persona"]] = {
                "guess": guess if guess is not None else "NOT_ATTEMPTED",
                "matched": guess == word["answer"] if guess is not None else None,
            }
        word_breakdown.append({
            "id": word["id"],
            "topic": word["topic"],
            "answer": word["answer"],
            "clue": word["clue"],
            "personas": persona_guesses,
        })

    prompt = f"""You are the self-improvement critic for a news crossword creator agent.
Goal: EVERY persona (`sports_fan`, `entertainment_fan`, `current_affairs_fan`) solves 5 or 6 out of 8 words.
- Below 5 = too hard (risk of giving up early; sports_fan quits after 3 consecutive misses!)
- Above 6 = too easy

Current policy (version {current_policy.get('version', 0)}):
{current_policy}

Round {round_num} results:
- Persona scores: {metrics['persona_scores']}
- Gave up: {metrics['gave_up']}
- Target error (0 is perfect): {metrics['target_error']}
- Topic solve rates: {metrics['topic_solve_rates']}
- Per-word evidence (each persona has a guess and match status; NOT_ATTEMPTED means they quit before reaching it):
{json.dumps(word_breakdown, ensure_ascii=False, separators=(",", ":"))}

Use the per-word evidence to identify concrete answer, clue, topic, or difficulty patterns behind misses and solves. Propose targeted updates to the creator's policy so round {round_num + 1} lands closer to 5-6 solved per persona.

Return ONLY JSON:
{{
  "diagnosis": "short explanation of what went wrong or right",
  "changes": ["bullet 1", "bullet 2"],
  "updated_policy": {{
    "topic_targets": {{"sports": 2, "entertainment": 2, "current_affairs": 2, "other": 2}},
    "clue_difficulty": 3,
    "headline_solvable_ratio": 0.5,
    "preferred_word_length": {{"min": 4, "max": 8}},
    "clue_guidelines": ["..."]
  }}
}}"""
    resp = llm.generate_json(prompt, temperature=0.3)
    updated = _clamp_policy(resp.get("updated_policy", current_policy), current_policy.get("version", 0))
    changes = [str(c) for c in resp.get("changes", [])] or [str(resp.get("diagnosis", "Updated policy."))]
    updated["notes"] = str(resp.get("diagnosis", "; ".join(changes)))
    return updated, changes
