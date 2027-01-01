"""Self-improving Creator Agent.

Reads the active `policy.json` (which updates automatically after each round),
extracts news-grounded `(answer, clue, topic, source)` candidates from that day's
articles, filters out invalid/leaked clues, and delegates grid construction to the
deterministic backtracking solver in `grid_builder.py`.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

from .config import MIN_WORD_LEN, VALID_TOPICS, WORD_COUNT
from .grid_builder import build_grid, normalize_answer
from .llm import LLMClient


def _clue_contains_answer(clue: str, answer: str) -> bool:
    return answer.lower() in re.sub(r"[^a-z]", "", clue.lower())


def _select_candidates_by_policy(
    candidates: List[dict],
    policy: dict,
) -> List[dict]:
    """Score and order candidates so the grid solver favors the learned policy."""
    topic_targets: Dict[str, int] = policy.get("topic_targets", {})
    pref_min = policy.get("preferred_word_length", {}).get("min", 4)
    pref_max = policy.get("preferred_word_length", {}).get("max", 8)
    target_hl_ratio = float(policy.get("headline_solvable_ratio", 0.5))

    counts = {t: 0 for t in VALID_TOPICS}
    scored = []
    for c in candidates:
        t = c["topic"]
        ans = c["answer"]
        want = topic_targets.get(t, 2)
        hl = 1.0 if c.get("headline_solvable", True) else 0.0
        len_bonus = 1.0 if pref_min <= len(ans) <= pref_max else 0.0
        hl_bonus = 1.0 - abs(hl - target_hl_ratio)
        # Prioritize underrepresented topics relative to target
        scored.append((want, len_bonus, hl_bonus, c))

    scored.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)

    ordered: List[dict] = []
    remaining = [x[3] for x in scored]
    # Round-robin pull respecting topic targets first
    for _ in range(WORD_COUNT + 4):
        progressed = False
        for t in VALID_TOPICS:
            if counts[t] >= topic_targets.get(t, 2):
                continue
            for idx, item in enumerate(remaining):
                if item["topic"] == t:
                    ordered.append(item)
                    remaining.pop(idx)
                    counts[t] += 1
                    progressed = True
                    break
        if not progressed:
            break

    # Append leftovers as backup options so the grid solver always succeeds
    ordered.extend(remaining)
    for rank, item in enumerate(ordered):
        item = dict(item)
        item["priority"] = max(0.0, 20.0 - rank)
        ordered[rank] = item
    return ordered


def extract_candidates(
    articles: List[dict],
    news_date: str,
    policy: dict,
    llm: LLMClient,
    dry_run: bool = False,
) -> List[dict]:
    """Generate candidate crossword entries strictly grounded in `articles`."""
    if dry_run:
        diff = int(policy.get("clue_difficulty", 3))
        candidates = []
        for idx, art in enumerate(articles):
            ans = normalize_answer(art.get("_mock_answer", ""))
            clue = art.get("_mock_clue", art["title"])
            # Difficulty knob subtly adjusts whether clue reveals extra context
            headline_solvable = (idx % 2 == 0) if diff >= 3 else True
            if not ans or len(ans) < MIN_WORD_LEN or _clue_contains_answer(clue, ans):
                continue
            candidates.append({
                "answer": ans,
                "clue": clue,
                "topic": art["topic"],
                "headline_solvable": headline_solvable,
                "source": {
                    "title": art["title"],
                    "url": art["url"],
                    "published_date": news_date,
                },
            })
        return candidates

    guidelines = "\n".join(f"- {g}" for g in policy.get("clue_guidelines", []))
    topic_targets = policy.get("topic_targets", {})
    diff = policy.get("clue_difficulty", 3)
    hl_ratio = policy.get("headline_solvable_ratio", 0.5)
    pref_len = policy.get("preferred_word_length", {"min": 4, "max": 8})

    article_lines = []
    for i, art in enumerate(articles[:28]):
        article_lines.append(
            f"[{i}] topic={art['topic']} | title={art['title']} | "
            f"summary={art.get('summary', '')[:450]}"
        )
    corpus = "\n".join(article_lines)

    prompt = f"""You are a news crossword creator designing an 8-word 9x9 crossword for {news_date}.

Current learned policy:
- Target topic mix (aim near these counts across 8 words): {topic_targets}
- Target clue difficulty (1=very easy, 5=hard): {diff}
- Fraction of clues solvable from the headline alone: {hl_ratio:.2f}
- Preferred answer length: {pref_len['min']} to {pref_len['max']} letters
- Difficulty guidance: at level 1-2, make clues direct and accessible; at level 4-5, make them trickier while remaining fair; at level 3, use balanced difficulty.
- Learned clue-writing guidelines:
{guidelines}

Produce 32 to 40 diverse candidate crossword entries grounded ONLY in the articles below.
Rules:
1. `answer` must be a single uppercase word A-Z only, length 3-9 letters (no spaces, hyphens, or numbers); favor 4-7 letter answers.
2. `clue` must be accurate to the article, fun to solve, and MUST NOT contain the answer letters as a substring.
3. `article_index` must match the integer index `[i]` of the source article.
4. `headline_solvable` is true if someone reading only the headline could reasonably solve it, false if it needs the article body.
5. When `headline_solvable` is true, the answer must be directly deducible from that article's headline alone using unambiguous wording; do not rely on synonym traps or body-only details.

Articles:
{corpus}

Return ONLY a JSON array of objects:
[{{"article_index": 0, "answer": "WORD", "clue": "...", "headline_solvable": true}}]
"""
    raw_items = llm.generate_json(prompt, temperature=0.5)
    candidates: List[dict] = []
    seen = set()
    for item in raw_items:
        try:
            idx = int(item["article_index"])
            art = articles[idx]
            ans = normalize_answer(str(item["answer"]))
            clue = str(item["clue"]).strip()
            if not (MIN_WORD_LEN <= len(ans) <= 9) or ans in seen:
                continue
            if not clue or _clue_contains_answer(clue, ans):
                continue
            seen.add(ans)
            candidates.append({
                "answer": ans,
                "clue": clue,
                "topic": art["topic"],
                "headline_solvable": bool(item.get("headline_solvable", True)),
                "source": {
                    "title": art["title"],
                    "url": art["url"],
                    "published_date": news_date,
                },
            })
        except (KeyError, IndexError, TypeError, ValueError):
            continue
    return candidates


def create_puzzle(
    puzzle_id: str,
    news_date: str,
    articles: List[dict],
    policy: dict,
    llm: LLMClient,
    dry_run: bool = False,
    seed: int = 42,
) -> dict:
    """Create a validated 9x9, 8-word crossword puzzle dict (without `plays`)."""
    candidates: List[dict] = []
    result = None
    ordered: List[dict] = []
    for attempt in range(4):
        candidates.extend(
            extract_candidates(articles, news_date, policy, llm, dry_run=dry_run)
        )
        ordered = _select_candidates_by_policy(candidates, policy)
        result = build_grid(
            ordered,
            target_count=WORD_COUNT,
            seed=seed + attempt,
        )
        if result is not None:
            break
    if result is None:
        raise RuntimeError(
            f"Could not place {WORD_COUNT} connected words from {len(ordered)} candidates "
            f"for {news_date} after 4 candidate-generation attempts"
        )
    grid_rows, words_out = result
    return {
        "puzzle_id": puzzle_id,
        "news_date": news_date,
        "grid": grid_rows,
        "words": words_out,
    }
