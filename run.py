"""One-command runner for the self-improving news crossword engine.

Usage:
    # Live run (uses Gemini API + Guardian/Google News RSS):
    python run.py

    # Offline smoke test (no API key or internet required):
    python run.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from check_puzzle import check as check_puzzle
from src.config import (
    ACTIVE_POLICY_PATH,
    DEFAULT_FINAL_DATES,
    DEFAULT_TRAIN_DATES,
    IMPROVEMENT_LOG_PATH,
    INITIAL_POLICY_PATH,
    POLICY_HISTORY_DIR,
    PUZZLES_DIR,
)
from src.creator import create_puzzle
from src.improver import compute_metrics, improve_policy
from src.llm import LLMClient
from src.news_fetcher import fetch_news_for_date
from src.player import play_puzzle


def _load_dotenv_if_present() -> None:
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.exists():
        return
    import os
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _save_json(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the self-improving crossword engine.")
    parser.add_argument("--dry-run", action="store_true", help="Run offline with synthetic news & simulated player.")
    parser.add_argument("--skip-final", action="store_true", help="Run only the 5 self-improvement rounds.")
    parser.add_argument(
        "--train-dates",
        nargs="+",
        default=DEFAULT_TRAIN_DATES,
        help="5 dates (YYYY-MM-DD) for the self-improvement loop.",
    )
    parser.add_argument(
        "--final-dates",
        nargs="+",
        default=DEFAULT_FINAL_DATES,
        help="3 unseen dates (YYYY-MM-DD) for final-1..final-3.",
    )
    args = parser.parse_args()

    _load_dotenv_if_present()
    llm = LLMClient(dry_run=args.dry_run)

    policy = json.loads(INITIAL_POLICY_PATH.read_text(encoding="utf-8"))
    _save_json(ACTIVE_POLICY_PATH, policy)
    _save_json(POLICY_HISTORY_DIR / "policy_v0.json", policy)

    improvement_log = []
    print(f"=== Starting 5-round self-improvement loop ({'DRY RUN' if args.dry_run else 'LIVE'}) ===")

    for i, news_date in enumerate(args.train_dates, start=1):
        puzzle_id = f"round-{i}"
        articles = fetch_news_for_date(news_date, dry_run=args.dry_run)
        if len(articles) < 8:
            print(f"[ERROR] Only found {len(articles)} articles for {news_date}; need at least 8.")
            return 1

        puzzle = create_puzzle(
            puzzle_id=puzzle_id,
            news_date=news_date,
            articles=articles,
            policy=policy,
            llm=llm,
            dry_run=args.dry_run,
            seed=100 + i,
        )
        puzzle["plays"] = play_puzzle(
            puzzle=puzzle,
            articles=articles,
            llm=llm,
            dry_run=args.dry_run,
            policy_difficulty=int(policy.get("clue_difficulty", 3)),
        )

        errs = check_puzzle(puzzle)
        if errs:
            print(f"[FAIL] {puzzle_id} failed check_puzzle.py: {errs}")
            return 1

        out_path = PUZZLES_DIR / f"{puzzle_id}.json"
        _save_json(out_path, puzzle)

        metrics = compute_metrics(puzzle)
        new_policy, changes = improve_policy(
            current_policy=policy,
            puzzle=puzzle,
            metrics=metrics,
            llm=llm,
            round_num=i,
            dry_run=args.dry_run,
        )

        entry = {
            "round": i,
            "puzzle_id": puzzle_id,
            "news_date": news_date,
            "policy_version_used": policy["version"],
            "clue_difficulty_used": policy["clue_difficulty"],
            "topic_targets_used": policy["topic_targets"],
            "scores": metrics["persona_scores"],
            "gave_up": metrics["gave_up"],
            "avg_solved": metrics["avg_solved"],
            "target_error": metrics["target_error"],
            "personas_in_target_band": metrics["personas_in_target_band"],
            "topic_solve_rates": metrics["topic_solve_rates"],
            "changes_for_next_round": changes,
            "next_policy_version": new_policy["version"],
        }
        improvement_log.append(entry)
        _save_json(IMPROVEMENT_LOG_PATH, improvement_log)

        policy = new_policy
        _save_json(ACTIVE_POLICY_PATH, policy)
        _save_json(POLICY_HISTORY_DIR / f"policy_v{policy['version']}.json", policy)

        s = metrics["persona_scores"]
        print(
            f"Round {i} ({news_date}) | "
            f"sports={s['sports_fan']}/8 ent={s['entertainment_fan']}/8 ca={s['current_affairs_fan']}/8 | "
            f"err={metrics['target_error']} | PASS check_puzzle.py"
        )
        for ch in changes:
            print(f"   -> {ch}")

    if not args.skip_final:
        print("\n=== Running final creator on 3 unseen days ===")
        final_entries = []
        for idx, news_date in enumerate(args.final_dates, start=1):
            puzzle_id = f"final-{idx}"
            articles = fetch_news_for_date(news_date, dry_run=args.dry_run)
            if len(articles) < 8:
                print(f"[ERROR] Only found {len(articles)} articles for {news_date}.")
                return 1

            puzzle = create_puzzle(
                puzzle_id=puzzle_id,
                news_date=news_date,
                articles=articles,
                policy=policy,
                llm=llm,
                dry_run=args.dry_run,
                seed=900 + idx,
            )
            puzzle["plays"] = play_puzzle(
                puzzle=puzzle,
                articles=articles,
                llm=llm,
                dry_run=args.dry_run,
                policy_difficulty=int(policy.get("clue_difficulty", 3)),
            )
            errs = check_puzzle(puzzle)
            if errs:
                print(f"[FAIL] {puzzle_id} failed check_puzzle.py: {errs}")
                return 1

            out_path = PUZZLES_DIR / f"{puzzle_id}.json"
            _save_json(out_path, puzzle)

            metrics = compute_metrics(puzzle)
            final_entries.append({
                "puzzle_id": puzzle_id,
                "news_date": news_date,
                "policy_version_used": policy["version"],
                "scores": metrics["persona_scores"],
                "gave_up": metrics["gave_up"],
                "target_error": metrics["target_error"],
                "personas_in_target_band": metrics["personas_in_target_band"],
            })
            s = metrics["persona_scores"]
            print(
                f"{puzzle_id} ({news_date}) | "
                f"sports={s['sports_fan']}/8 ent={s['entertainment_fan']}/8 ca={s['current_affairs_fan']}/8 | "
                f"err={metrics['target_error']} | PASS check_puzzle.py"
            )

        _save_json(IMPROVEMENT_LOG_PATH.parent / "final_run_summary.json", final_entries)

    print(f"\nDone! Outputs written to {PUZZLES_DIR} and {IMPROVEMENT_LOG_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
