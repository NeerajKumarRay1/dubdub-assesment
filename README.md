# Self-Improving News Crossword Engine

Submission for **dubdub — AI Engineer (Intern - Content Engine)**.

Turns one day's news into a validated **9×9, 8-word connected crossword**, plays it with **3 stateless personas**, and **automatically improves its own `policy.json`** across 5 rounds with zero manual edits between rounds.

## Architecture

1. **News Fetcher (`src/news_fetcher.py`)**
   - Pulls real dated articles via The Guardian Open Platform API and Google News RSS fallback, cached per `YYYY-MM-DD` in `data/news_cache/`.
2. **Creator Agent (`src/creator.py` + `src/grid_builder.py`)**
   - Reads the active `output/policy.json` (topic targets, clue difficulty 1–5, headline-solvable ratio, preferred word length, and learned clue guidelines).
   - Uses Gemini (`google-genai`) to extract grounded `(answer, clue, topic, source)` candidates and filters out any clue containing the answer.
   - Delegates layout to a **deterministic backtracking grid solver** (`src/grid_builder.py`) that guarantees:
     - exact 9×9 grid (`A–Z` and `#`)
     - exact 8 unique connected words (min 3 letters)
     - zero accidental 2+ letter parallel adjacencies
     - exact crossword numbering matching `check_puzzle.py`
3. **Stateless 3-Persona Player Agent (`src/player.py`)**
   - Frozen across all rounds, zero memory between puzzles, never sees ground-truth answers.
   - `sports_fan`: full sports articles, headlines only for everything else, quits after **3** misses in a row.
   - `entertainment_fan`: full entertainment articles, headlines only for everything else, quits after **4** misses in a row.
   - `current_affairs_fan`: full current affairs articles, headlines only for everything else, quits after **6** misses in a row.
   - Passes revealed crossing letters from already-solved words into subsequent clues.
4. **Autonomous Self-Improvement Critic (`src/improver.py`)**
   - Reads only play metrics (`words_solved`, `gave_up`, `topic_solve_rates`, distance from `[5, 6]`).
   - Updates `output/policy.json` automatically, snapshots each version in `output/policy_history/`, and logs every round in `output/improvement_log.json`.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # Add your GEMINI_API_KEY
```

### Offline Smoke Test (no API key or internet required)
```bash
python run.py --dry-run
```

### Live Run (5 learning rounds + 3 unseen final puzzles)
```bash
python run.py
```

Validate the final 3 puzzles explicitly:
```bash
python check_puzzle.py output/puzzles/final-1.json output/puzzles/final-2.json output/puzzles/final-3.json
```

## Outputs
- `output/puzzles/round-1.json` … `round-5.json` (learning loop puzzles)
- `output/puzzles/final-1.json` … `final-3.json` (unseen final run puzzles to submit)
- `output/improvement_log.json` (auto-generated round-by-round scores and policy changes)
- `output/policy_history/policy_v*.json` (versioned rulebook snapshots)
