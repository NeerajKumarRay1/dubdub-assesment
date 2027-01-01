"""Shared configuration and constants for the crossword engine."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
NEWS_CACHE_DIR = DATA_DIR / "news_cache"
OUTPUT_DIR = BASE_DIR / "output"
PUZZLES_DIR = OUTPUT_DIR / "puzzles"
POLICY_HISTORY_DIR = OUTPUT_DIR / "policy_history"
INITIAL_POLICY_PATH = DATA_DIR / "policy_initial.json"
ACTIVE_POLICY_PATH = OUTPUT_DIR / "policy.json"
IMPROVEMENT_LOG_PATH = OUTPUT_DIR / "improvement_log.json"

GRID_SIZE = 9
WORD_COUNT = 8
MIN_WORD_LEN = 3
MAX_WORD_LEN = 9

TARGET_MIN = 5
TARGET_MAX = 6

VALID_TOPICS = ("sports", "entertainment", "current_affairs", "other")

# Exact persona definitions from the dubdub brief & check_puzzle.py
PERSONAS = {
    "sports_fan": {
        "full_article_topics": {"sports"},
        "miss_limit": 3,
        "description": "Reads full articles on cricket, football, and other sports; headlines only for everything else.",
    },
    "entertainment_fan": {
        "full_article_topics": {"entertainment"},
        "miss_limit": 4,
        "description": "Reads full articles on films, music, and celebrities; headlines only for everything else.",
    },
    "current_affairs_fan": {
        "full_article_topics": {"current_affairs"},
        "miss_limit": 6,
        "description": "Reads full articles on politics, business, and tech; headlines only for everything else.",
    },
}

# Default 5 training dates (self-improvement loop) and 3 unseen final dates
# Includes 2027-01-02 (the day before the Sunday Jan 3, 2027 submission deadline)
DEFAULT_TRAIN_DATES = [
    "2026-12-26",
    "2026-12-27",
    "2026-12-28",
    "2026-12-29",
    "2026-12-30",
]

DEFAULT_FINAL_DATES = [
    "2026-12-31",
    "2027-01-01",
    "2027-01-02",
]

DEFAULT_MODEL = "gemini-3.5-flash-lite"
