"""Every option in one place. Other files read them as settings.NAME, so a change here reaches all of them."""

from pathlib import Path

USE_CHATGPT = True  # False runs with the local rules only.
# Your key, the model and the effort come from .env. Never write a key into the code.
ENV_FILES = (".env", str(Path(__file__).resolve().parent.parent / ".env"))  # The first one that exists is used.
OPENAI_MODEL = "gpt-6-luna"  # Used only when the env file does not name a model.
OPENAI_EFFORT = "low"
DAY_FIRST = False  # True reads 06/02/2025 as 6 February.
# Leave blank for automatic detection. Set these only for unusual exports.
CSV_ENCODING = ""
CSV_SEPARATOR = ""
MISSING_TOKENS = ()  # Extra values to treat as missing, in addition to the list below.
# Read as missing in any letter case. Remove an entry if it has a real meaning in your file.
DEFAULT_MISSING = (
    "n/a", "na", "#n/a", "nan", "null", "?", "-", "--", "missing", "not available", "unknown",
)
UNIFY_TEXT = True  # Merge "Yes", "yes" and "YES" into the most common spelling.
MAX_EMPTY_SHARE = 0.60  # Remove feature columns emptier than this before the split.
MAX_ROWS = 200_000
SEED = 42
AI_SECONDS = 300  # Total time for AI decisions. Afterwards the rule defaults apply.
MODEL_SECONDS = 240  # Time for ranking and tuning together. Unfinished models are skipped and listed.
