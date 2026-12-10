from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
"""
Absolute path to the project root, derived from this file's location.
"""

DATA_DIR = PROJECT_ROOT / ".data"
"""
Directory containing project data and generated artifacts.
"""

SKILLS_DIR = DATA_DIR / "skills"
"""
Directory containing skill-related data.
"""


REPORTS_DIR = Path(str(DATA_DIR / "reports"))
"""
Directory containing generated reports.
"""

SEEDS = Path(str(DATA_DIR / "seeds/seeds.jsonl"))
"""
JSON Lines file containing seed records.
"""

RAW = Path(str(DATA_DIR / "generated/raw.jsonl"))
"""
JSON Lines file containing raw generated records.
"""

CLEAN = Path(str(DATA_DIR / "processed/clean.jsonl"))
"""
JSON Lines file containing processed, cleaned records.
"""

VALIDATION = Path(str(REPORTS_DIR / "validation.json"))
"""
JSON report containing validation results.
"""

REJECTIONS = Path(str(REPORTS_DIR / "rejections.jsonl"))
"""
JSON Lines file containing rejected records.
"""

FINAL = Path(str(DATA_DIR / "final"))
"""
Directory or path for final output.
"""

PARAMS: dict = yaml.safe_load(open(str(PROJECT_ROOT / "params.yaml")))
"""
Parameters loaded from the project's YAML configuration file.
"""
