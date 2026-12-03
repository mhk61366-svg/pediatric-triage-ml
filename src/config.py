"""Project-wide configuration constants and filesystem paths.

All paths, random seeds, and fixed domain constants live here so no module
hard-codes magic numbers or file locations.
"""

from pathlib import Path

# Root and data directories
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
FIGURES_DIR: Path = RESULTS_DIR / "figures"
MODELS_DIR: Path = PROJECT_ROOT / "models"

# Official DDXPlus raw dataset paths (patient files have no .csv extension)
TRAIN_PATIENTS_PATH: Path = RAW_DATA_DIR / "release_train_patients"
VALIDATE_PATIENTS_PATH: Path = RAW_DATA_DIR / "release_validate_patients"
TEST_PATIENTS_PATH: Path = RAW_DATA_DIR / "release_test_patients"
CONDITIONS_PATH: Path = RAW_DATA_DIR / "release_conditions.json"
EVIDENCES_PATH: Path = RAW_DATA_DIR / "release_evidences.json"

# Fixed project parameters from DESIGN.md
RANDOM_SEED: int = 42
MAX_AGE: int = 12

# Six High-Risk pediatric conditions specified in DESIGN.md §2
HIGH_RISK_CONDITIONS: tuple[str, ...] = (
    "Pneumonia",
    "Bronchiolitis",
    "Croup",
    "Whooping cough",
    "Epiglottitis",
    "Anaphylaxis",
)

DISCLAIMER_TEXT: str = "Decision-support tool only. Not a medical diagnosis."
