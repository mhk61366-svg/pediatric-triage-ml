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

# PROVISIONAL mapping (High = brief's six; others: severity <= 3 -> Moderate, else Low).
# Replace with the instructor's mapping when it arrives. Everything downstream reads this dict.
RISK_TIER_MAP = {
    "Acute dystonic reactions": "Moderate",
    "Acute laryngitis": "Low",
    "Acute otitis media": "Low",
    "Acute rhinosinusitis": "Low",
    "Allergic sinusitis": "Low",
    "Anaphylaxis": "High",
    "Anemia": "Low",
    "Atrial fibrillation": "Moderate",
    "Boerhaave": "Moderate",
    "Bronchiectasis": "Moderate",
    "Bronchiolitis": "High",
    "Bronchitis": "Low",
    "Bronchospasm / acute asthma exacerbation": "Moderate",
    "Chagas": "Moderate",
    "Chronic rhinosinusitis": "Low",
    "Cluster headache": "Moderate",
    "Croup": "High",
    "Ebola": "Moderate",
    "Epiglottitis": "High",
    "GERD": "Moderate",
    "Guillain-Barré syndrome": "Moderate",
    "HIV (initial infection)": "Moderate",
    "Influenza": "Moderate",
    "Inguinal hernia": "Moderate",
    "Larygospasm": "Moderate",
    "Localized edema": "Low",
    "Myasthenia gravis": "Moderate",
    "Myocarditis": "Moderate",
    "PSVT": "Moderate",
    "Panic attack": "Low",
    "Pericarditis": "Low",
    "Pneumonia": "High",
    "Pulmonary embolism": "Moderate",
    "SLE": "Low",
    "Sarcoidosis": "Low",
    "Scombroid food poisoning": "Moderate",
    "Spontaneous pneumothorax": "Moderate",
    "Spontaneous rib fracture": "Moderate",
    "Tuberculosis": "Moderate",
    "URTI": "Low",
    "Viral pharyngitis": "Low",
    "Whooping cough": "High",
}