"""Project paths, dataset schemas, and default hyperparameters."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "Planetoid"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
STATIC_DIR = BASE_DIR / "static"

DEFAULT_ONNX_PATH = ARTIFACTS_DIR / "simple_gcn_cora.onnx"
LEGACY_ONNX_PATH = BASE_DIR / "simple_gcn_cora.onnx"
DEFAULT_RESULTS_PATH = ARTIFACTS_DIR / "experiment_results.json"

CORA_CLASSES: dict[int, str] = {
    0: "Case_Based",
    1: "Genetic_Algorithms",
    2: "Neural_Networks",
    3: "Probabilistic_Methods",
    4: "Reinforcement_Learning",
    5: "Rule_Learning",
    6: "Theory",
}

CITESEER_CLASSES: dict[int, str] = {
    0: "Agents",
    1: "AI",
    2: "DB",
    3: "IR",
    4: "ML",
    5: "HCI",
}

PUBMED_CLASSES: dict[int, str] = {
    0: "Diabetes_Mellitus_Experimental",
    1: "Diabetes_Mellitus_Type_1",
    2: "Diabetes_Mellitus_Type_2",
}

DATASET_CONFIGS: dict[str, dict] = {
    "Cora": {
        "classes": CORA_CLASSES,
        "feature_dim": 1433,
        "num_classes": 7,
    },
    "CiteSeer": {
        "classes": CITESEER_CLASSES,
        "feature_dim": 3703,
        "num_classes": 6,
    },
    "PubMed": {
        "classes": PUBMED_CLASSES,
        "feature_dim": 500,
        "num_classes": 3,
    },
}

DEFAULT_SEEDS: list[int] = [42, 123, 256, 512, 1024]
