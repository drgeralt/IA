"""Configurações centrais para o experimento de classificação com MLP."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_PATH = DATA_DIR / "breast_cancer_uci.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

DEFAULT_HIDDEN_LAYERS = (64, 32)
DEFAULT_ACTIVATION = "relu"
DEFAULT_ALPHA = 1e-3
DEFAULT_MAX_ITER = 500

CLASS_NAMES = ("Maligno", "Benigno")

TOPOLOGY_CANDIDATES = [
    (16,),
    (32,),
    (64, 32),
    (100, 50),
]

ACTIVATION_CANDIDATES = ["relu", "tanh", "logistic"]
ALPHA_CANDIDATES = [1e-4, 1e-3, 1e-2, 1e-1]
