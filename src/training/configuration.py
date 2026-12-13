import os
from pathlib import Path
from datetime import datetime
import torch

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
"""
Root directory of the project, two levels above the directory containing this file.
"""

DATA_DIR: Path = PROJECT_ROOT / ".data"
"""
Directory containing the training and evaluation datasets.
"""

MODELS_DIR: Path = PROJECT_ROOT / ".models"
"""
Directory where training runs save their outputs.
"""

BASE_MODEL: str = os.environ.get("BASE_MODEL", "Qwen/Qwen3-0.6B")
"""
Hugging Face model ID of the pretrained model to fine-tune. Overridable with the BASE_MODEL environment variable.
"""

ENABLE_TRACING: bool = False if os.environ.get("ENABLE_TRACING", "0") == "0" else True
"""
Indicates that MLFlow tracing is enabled and results should be reported.
"""

EPOCHS: int = int(os.environ.get("EPOCHS", "2"))
"""
Number of full passes over the training data. Overridable with the EPOCHS environment variable.
"""

LEARNING_RATE: float = float(os.environ.get("LEARNING_RATE", "2e-4"))
"""
Initial learning rate, which the cosine scheduler decays over training. Overridable with the LEARNING_RATE environment variable.
"""

MAX_LENGTH: int = int(os.environ.get("MAX_LENGTH", "2048"))
"""
Maximum length of each training example, in tokens. Overridable with the MAX_LENGTH environment variable.
"""

RUN_NAME: str = os.environ.get("RUN_NAME", datetime.now().strftime("%Y%m%d-%H%M%S"))
"""
Name of this training run, used as the name of its output subdirectory. Defaults to the current local timestamp in YYYYMMDD-HHMMSS format. Overridable with the RUN_NAME environment variable.
"""

OUTPUT_DIR: Path = MODELS_DIR / RUN_NAME
"""
Directory for this run's checkpoints and final model, located at MODELS_DIR/RUN_NAME.
"""

LORA_CHECKPOINT_DIR: str = "qwen3-skills-0.6b"
"""
Low Rank Adaptation checkpoint model directory.
"""

LORA_FINAL_DIR: str = "qwen3-skills-0.6b-final"
"""
Low Rank Adaptation final model directory.
"""

LORA_MERGED_DIR: str = "qwen3-skills-0.6b-merged"
"""
Low Rank Adaptation merged model directory.
"""

OUTPUT_DIR_LORA_CHECKPOINT: str = str(OUTPUT_DIR / LORA_CHECKPOINT_DIR)
"""
Directory for this run's checkpoints.
"""

OUTPUT_DIR_LORA_FINAL: str = str(OUTPUT_DIR / LORA_FINAL_DIR)
"""
Directory for this run's final model.
"""

EVAL_DATA: str = str(DATA_DIR / "final/eval.jsonl")
"""
Path to the evaluation dataset, a JSON Lines file.
"""

TEST_DATA: str = str(DATA_DIR / "final/test.jsonl")
"""
Path to the testing dataset, a JSON Lines file.
"""

TRAIN_DATA: str = str(DATA_DIR / "final/train.jsonl")
"""
Path to the training dataset, a JSON Lines file.
"""


TORCH_DTYPE: torch.dtype = torch.bfloat16
