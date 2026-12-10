import os
import torch
from datasets import load_dataset, DatasetDict
from peft import LoraConfig
from trl.trainer.sft_config import SFTConfig
from trl.trainer.sft_trainer import SFTTrainer
from pathlib import Path
from datetime import datetime

import file_system_utils as fs_utils_module

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / ".data"
MODELS_DIR = PROJECT_ROOT / ".models"


BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen3-0.6B")
EPOCHS = int(os.environ.get("EPOCHS", "2"))
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "2e-4"))
MAX_LENGTH = int(os.environ.get("MAX_LENGTH", "2048"))
RUN_NAME = os.environ.get("RUN_NAME", datetime.now().strftime("%Y%m%d-%H%M%S"))

OUTPUT_DIR = MODELS_DIR / RUN_NAME


TRAIN_DATA = str(DATA_DIR / "train.jsonl")
EVAL_DATA = str(DATA_DIR / "eval.jsonl")


fs_utils_module.file_exists(TRAIN_DATA)
fs_utils_module.file_exists(EVAL_DATA)

fs_utils_module.directory_exists(str(OUTPUT_DIR), create=True)


ds: DatasetDict = load_dataset(
    "json",
    data_files={
        "train": TRAIN_DATA,
        "eval": EVAL_DATA,
    },
)

peft_config: LoraConfig = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    task_type="CAUSAL_LM",
)

args: SFTConfig = SFTConfig(
    output_dir=str(OUTPUT_DIR / "qwen3-skills-0.6b"),
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    gradient_checkpointing=True,
    learning_rate=LEARNING_RATE,
    lr_scheduler_type="cosine",
    warmup_steps=5,
    max_length=MAX_LENGTH,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=100,
    save_steps=100,
    save_total_limit=2,
    use_cpu=True,
    report_to="mlflow",
    model_init_kwargs={"dtype": torch.float32},
    # model_init_kwargs={"torch_dtype": torch.float32},
)

trainer: SFTTrainer = SFTTrainer(
    model=BASE_MODEL,
    args=args,
    train_dataset=ds["train"],
    eval_dataset=ds["eval"],
    peft_config=peft_config,
)
trainer.train()
trainer.save_model(str(OUTPUT_DIR / "qwen3-skills-0.6b-final"))
