import torch
from datasets import load_dataset, DatasetDict
from peft import LoraConfig
from trl.trainer.sft_config import SFTConfig
from trl.trainer.sft_trainer import SFTTrainer

import src.training.fs_util as fs_utils_module
import src.training.configuration as config

fs_utils_module.directory_exists(str(config.OUTPUT_DIR), create=True)

for path in (config.TRAIN_DATA, config.EVAL_DATA, config.TEST_DATA):
    fs_utils_module.file_exists(path)

ds: DatasetDict = load_dataset(
    "json",
    data_files={
        "train": str(config.TRAIN_DATA),
        "eval": str(config.EVAL_DATA),
        "test": str(config.TEST_DATA),
    },
)

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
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

use_gpu = torch.cuda.is_available()

args = SFTConfig(
    output_dir=str(config.OUTPUT_DIR / "qwen3-skills-0.6b"),
    num_train_epochs=config.EPOCHS,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    learning_rate=config.LEARNING_RATE,
    lr_scheduler_type="cosine",
    warmup_steps=5,
    max_length=config.MAX_LENGTH,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=100,
    eval_on_start=True,
    save_strategy="steps",
    save_steps=100,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    seed=42,
    use_cpu=not use_gpu,
    bf16=use_gpu,
    report_to="mlflow" if config.ENABLE_TRACING else None,
    model_init_kwargs={"dtype": torch.bfloat16 if use_gpu else torch.float32},
)

trainer = SFTTrainer(
    model=config.BASE_MODEL,
    args=args,
    train_dataset=ds["train"],
    eval_dataset=ds["eval"],
    peft_config=peft_config,
)

trainer.train()
trainer.save_model(str(config.OUTPUT_DIR / "qwen3-skills-0.6b-final"))

test_metrics = trainer.evaluate(eval_dataset=ds["test"], metric_key_prefix="test")
trainer.log_metrics("test", test_metrics)
trainer.save_metrics("test", test_metrics)
