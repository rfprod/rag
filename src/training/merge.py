from pathlib import Path

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

import src.training.fs_util as fs_utils_module
import src.training.configuration as config


def merge_lora_adapter(
    base_model_name: str,
    adapter_dir: Path,
    output_dir: Path,
    dtype: torch.dtype,
) -> None:
    """Merge a LoRA adapter into its base model and save the merged model.

    Loads the base causal language model, applies the LoRA adapter weights
    from ``adapter_dir`` with PEFT, and merges them into the base weights.
    The merged model and its tokenizer are then written to ``output_dir``.
    The result is a standalone model that does not need PEFT for inference.

    Args:
        base_model_name: Hugging Face Hub model ID or local path of the base
            model that the adapter was trained on.
        adapter_dir: Directory containing the saved LoRA adapter weights and
            adapter configuration.
        output_dir: Directory where the merged model and tokenizer are saved.
            It is created, including any missing parent directories, if it
            does not exist.
        dtype: Torch dtype used when loading the base model, such as
            ``torch.float16`` or ``torch.bfloat16``.

    Returns:
        None. The merged model and tokenizer are written to ``output_dir``.

    Raises:
        OSError: If the base model or tokenizer cannot be loaded, or if
            ``output_dir`` cannot be created or written to.
        ValueError: If ``adapter_dir`` does not contain a valid PEFT adapter.

    Note:
        The tokenizer is loaded from ``base_model_name``, not from
        ``adapter_dir``. This is correct only if the adapter was trained
        with the base model's tokenizer and no tokens were added to it.
    """

    base_model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        dtype=dtype,
    )

    peft_model: PeftModel = PeftModel.from_pretrained(base_model, adapter_dir)
    merged_model: PreTrainedModel = peft_model.merge_and_unload()

    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(base_model_name)

    output_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)


def main() -> None:
    base_dir = config.MODELS_DIR

    if not base_dir.is_dir():
        print(f"\nError: '{base_dir}' is not a valid directory.")
        return

    subdirs = fs_utils_module.list_subdirectories(base_dir)
    if not subdirs:
        print(f"\nNo subdirectories found in '{base_dir}'.")
        return

    print(f"\nSubdirectories in {base_dir}:")
    selected = fs_utils_module.choose_subdirectory(subdirs)

    if selected is None:
        print("\nNo folder selected. Exiting.")
        return

    print(f"\nYou selected: {selected}")

    adapter_dir: str = str(selected / config.LORA_FINAL_DIR)
    output_dir: str = str(selected / config.LORA_MERGED_DIR)

    print(f"Adapter input directory: {adapter_dir}")
    print(f"Merged output direcotry: {output_dir}")

    fs_utils_module.directory_exists(adapter_dir)
    fs_utils_module.directory_exists(output_dir, create=True)

    write_files: bool = True
    if fs_utils_module.directory_has_files(output_dir):
        write_files = fs_utils_module.ask_yes_no(
            f"Merged output directory has files.\nDo you want to delete all files in {output_dir} and continue?",
            False,
        )

    if write_files == False:
        print(f"Files will not be written. Exiting.")
        return

    fs_utils_module.delete_files_in_directory(output_dir)

    merge_lora_adapter(
        base_model_name=config.BASE_MODEL,
        adapter_dir=Path(adapter_dir),
        output_dir=Path(output_dir),
        dtype=config.TORCH_DTYPE,
    )
    print(f"Merged model saved to {output_dir}")


if __name__ == "__main__":
    main()
