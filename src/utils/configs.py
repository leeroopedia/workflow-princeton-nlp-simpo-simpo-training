"""
Configuration dataclasses and argument parsing for SimPO training.

Provides H4ArgumentParser for YAML + CLI argument merging, and dataclasses
for model, data, and training configuration.
"""

import dataclasses
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, NewType, Optional, Tuple

from transformers import MODEL_FOR_CAUSAL_LM_MAPPING, HfArgumentParser

MODEL_CONFIG_CLASSES = list(MODEL_FOR_CAUSAL_LM_MAPPING.keys())
MODEL_TYPES = tuple(conf.model_type for conf in MODEL_CONFIG_CLASSES)

DataClassType = NewType("DataClassType", Any)


class H4ArgumentParser(HfArgumentParser):
    """Extended argument parser that supports YAML config files with CLI overrides.

    Usage:
        parser = H4ArgumentParser((ModelArguments, DataArguments, SimPOConfig))
        model_args, data_args, training_args = parser.parse()

    Supports three modes:
        1. Single YAML file: ``python train.py config.yaml``
        2. YAML + CLI overrides: ``python train.py config.yaml --beta=3.0``
        3. Pure CLI arguments: ``python train.py --model_name_or_path=...``
    """

    def parse_yaml_and_args(
        self, yaml_arg: str, other_args: Optional[List[str]] = None
    ) -> List[dataclass]:
        """Parse a YAML file and overwrite values with CLI arguments.

        Args:
            yaml_arg: Path to the YAML config file.
            other_args: CLI arguments in ``--key=value`` format.

        Returns:
            List of populated dataclass instances.
        """
        arg_list = self.parse_yaml_file(os.path.abspath(yaml_arg))

        outputs = []
        other_args = {arg.split("=")[0].strip("-"): arg.split("=")[1] for arg in other_args}
        used_args = {}

        for data_yaml, data_class in zip(arg_list, self.dataclass_types):
            keys = {f.name for f in dataclasses.fields(data_yaml) if f.init}
            inputs = {k: v for k, v in vars(data_yaml).items() if k in keys}
            for arg, val in other_args.items():
                if arg in keys:
                    base_type = data_yaml.__dataclass_fields__[arg].type
                    inputs[arg] = val

                    if base_type in [int, float]:
                        inputs[arg] = base_type(val)

                    if base_type == List[str]:
                        inputs[arg] = [str(v) for v in val.split(",")]

                    if base_type is bool:
                        if val in ["true", "True"]:
                            inputs[arg] = True
                        else:
                            inputs[arg] = False

                    if arg not in used_args:
                        used_args[arg] = val
                    else:
                        raise ValueError(
                            f"Duplicate argument provided: {arg}, may cause unexpected behavior"
                        )

            obj = data_class(**inputs)
            outputs.append(obj)

        return outputs

    def parse(self) -> DataClassType | Tuple[DataClassType]:
        """Parse arguments from YAML file and/or command line.

        Returns:
            Single dataclass or tuple of dataclasses with parsed values.
        """
        if len(sys.argv) == 2 and sys.argv[1].endswith(".yaml"):
            output = self.parse_yaml_file(os.path.abspath(sys.argv[1]))
        elif len(sys.argv) > 2 and sys.argv[1].endswith(".yaml"):
            output = self.parse_yaml_and_args(os.path.abspath(sys.argv[1]), sys.argv[2:])
        else:
            output = self.parse_args_into_dataclasses()

        if len(output) == 1:
            output = output[0]
        return output


@dataclass
class ModelArguments:
    """Arguments for model, tokenizer, and quantization configuration."""

    base_model_revision: Optional[str] = field(
        default=None,
        metadata={"help": "The base model checkpoint for weights initialization with PEFT adapters."},
    )
    model_name_or_path: Optional[str] = field(
        default=None,
        metadata={"help": "The model checkpoint for weights initialization."},
    )
    model_revision: str = field(
        default="main",
        metadata={"help": "The specific model version to use (branch name, tag name or commit id)."},
    )
    model_code_revision: str = field(
        default=None,
        metadata={"help": "The branch of the IFT model."},
    )
    torch_dtype: Optional[str] = field(
        default=None,
        metadata={
            "help": "Override the default torch.dtype and load the model under this dtype.",
            "choices": ["auto", "bfloat16", "float16", "float32"],
        },
    )
    tokenizer_name_or_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to a different tokenizer than the one stored in model_name_or_path."},
    )
    trust_remote_code: bool = field(
        default=False,
        metadata={"help": "Trust remote code when loading a model."},
    )
    attn_implementation: Optional[str] = field(
        default=None,
        metadata={"help": "Attention implementation (e.g. flash_attention_2)."},
    )
    use_peft: bool = field(
        default=False,
        metadata={"help": "Whether to use PEFT (LoRA) for training."},
    )
    lora_r: Optional[int] = field(
        default=16,
        metadata={"help": "LoRA R value."},
    )
    lora_alpha: Optional[int] = field(
        default=32,
        metadata={"help": "LoRA alpha."},
    )
    lora_dropout: Optional[float] = field(
        default=0.05,
        metadata={"help": "LoRA dropout."},
    )
    lora_target_modules: Optional[List[str]] = field(
        default=None,
        metadata={"help": "LoRA target modules."},
    )
    lora_modules_to_save: Optional[List[str]] = field(
        default=None,
        metadata={"help": "Model layers to unfreeze and train."},
    )
    load_in_8bit: bool = field(default=False, metadata={"help": "Use 8 bit precision."})
    load_in_4bit: bool = field(default=False, metadata={"help": "Use 4 bit precision."})
    bnb_4bit_quant_type: Optional[str] = field(
        default="nf4",
        metadata={"help": "Quantization type (fp4 or nf4)."},
    )
    use_bnb_nested_quant: bool = field(
        default=False,
        metadata={"help": "Use nested quantization."},
    )
    bnb_4bit_quant_storage: Optional[str] = field(
        default="uint8",
        metadata={"help": "Storage type to pack the quantized 4-bit params."},
    )

    def __post_init__(self):
        if self.load_in_8bit and self.load_in_4bit:
            raise ValueError("You can't use 8 bit and 4 bit precision at the same time")


@dataclass
class DataArguments:
    """Arguments for dataset loading and preprocessing."""

    chat_template: Optional[str] = field(
        default=None,
        metadata={"help": "The chat template to use."},
    )
    dataset_mixer: Optional[Dict[str, float]] = field(
        default=None,
        metadata={"help": "Datasets and their proportions for training."},
    )
    text_column: Optional[str] = field(
        default="text",
        metadata={"help": "Column name for text (used for continued pretraining)."},
    )
    dataset_splits: Optional[List[str]] = field(
        default_factory=lambda: ["train", "test"],
        metadata={"help": "List of train/test splits to use."},
    )
    dataset_configs: Optional[List[str]] = field(
        default=None,
        metadata={"help": "List of dataset config names."},
    )
    preprocessing_num_workers: Optional[int] = field(
        default=None,
        metadata={"help": "Number of processes for preprocessing."},
    )
    truncation_side: Optional[str] = field(
        default=None,
        metadata={"help": "Truncation side for the tokenizer."},
    )
    auto_insert_empty_system_msg: bool = field(
        default=True,
        metadata={"help": "Automatically insert empty system message if template references 'system'."},
    )
