"""
SimPO training configuration.

Extends HuggingFace TrainingArguments with SimPO-specific hyperparameters
including beta (reward scaling), gamma_beta_ratio (target margin), and
loss type selection.
"""

from dataclasses import dataclass
from typing import Dict, Literal, Optional

from transformers import TrainingArguments


@dataclass
class SimPOConfig(TrainingArguments):
    """Training arguments for SimPO preference optimization.

    Extends ``TrainingArguments`` with SimPO-specific parameters.

    Key hyperparameters:
        - ``beta``: Reward scaling factor. Higher values sharpen the loss.
        - ``gamma_beta_ratio``: Ratio of target reward margin to beta.
          The actual margin gamma = beta * gamma_beta_ratio.
        - ``sft_weight``: Weight for optional SFT regularization loss on
          chosen responses. 0.0 disables SFT loss.
        - ``loss_type``: ``'sigmoid'`` (default) or ``'hinge'``.
    """

    max_length: Optional[int] = None
    max_prompt_length: Optional[int] = None
    max_completion_length: Optional[int] = None
    max_target_length: Optional[int] = None

    beta: float = 2.0
    gamma_beta_ratio: float = 0.25
    sft_weight: float = 0.0
    label_smoothing: float = 0
    loss_type: Literal["sigmoid", "hinge"] = "sigmoid"
    disable_dropout: bool = True

    label_pad_token_id: int = -100
    padding_value: int = None
    truncation_mode: str = "keep_end"
    generate_during_eval: bool = False
    is_encoder_decoder: Optional[bool] = None

    model_init_kwargs: Optional[Dict] = None

    dataset_num_proc: Optional[int] = None
