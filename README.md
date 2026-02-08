# SimPO Training Pipeline

> End-to-end training pipeline for aligning language models with human preferences using SimPO (Simple Preference Optimization), a reference-free reward optimization algorithm.

## Overview

### What is this?

SimPO is a method for fine-tuning large language models to produce responses that align with human preferences. Given a dataset of preferred and dispreferred response pairs, SimPO trains the model to consistently generate the preferred style of response—without needing a separate reference model during training.

### Why use this?

Traditional preference optimization methods like DPO require keeping a frozen copy of the original model in memory during training, effectively doubling GPU memory usage. SimPO eliminates this by using the model's own length-normalized log probabilities as implicit rewards, cutting memory requirements by roughly half while achieving competitive or better alignment results.

### When to use this?

Use this pipeline when you:

- Have a preference dataset with chosen/rejected response pairs in OpenAI message format
- Want to align a base or instruction-tuned LLM to follow human preferences
- Have multi-GPU hardware available (designed for 4x H100 or equivalent)
- Want to reproduce results from the SimPO paper or apply SimPO to custom datasets

**Example use cases:**

- Reproducing SimPO paper results on Llama-3, Gemma-2, or Mistral models
- Aligning an instruction-tuned model to a custom preference dataset
- Running preference optimization with limited GPU memory (no reference model needed)

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPUs (4x H100 recommended; 4x A100 minimum for 8B+ models)
- Conda (for environment management)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-princeton-nlp-simpo-simpo-training.git
cd workflow-princeton-nlp-simpo-simpo-training
pip install -r requirements.txt
```

For Flash Attention 2 (required for efficient training):

```bash
pip install flash-attn --no-build-isolation
```

### Basic Usage

```bash
# Multi-GPU training with DeepSpeed ZeRO-3 (recommended)
accelerate launch --config_file accelerate_configs/deepspeed_zero3.yaml \
    scripts/train.py config/default.yaml

# Single-GPU (for debugging or small models only)
python scripts/train.py config/default.yaml
```

---

## Project Structure

```
workflow-princeton-nlp-simpo-simpo-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml                         # Default config (Llama-3-8B-Instruct)
│   └── experiments/
│       └── gemma-2-9b-it-simpo.yaml         # Gemma-2 experiment config
├── accelerate_configs/
│   └── deepspeed_zero3.yaml                 # DeepSpeed ZeRO-3 distributed config
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py                       # Dataset loading and proportional mixing
│   │   └── chat_template.py                 # Chat template formatting for SimPO
│   ├── models/
│   │   ├── __init__.py
│   │   └── model_utils.py                   # Tokenizer, quantization, PEFT setup
│   ├── training/
│   │   ├── __init__.py
│   │   ├── simpo_config.py                  # SimPO hyperparameter configuration
│   │   └── simpo_trainer.py                 # Core SimPO algorithm and trainer
│   └── utils/
│       ├── __init__.py
│       └── configs.py                       # Argument parsing and dataclasses
└── scripts/
    ├── train.py                             # Main training entry point
    └── evaluate.py                          # Standalone evaluation script
```

**Why this structure?** This follows standard ML training project conventions, separating data processing, model utilities, and training logic into distinct modules. Configuration is externalized to YAML files so experiments can be managed by swapping config files rather than editing code.

---

## Configuration

All training parameters are specified via YAML config files. The parser supports CLI overrides for quick experiments.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model_name_or_path` | HuggingFace model ID or local path | `meta-llama/Meta-Llama-3-8B-Instruct` |
| `dataset_mixer` | Dataset name(s) and proportions | `{"princeton-nlp/llama3-ultrafeedback": 1.0}` |
| `beta` | Reward scaling factor in SimPO loss | `2.5` |
| `gamma_beta_ratio` | Target reward margin ratio (gamma = beta * ratio) | `0.55` |
| `sft_weight` | SFT regularization loss weight (0.0 = disabled) | `0.0` |
| `loss_type` | Loss function: `sigmoid` or `hinge` | `sigmoid` |
| `max_length` | Maximum sequence length (prompt + response) | `2048` |
| `max_prompt_length` | Maximum prompt length before truncation | `1800` |
| `learning_rate` | Optimizer learning rate | `1e-6` |
| `num_train_epochs` | Number of training epochs | `1` |
| `per_device_train_batch_size` | Batch size per GPU | `2` |
| `gradient_accumulation_steps` | Gradient accumulation steps | `16` |

### CLI Overrides

Override any YAML parameter from the command line:

```bash
accelerate launch --config_file accelerate_configs/deepspeed_zero3.yaml \
    scripts/train.py config/default.yaml \
    --beta=3.0 \
    --learning_rate=5e-7 \
    --output_dir=outputs/custom-run
```

---

## Detailed Usage

### Step-by-Step Guide

1. **Choose a config** — Start from `config/default.yaml` or create a new one in `config/experiments/`.

2. **Set your dataset** — Update `dataset_mixer` to point to your HuggingFace dataset. The dataset must have `chosen` and `rejected` columns in OpenAI message format (list of `{"role": ..., "content": ...}` dicts).

3. **Configure distributed training** — Edit `accelerate_configs/deepspeed_zero3.yaml` to set `num_processes` to match your GPU count.

4. **Launch training**:
   ```bash
   accelerate launch --config_file accelerate_configs/deepspeed_zero3.yaml \
       scripts/train.py config/default.yaml
   ```

5. **Monitor with W&B** — Training logs to Weights & Biases by default. Set `report_to: []` to disable.

6. **Evaluate** — Run evaluation on the test split:
   ```bash
   python scripts/evaluate.py config/default.yaml \
       --model_name_or_path=outputs/llama-3-8b-instruct-simpo
   ```

### Advanced Options

**Using LoRA (parameter-efficient training):**
```bash
accelerate launch --config_file accelerate_configs/deepspeed_zero3.yaml \
    scripts/train.py config/default.yaml \
    --use_peft=true \
    --lora_r=16 \
    --lora_alpha=32
```

**4-bit quantized training:**
```bash
accelerate launch --config_file accelerate_configs/deepspeed_zero3.yaml \
    scripts/train.py config/default.yaml \
    --load_in_4bit=true \
    --use_peft=true
```

**Resume from checkpoint:**
```bash
accelerate launch --config_file accelerate_configs/deepspeed_zero3.yaml \
    scripts/train.py config/default.yaml \
    --resume_from_checkpoint=outputs/llama-3-8b-instruct-simpo/checkpoint-1000
```

**Push trained model to HuggingFace Hub:**
```bash
accelerate launch --config_file accelerate_configs/deepspeed_zero3.yaml \
    scripts/train.py config/default.yaml \
    --push_to_hub=true \
    --hub_model_id=my-org/my-simpo-model
```

---

## SimPO Algorithm

The core SimPO loss is:

```
L = -log(σ(β · (avg_logp_chosen - avg_logp_rejected - γ)))
```

Where:
- `avg_logp = Σ log p(token) / sequence_length` — length-normalized average log probability
- `β` — reward scaling factor (controls loss sharpness)
- `γ = β × gamma_beta_ratio` — target reward margin between chosen and rejected
- `σ` — sigmoid function

Optionally, an SFT regularization term can be added:

```
L_total = L_simpo + sft_weight × L_sft(chosen)
```

---

## References

- [SimPO Paper](https://arxiv.org/abs/2405.14734) — "SimPO: Simple Preference Optimization with a Reference-Free Reward"
- [Princeton NLP SimPO Repository](https://github.com/princeton-nlp/SimPO) — Original implementation
- [HuggingFace Alignment Handbook](https://github.com/huggingface/alignment-handbook) — Base training infrastructure

---

## License

This project is licensed under the Apache License 2.0. See the original [SimPO repository](https://github.com/princeton-nlp/SimPO) for upstream license details.
