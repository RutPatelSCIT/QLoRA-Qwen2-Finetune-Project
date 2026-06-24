"""
QLoRA Fine-Tuning Script for Qwen2-0.5B on Conversational English Data.

Uses:
- 4-bit quantization (NF4) via bitsandbytes
- LoRA adapters via peft
- SFTTrainer from trl for supervised fine-tuning
- Saves adapter weights for later use

Designed for low-VRAM GPUs (GTX 1650, 4GB).
"""

import os
import sys
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset

# ============================================================================
# Configuration
# ============================================================================

MODEL_NAME = "Qwen/Qwen2-0.5B"
TRAINING_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "training_data.jsonl")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen2-0.5b-qlora-conversational-english")
LOGGING_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")

# QLoRA / BitsAndBytes config
QUANT_BITS = 4
QUANT_TYPE = "nf4"                   # Normal Float 4-bit
COMPUTE_DTYPE = torch.float32        # float32 compute; 4-bit quant keeps memory low
USE_DOUBLE_QUANT = True              # Double quantization to save memory

# LoRA hyperparameters
LORA_R = 16                          # LoRA rank
LORA_ALPHA = 32                      # LoRA alpha (scaling factor)
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = [              # Attention projection layers
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
]

# Training hyperparameters (optimized for 4GB VRAM)
MAX_SEQ_LENGTH = 512
PER_DEVICE_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 4
LEARNING_RATE = 2e-4
NUM_EPOCHS = 3
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
LR_SCHEDULER_TYPE = "cosine"
SAVE_STEPS = 50
LOGGING_STEPS = 10
MAX_GRAD_NORM = 0.3

# ============================================================================
# Main
# ============================================================================

def main():
    print("=" * 60)
    print("  QLoRA Fine-Tuning: Qwen2-0.5B")
    print("  Conversational American English")
    print("=" * 60)

    # ---- Check prerequisites ----
    if not os.path.exists(TRAINING_DATA):
        print(f"\nERROR: Training data not found at: {TRAINING_DATA}")
        print("Run extract_pdf.py first to create the training data.")
        sys.exit(1)

    if not torch.cuda.is_available():
        print("\nERROR: CUDA is not available. QLoRA requires a CUDA-capable GPU.")
        sys.exit(1)

    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"\nGPU: {gpu_name} ({gpu_mem:.1f} GB)")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA: {torch.version.cuda}")

    # ---- Load tokenizer ----
    print(f"\nLoading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
    )

    # Ensure pad token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # ---- Configure 4-bit quantization ----
    print("\nConfiguring 4-bit quantization (NF4)...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=QUANT_TYPE,
        bnb_4bit_compute_dtype=COMPUTE_DTYPE,
        bnb_4bit_use_double_quant=USE_DOUBLE_QUANT,
    )

    # ---- Load model in 4-bit ----
    print(f"Loading model: {MODEL_NAME} (4-bit quantized)")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=COMPUTE_DTYPE,
    )

    # Prepare model for k-bit training (freeze base, enable gradient checkpointing)
    model = prepare_model_for_kbit_training(model)

    # ---- Configure LoRA ----
    print(f"\nConfiguring LoRA (rank={LORA_R}, alpha={LORA_ALPHA})")
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)

    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    trainable_pct = 100 * trainable_params / all_params
    print(f"Trainable parameters: {trainable_params:,} / {all_params:,} ({trainable_pct:.2f}%)")

    # ---- Load dataset ----
    print(f"\nLoading training data from: {TRAINING_DATA}")
    dataset = load_dataset("json", data_files=TRAINING_DATA, split="train")
    print(f"Training samples: {len(dataset)}")

    # ---- Configure training ----
    print("\nConfiguring training...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(LOGGING_DIR, exist_ok=True)

    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type=LR_SCHEDULER_TYPE,
        max_grad_norm=MAX_GRAD_NORM,
        fp16=False,
        bf16=False,
        logging_dir=LOGGING_DIR,
        logging_steps=LOGGING_STEPS,
        save_steps=SAVE_STEPS,
        save_total_limit=2,
        report_to="none",
        optim="paged_adamw_8bit",        # Memory-efficient optimizer
        gradient_checkpointing=True,      # Save VRAM
        max_length=MAX_SEQ_LENGTH,
        packing=False,
        dataset_text_field="text",
    )

    # ---- Create trainer ----
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    # ---- Train ----
    print("\n" + "=" * 60)
    print("  STARTING TRAINING")
    print("=" * 60 + "\n")

    trainer.train()

    # ---- Save adapter weights and tokenizer ----
    print(f"\nSaving LoRA adapter weights to: {OUTPUT_DIR}")
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE!")
    print("=" * 60)
    print(f"\nAdapter weights saved to: {OUTPUT_DIR}")
    print(f"  - adapter_model.safetensors")
    print(f"  - adapter_config.json")
    print(f"  - tokenizer files")
    print(f"\nTo load the fine-tuned model later:")
    print(f"  from peft import PeftModel")
    print(f"  base_model = AutoModelForCausalLM.from_pretrained('{MODEL_NAME}')")
    print(f"  model = PeftModel.from_pretrained(base_model, '{OUTPUT_DIR}')")


if __name__ == "__main__":
    main()
