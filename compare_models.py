"""
Side-by-side comparison: Base Qwen2-0.5B vs Fine-tuned QLoRA model
Tests several conversational American English prompts.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import os

ADAPTER_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "qwen2-0.5b-qlora-conversational-english-v2"
)
MODEL_NAME = "Qwen/Qwen2-0.5B"
MAX_NEW_TOKENS = 180

# Conversational American English test prompts
PROMPTS = [
    "How do Americans greet someone they haven't seen in a long time?",
    "What are common American English expressions for agreeing with someone?",
    "How do you politely say no to an invitation in American English?",
    "What does 'hit the sack' mean in American English?",
    "How do Americans ask for directions on the street?",
]

DIVIDER = "=" * 65

def load_bnb_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float32,
        bnb_4bit_use_double_quant=True,
    )

def generate(model, tokenizer, prompt, label):
    messages = [
        {"role": "system", "content": "You are a helpful English language tutor specializing in conversational American English."},
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return response.strip()


def main():
    print(DIVIDER)
    print("  BASE vs FINE-TUNED: Conversational American English")
    print(DIVIDER)

    bnb_config = load_bnb_config()

    # ── Load BASE model ──────────────────────────────────────
    print("\n[1/2] Loading BASE model (Qwen2-0.5B, no fine-tuning)...")
    base_tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    base_model.eval()
    print("   BASE model loaded.")

    # ── Load FINE-TUNED model ────────────────────────────────
    print("\n[2/2] Loading FINE-TUNED model (QLoRA adapters, all 3 PDFs)...")
    ft_tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR, trust_remote_code=True)
    ft_base = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    ft_model = PeftModel.from_pretrained(ft_base, ADAPTER_DIR)
    ft_model.eval()
    print("   FINE-TUNED model loaded.\n")

    # ── Run comparisons ──────────────────────────────────────
    results = []
    for i, prompt in enumerate(PROMPTS, 1):
        print(f"\n{DIVIDER}")
        print(f"  PROMPT {i}/{len(PROMPTS)}")
        print(DIVIDER)
        print(f"  Q: {prompt}\n")

        print("  [BASE MODEL]")
        base_resp = generate(base_model, base_tokenizer, prompt, "BASE")
        print(f"  {base_resp}\n")

        print("  [FINE-TUNED MODEL]")
        ft_resp = generate(ft_model, ft_tokenizer, prompt, "FINE-TUNED")
        print(f"  {ft_resp}\n")

        results.append({
            "prompt": prompt,
            "base": base_resp,
            "finetuned": ft_resp,
        })

    # ── Save results to text file ────────────────────────────
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "comparison_results.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("BASE vs FINE-TUNED: Conversational American English\n")
        f.write("=" * 65 + "\n\n")
        for i, r in enumerate(results, 1):
            f.write(f"PROMPT {i}: {r['prompt']}\n")
            f.write("-" * 65 + "\n")
            f.write(f"BASE MODEL:\n{r['base']}\n\n")
            f.write(f"FINE-TUNED MODEL:\n{r['finetuned']}\n")
            f.write("=" * 65 + "\n\n")

    print(f"\n{DIVIDER}")
    print(f"  Results saved to: {out_path}")
    print(DIVIDER)


if __name__ == "__main__":
    main()
