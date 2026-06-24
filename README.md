# Qwen2-0.5B QLoRA Fine-Tuning for Conversational American English

This repository contains the complete code, datasets, and reports for fine-tuning the `Qwen/Qwen2-0.5B` model on conversational American English using QLoRA.

## 🚀 Project Overview
- **Base Model:** `Qwen/Qwen2-0.5B`
- **Method:** QLoRA (4-bit quantization, rank 16)
- **Data:** 3 PDFs containing conversational American English (284 conversational chunks total)
- **Hardware:** NVIDIA GTX 1650 (4GB VRAM)

The training was performed in two rounds to incrementally add knowledge from different PDFs while remaining strictly within the 4GB VRAM limit.

## 📂 Repository Structure
- `extract_pdf.py` & `extract_pdf_round2.py`: Scripts to parse PDFs and chunk them into Qwen's ChatML format.
- `finetune_qlora.py` & `finetune_qlora_round2.py`: The training scripts using `trl` and `peft`.
- `publish_to_hf.py`: Script to automatically publish the fine-tuned model to the Hugging Face Hub.
- `generate_report.py`: Script that generates the detailed PDF report.
- `compare_models.py`: A script to run side-by-side prompt comparisons between the base model and the fine-tuned model.
- `training_data.jsonl` & `training_data_round2.jsonl`: The extracted training data.
- `QLoRA_Finetuning_Report_Qwen2-0.5B.pdf`: Comprehensive project report with training metrics and comparison results.
- `qwen2-0.5b-qlora-conversational-english-v2/`: The final LoRA adapter weights.

## 🔗 Hugging Face Model
The final model is published and available for inference at:
**[Rut-ai/Qwen2-0.5B-QLoRA-Conversational-English](https://huggingface.co/Rut-ai/Qwen2-0.5B-QLoRA-Conversational-English)**

## 📊 Results Summary
The fine-tuned model was tested against the base model on 5 conversational prompts. The fine-tuned model completely eliminated the base model's tendency to hallucinate math problems and NLI tasks mid-response, remaining consistently on topic and adopting an appropriate conversational tutor tone. See the PDF report for full details.
