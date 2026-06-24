"""
Extract text from additional PDFs and prepare training data
for continued QLoRA fine-tuning.
"""

import json
import re
import sys
import os

try:
    import fitz  # PyMuPDF
except ImportError:
    print("ERROR: PyMuPDF not installed. Run: pip install PyMuPDF")
    sys.exit(1)


PDF_PATHS = [
    r"C:\Users\comed\Desktop\-5312.pdf",
    r"C:\Users\comed\Desktop\b_dialogues_everyday_conversations_english_lo_0.pdf",
]

OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "training_data_round2.jsonl")
MIN_CHUNK_LENGTH = 50


def extract_text_from_pdf(pdf_path: str) -> str:
    doc = fitz.open(pdf_path)
    full_text = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text")
        if text.strip():
            full_text.append(text)
    doc.close()
    return "\n".join(full_text)


def clean_text(text: str) -> str:
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'^\s*\d{1,3}\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'(?i)learnenglish[-\s]*team\.com', '', text)
    text = re.sub(r'[ \t]{2,}', ' ', text)
    lines = [line.strip() for line in text.split('\n')]
    text = '\n'.join(lines)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def split_into_conversational_chunks(text: str) -> list[str]:
    chunks = []
    sections = re.split(r'\n\n+', text)
    current_chunk = ""

    for section in sections:
        section = section.strip()
        if not section:
            continue

        is_header = (
            len(section) < 100 and
            (section.isupper() or
             re.match(r'^\d+[\.\)]\s', section) or
             re.match(r'^(Chapter|Section|Unit|Lesson|Part|Dialogue)\s', section, re.IGNORECASE))
        )

        if is_header and current_chunk:
            if len(current_chunk) >= MIN_CHUNK_LENGTH:
                chunks.append(current_chunk.strip())
            current_chunk = section + "\n\n"
        else:
            if current_chunk:
                current_chunk += section + "\n\n"
            else:
                current_chunk = section + "\n\n"

            if len(current_chunk) > 1500:
                if len(current_chunk) >= MIN_CHUNK_LENGTH:
                    chunks.append(current_chunk.strip())
                current_chunk = ""

    if current_chunk and len(current_chunk) >= MIN_CHUNK_LENGTH:
        chunks.append(current_chunk.strip())

    return chunks


def format_for_training(chunks: list[str]) -> list[dict]:
    samples = []
    for chunk in chunks:
        formatted_text = (
            "<|im_start|>system\n"
            "You are a helpful English language tutor specializing in conversational American English.\n"
            "<|im_end|>\n"
            "<|im_start|>user\n"
            "Teach me conversational American English with examples.\n"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
            f"{chunk}\n"
            "<|im_end|>"
        )
        samples.append({"text": formatted_text})
    return samples


def main():
    all_chunks = []

    for pdf_path in PDF_PATHS:
        print(f"\nReading PDF: {pdf_path}")
        if not os.path.exists(pdf_path):
            print(f"  ERROR: PDF not found at {pdf_path}")
            continue

        raw_text = extract_text_from_pdf(pdf_path)
        print(f"  Extracted {len(raw_text)} characters")

        cleaned_text = clean_text(raw_text)
        print(f"  Cleaned: {len(cleaned_text)} characters")

        chunks = split_into_conversational_chunks(cleaned_text)
        print(f"  Created {len(chunks)} chunks")
        all_chunks.extend(chunks)

    print(f"\nTotal chunks from all PDFs: {len(all_chunks)}")

    samples = format_for_training(all_chunks)

    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

    print(f"Saved {len(samples)} training samples to: {OUTPUT_PATH}")

    total_words = sum(len(s["text"].split()) for s in samples)
    print(f"Estimated total words: {total_words}")
    print(f"Average words per sample: {total_words // len(samples) if samples else 0}")


if __name__ == "__main__":
    main()
