"""
Extract text from the Conversational American English PDF and prepare
training data for QLoRA fine-tuning.

Outputs a JSONL file where each line is {"text": "..."} containing
a conversational chunk suitable for causal language model training.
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


PDF_PATH = r"C:\Users\comed\Desktop\Conversational-American-English-learnenglish-team.com_.pdf"
OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "training_data.jsonl")

# Minimum characters for a chunk to be considered valid training data
MIN_CHUNK_LENGTH = 50


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract all text from the PDF."""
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
    """Clean extracted text: fix whitespace, remove artifacts."""
    # Remove excessive whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Remove page numbers (standalone numbers on a line)
    text = re.sub(r'^\s*\d{1,3}\s*$', '', text, flags=re.MULTILINE)
    # Remove common PDF header/footer artifacts
    text = re.sub(r'(?i)learnenglish[-\s]*team\.com', '', text)
    # Fix multiple spaces
    text = re.sub(r'[ \t]{2,}', ' ', text)
    # Strip leading/trailing whitespace per line
    lines = [line.strip() for line in text.split('\n')]
    text = '\n'.join(lines)
    # Remove excessive blank lines again after cleaning
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def split_into_conversational_chunks(text: str) -> list[str]:
    """
    Split the text into conversational training chunks.
    
    Strategy:
    1. Try to split by conversation/dialogue markers (e.g., numbered dialogues,
       speaker labels like "A:", "B:", dashes)
    2. Fall back to paragraph-based splitting
    3. Each chunk should be self-contained enough for training
    """
    chunks = []
    
    # First, try splitting by double newlines (paragraphs/sections)
    sections = re.split(r'\n\n+', text)
    
    current_chunk = ""
    for section in sections:
        section = section.strip()
        if not section:
            continue
        
        # Check if this looks like a new conversation/topic header
        is_header = (
            len(section) < 100 and
            (section.isupper() or
             re.match(r'^\d+[\.\)]\s', section) or
             re.match(r'^(Chapter|Section|Unit|Lesson|Part)\s', section, re.IGNORECASE))
        )
        
        if is_header and current_chunk:
            # Save current chunk and start new one with header
            if len(current_chunk) >= MIN_CHUNK_LENGTH:
                chunks.append(current_chunk.strip())
            current_chunk = section + "\n\n"
        else:
            # Add to current chunk
            if current_chunk:
                current_chunk += section + "\n\n"
            else:
                current_chunk = section + "\n\n"
            
            # If chunk is getting long, save it and start fresh
            if len(current_chunk) > 1500:
                if len(current_chunk) >= MIN_CHUNK_LENGTH:
                    chunks.append(current_chunk.strip())
                current_chunk = ""
    
    # Don't forget the last chunk
    if current_chunk and len(current_chunk) >= MIN_CHUNK_LENGTH:
        chunks.append(current_chunk.strip())
    
    return chunks


def format_for_training(chunks: list[str]) -> list[dict]:
    """Format chunks as training samples for causal LM fine-tuning."""
    samples = []
    for chunk in chunks:
        # Wrap each chunk with a clear instruction format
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
    print(f"Reading PDF: {PDF_PATH}")
    if not os.path.exists(PDF_PATH):
        print(f"ERROR: PDF not found at {PDF_PATH}")
        sys.exit(1)
    
    # Extract text
    raw_text = extract_text_from_pdf(PDF_PATH)
    print(f"Extracted {len(raw_text)} characters of raw text")
    
    # Clean text
    cleaned_text = clean_text(raw_text)
    print(f"Cleaned text: {len(cleaned_text)} characters")
    
    # Split into chunks
    chunks = split_into_conversational_chunks(cleaned_text)
    print(f"Created {len(chunks)} conversational chunks")
    
    # Format for training
    samples = format_for_training(chunks)
    
    # Write JSONL
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')
    
    print(f"\nSaved {len(samples)} training samples to: {OUTPUT_PATH}")
    
    # Print a preview
    if samples:
        print("\n--- Preview of first sample ---")
        preview = samples[0]["text"][:500]
        print(preview)
        print("...")
    
    # Print stats
    total_tokens_estimate = sum(len(s["text"].split()) for s in samples)
    print(f"\nEstimated total words: {total_tokens_estimate}")
    print(f"Average words per sample: {total_tokens_estimate // len(samples) if samples else 0}")


if __name__ == "__main__":
    main()
