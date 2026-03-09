#!/usr/bin/env python3
"""
Step 1: Extract text from PDF NDAs.

Usage:
    python scripts/extract_pdf.py

Reads all PDFs from data/raw_templates/pdf/
Outputs cleaned text to data/raw_templates/txt/
Also appends to data/processed/templates.jsonl
"""

import json
import os
import re
import sys

try:
    import pdfplumber
except ImportError:
    print("ERROR: pdfplumber not installed. Run:")
    print("  pip install pdfplumber")
    sys.exit(1)

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PDF_DIR = BASE_DIR / "data" / "raw_templates" / "pdf"
TXT_DIR = BASE_DIR / "data" / "raw_templates" / "txt"
JSONL_FILE = BASE_DIR / "data" / "processed" / "templates.jsonl"


def extract_pdf(pdf_path):
    """Extract text from a single PDF file."""
    with pdfplumber.open(pdf_path) as pdf:
        pages = []
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages.append(text.strip())
        return "\n\n".join(pages)


def clean_text(text):
    """Basic cleanup of extracted text."""
    # Fix common PDF extraction artifacts
    text = re.sub(r'\s+\n', '\n', text)         # trailing whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)       # excessive blank lines
    text = re.sub(r'(\w)-\n(\w)', r'\1\2', text)  # hyphenated line breaks
    return text.strip()


def detect_nda_type(text):
    """Detect if NDA is mutual or unilateral."""
    text_lower = text.lower()
    if "mutual" in text_lower or "bilateral" in text_lower:
        return "mutual"
    if "party a" in text_lower and "party b" in text_lower:
        return "mutual"
    return "unilateral"


def detect_category(text, filename):
    """Detect NDA category from content or filename."""
    combined = (text + " " + filename).lower()
    categories = {
        "technology": ["technology", "software", "tech", "digital", "saas", "api"],
        "healthcare": ["health", "medical", "pharma", "hipaa", "patient"],
        "finance": ["financial", "banking", "investment", "fund", "securities"],
        "employment": ["employment", "employee", "employer", "hire", "staff"],
        "real_estate": ["real estate", "property", "construction", "lease"],
        "consulting": ["consulting", "consultant", "advisory"],
        "manufacturing": ["manufacturing", "industrial", "production"],
        "merger": ["merger", "acquisition", "m&a", "due diligence"],
    }
    for cat, keywords in categories.items():
        if any(kw in combined for kw in keywords):
            return cat
    return "general"


def process_all_pdfs():
    """Process all PDFs and save as text + JSONL."""
    if not PDF_DIR.exists():
        print(f"No PDF directory found at: {PDF_DIR}")
        print("Please create it and add your PDF NDAs there.")
        return

    pdf_files = list(PDF_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in {PDF_DIR}")
        print("Add your NDA PDFs there and run this script again.")
        return

    TXT_DIR.mkdir(parents=True, exist_ok=True)
    JSONL_FILE.parent.mkdir(parents=True, exist_ok=True)

    results = []
    for pdf_path in sorted(pdf_files):
        print(f"Processing: {pdf_path.name} ... ", end="")
        try:
            raw_text = extract_pdf(pdf_path)
            if not raw_text or len(raw_text) < 100:
                print("SKIPPED (too short or empty)")
                continue

            cleaned = clean_text(raw_text)
            nda_type = detect_nda_type(cleaned)
            category = detect_category(cleaned, pdf_path.stem)

            # Save as .txt
            txt_path = TXT_DIR / f"{pdf_path.stem}.txt"
            txt_path.write_text(cleaned, encoding="utf-8")

            # Collect for JSONL
            results.append({
                "id": pdf_path.stem,
                "filename": pdf_path.name,
                "source": "pdf",
                "nda_type": nda_type,
                "category": category,
                "char_count": len(cleaned),
                "text": cleaned,
            })
            print(f"OK ({nda_type}, {category}, {len(cleaned)} chars)")

        except Exception as e:
            print(f"ERROR: {e}")

    # Append to JSONL
    with open(JSONL_FILE, "a", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n{'='*50}")
    print(f"Processed: {len(results)} PDFs")
    print(f"Text files saved to: {TXT_DIR}")
    print(f"JSONL appended to: {JSONL_FILE}")


if __name__ == "__main__":
    process_all_pdfs()
