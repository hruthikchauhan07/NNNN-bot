#!/usr/bin/env python3
"""
Step 2: Ingest existing .txt templates into the processed JSONL.

Usage:
    python scripts/ingest_existing_templates.py

Reads your existing 20 templates from templates/ directory
and adds them to data/processed/templates.jsonl
"""

import json
import os
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = BASE_DIR / "templates"
JSONL_FILE = BASE_DIR / "data" / "processed" / "templates.jsonl"


def detect_nda_type(text):
    text_lower = text.lower()
    if "mutual" in text_lower or "bilateral" in text_lower:
        return "mutual"
    if "party a" in text_lower and "party b" in text_lower:
        return "mutual"
    return "unilateral"


def detect_category(text, filename):
    combined = (text + " " + filename).lower()
    categories = {
        "technology": ["technology", "software", "tech", "digital", "saas"],
        "healthcare": ["health", "medical", "pharma", "hipaa"],
        "finance": ["financial", "banking", "investment", "securities"],
        "employment": ["employment", "employee", "employer"],
        "real_estate": ["real estate", "property", "construction"],
        "consulting": ["consulting", "consultant", "advisory"],
        "manufacturing": ["manufacturing", "industrial", "production"],
        "merger": ["merger", "acquisition", "m&a", "due diligence"],
        "startup": ["startup", "accelerator", "incubator", "venture"],
        "licensing": ["licensing", "license", "licensor", "licensee"],
        "research": ["research", "academic", "university"],
        "government": ["government", "federal", "public sector"],
    }
    for cat, keywords in categories.items():
        if any(kw in combined for kw in keywords):
            return cat
    return "general"


def ingest():
    if not TEMPLATES_DIR.exists():
        print(f"Templates directory not found: {TEMPLATES_DIR}")
        return

    txt_files = sorted(TEMPLATES_DIR.glob("*.txt"))
    if not txt_files:
        print("No .txt templates found.")
        return

    JSONL_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Check existing IDs to avoid duplicates
    existing_ids = set()
    if JSONL_FILE.exists():
        with open(JSONL_FILE, "r") as f:
            for line in f:
                if line.strip():
                    existing_ids.add(json.loads(line).get("id", ""))

    results = []
    for txt_path in txt_files:
        template_id = txt_path.stem
        if template_id in existing_ids:
            print(f"  SKIP (already exists): {template_id}")
            continue

        text = txt_path.read_text(encoding="utf-8").strip()
        if len(text) < 100:
            print(f"  SKIP (too short): {template_id}")
            continue

        nda_type = detect_nda_type(text)
        category = detect_category(text, template_id)

        results.append({
            "id": template_id,
            "filename": txt_path.name,
            "source": "txt",
            "nda_type": nda_type,
            "category": category,
            "char_count": len(text),
            "text": text,
        })
        print(f"  OK: {template_id} ({nda_type}, {category}, {len(text)} chars)")

    # Append to JSONL
    with open(JSONL_FILE, "a", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nIngested: {len(results)} templates")
    print(f"Saved to: {JSONL_FILE}")

    # Show summary
    all_records = []
    with open(JSONL_FILE, "r") as f:
        for line in f:
            if line.strip():
                all_records.append(json.loads(line))
    print(f"Total templates in JSONL: {len(all_records)}")

    # Category breakdown
    from collections import Counter
    cats = Counter(r["category"] for r in all_records)
    types = Counter(r["nda_type"] for r in all_records)
    print(f"By type: {dict(types)}")
    print(f"By category: {dict(cats)}")


if __name__ == "__main__":
    ingest()
