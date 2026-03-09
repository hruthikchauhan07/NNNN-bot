#!/usr/bin/env python3
"""
Step 3: Extract individual clauses from NDA templates.

Usage:
    python scripts/extract_clauses.py

Reads data/processed/templates.jsonl
Outputs data/processed/clauses.jsonl with individual clauses
"""

import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
TEMPLATES_JSONL = BASE_DIR / "data" / "processed" / "templates.jsonl"
CLAUSES_JSONL = BASE_DIR / "data" / "processed" / "clauses.jsonl"

# Common NDA section headings to look for
SECTION_PATTERNS = [
    r"(?:^|\n)\s*(?:\d+\.?\s*)?(?:ARTICLE\s+\w+[:\s]*)?DEFINITIONS?\b",
    r"(?:^|\n)\s*(?:\d+\.?\s*)?CONFIDENTIAL\s+INFORMATION\b",
    r"(?:^|\n)\s*(?:\d+\.?\s*)?OBLIGATIONS?\b",
    r"(?:^|\n)\s*(?:\d+\.?\s*)?EXCLUSIONS?\b",
    r"(?:^|\n)\s*(?:\d+\.?\s*)?EXCEPTIONS?\b",
    r"(?:^|\n)\s*(?:\d+\.?\s*)?(?:TERM|DURATION)\b",
    r"(?:^|\n)\s*(?:\d+\.?\s*)?TERMINATION\b",
    r"(?:^|\n)\s*(?:\d+\.?\s*)?(?:INTELLECTUAL\s+PROPERTY|IP\s+RIGHTS)\b",
    r"(?:^|\n)\s*(?:\d+\.?\s*)?(?:NON[- ]?COMPETE|NON[- ]?SOLICITATION)\b",
    r"(?:^|\n)\s*(?:\d+\.?\s*)?(?:INDEMNIFICATION|INDEMNITY)\b",
    r"(?:^|\n)\s*(?:\d+\.?\s*)?(?:REMEDIES|INJUNCTIVE\s+RELIEF)\b",
    r"(?:^|\n)\s*(?:\d+\.?\s*)?(?:GOVERNING\s+LAW|JURISDICTION)\b",
    r"(?:^|\n)\s*(?:\d+\.?\s*)?(?:DISPUTE\s+RESOLUTION|ARBITRATION)\b",
    r"(?:^|\n)\s*(?:\d+\.?\s*)?MISCELLANEOUS\b",
    r"(?:^|\n)\s*(?:\d+\.?\s*)?(?:RETURN|DESTRUCTION)\s+OF\b",
    r"(?:^|\n)\s*(?:\d+\.?\s*)?(?:SIGNATURES?|IN\s+WITNESS)\b",
    r"(?:^|\n)\s*(?:\d+\.?\s*)?(?:ENTIRE\s+AGREEMENT)\b",
    r"(?:^|\n)\s*(?:\d+\.?\s*)?(?:AMENDMENT|MODIFICATION)\b",
    r"(?:^|\n)\s*(?:\d+\.?\s*)?(?:ASSIGNMENT)\b",
    r"(?:^|\n)\s*(?:\d+\.?\s*)?(?:SEVERABILITY)\b",
    r"(?:^|\n)\s*(?:\d+\.?\s*)?(?:WAIVER)\b",
    r"(?:^|\n)\s*(?:\d+\.?\s*)?(?:NOTICES?)\b",
    r"(?:^|\n)\s*(?:\d+\.?\s*)?(?:DATA\s+PROTECTION|PRIVACY)\b",
]

# Simplified section name mapping
SECTION_NAMES = {
    "DEFINITION": "definitions",
    "CONFIDENTIAL": "confidential_information",
    "OBLIGATION": "obligations",
    "EXCLUSION": "exclusions",
    "EXCEPTION": "exclusions",
    "TERM": "term_and_duration",
    "DURATION": "term_and_duration",
    "TERMINATION": "termination",
    "INTELLECTUAL": "intellectual_property",
    "IP RIGHTS": "intellectual_property",
    "NON-COMPETE": "non_compete",
    "NON COMPETE": "non_compete",
    "NON-SOLICITATION": "non_solicitation",
    "INDEMNIFICATION": "indemnification",
    "INDEMNITY": "indemnification",
    "REMEDIES": "remedies",
    "INJUNCTIVE": "remedies",
    "GOVERNING": "governing_law",
    "JURISDICTION": "governing_law",
    "DISPUTE": "dispute_resolution",
    "ARBITRATION": "dispute_resolution",
    "MISCELLANEOUS": "miscellaneous",
    "RETURN": "return_of_materials",
    "DESTRUCTION": "return_of_materials",
    "SIGNATURE": "signatures",
    "WITNESS": "signatures",
    "ENTIRE": "entire_agreement",
    "AMENDMENT": "amendment",
    "MODIFICATION": "amendment",
    "ASSIGNMENT": "assignment",
    "SEVERABILITY": "severability",
    "WAIVER": "waiver",
    "NOTICE": "notices",
    "DATA PROTECTION": "data_protection",
    "PRIVACY": "data_protection",
}


def classify_section(header_text):
    """Map a section header to a standardized section name."""
    header_upper = header_text.upper().strip()
    for keyword, section_name in SECTION_NAMES.items():
        if keyword in header_upper:
            return section_name
    return "other"


def extract_sections(text):
    """Split NDA text into sections using regex patterns."""
    # Find all section headers and their positions
    headers = []
    for pattern in SECTION_PATTERNS:
        for match in re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE):
            headers.append((match.start(), match.group().strip()))

    # Sort by position
    headers.sort(key=lambda x: x[0])

    # Remove duplicates that are too close together
    filtered = []
    for pos, header in headers:
        if not filtered or pos - filtered[-1][0] > 50:
            filtered.append((pos, header))
    headers = filtered

    if not headers:
        return []

    # Extract text between consecutive headers
    sections = []
    for i in range(len(headers)):
        start = headers[i][0]
        end = headers[i + 1][0] if i + 1 < len(headers) else len(text)
        section_text = text[start:end].strip()

        # Skip very short sections
        if len(section_text) < 30:
            continue

        section_name = classify_section(headers[i][1])
        sections.append({
            "header": headers[i][1].strip(),
            "section_type": section_name,
            "text": section_text,
            "char_count": len(section_text),
        })

    return sections


def run():
    if not TEMPLATES_JSONL.exists():
        print(f"No templates JSONL found: {TEMPLATES_JSONL}")
        print("Run scripts/ingest_existing_templates.py first.")
        return

    templates = []
    with open(TEMPLATES_JSONL, "r") as f:
        for line in f:
            if line.strip():
                templates.append(json.loads(line))

    print(f"Processing {len(templates)} templates...")

    all_clauses = []
    clause_id = 0
    for template in templates:
        sections = extract_sections(template["text"])
        for section in sections:
            clause_id += 1
            all_clauses.append({
                "id": f"clause_{clause_id:04d}",
                "template_id": template["id"],
                "nda_type": template["nda_type"],
                "category": template.get("category", "general"),
                "section_type": section["section_type"],
                "header": section["header"],
                "text": section["text"],
                "char_count": section["char_count"],
            })

        print(f"  {template['id']}: {len(sections)} sections extracted")

    # Save clauses
    CLAUSES_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with open(CLAUSES_JSONL, "w", encoding="utf-8") as f:
        for clause in all_clauses:
            f.write(json.dumps(clause, ensure_ascii=False) + "\n")

    print(f"\n{'='*50}")
    print(f"Total clauses extracted: {len(all_clauses)}")
    print(f"Saved to: {CLAUSES_JSONL}")

    # Section type breakdown
    from collections import Counter
    section_counts = Counter(c["section_type"] for c in all_clauses)
    print("\nClauses by section type:")
    for section, count in section_counts.most_common():
        print(f"  {section}: {count}")


if __name__ == "__main__":
    run()
