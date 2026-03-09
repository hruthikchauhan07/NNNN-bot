#!/usr/bin/env python3
"""
Step 4: Build fine-tuning training data from processed templates and clauses.

Usage:
    python scripts/build_training_data.py

Reads data/processed/templates.jsonl and data/processed/clauses.jsonl
Outputs data/training/train.jsonl and data/training/eval.jsonl

Creates instruction-response pairs for fine-tuning:
  - Full NDA generation (from template)
  - Section-specific generation (from clauses)
  - Variation generation (randomized parties, purposes etc.)
"""

import json
import random
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
TEMPLATES_JSONL = BASE_DIR / "data" / "processed" / "templates.jsonl"
CLAUSES_JSONL = BASE_DIR / "data" / "processed" / "clauses.jsonl"
TRAIN_FILE = BASE_DIR / "data" / "training" / "train.jsonl"
EVAL_FILE = BASE_DIR / "data" / "training" / "eval.jsonl"

# ---- Variation data for generating diverse training pairs ----

INDIAN_COMPANIES = [
    "Rosh AI Pvt. Ltd.", "Citriot Solutions LLP", "TechVision India Pvt. Ltd.",
    "DataMind Labs LLP", "NexGen Systems Pvt. Ltd.", "Infosys Technologies",
    "CloudNine Solutions", "QuantumEdge Analytics", "GreenByte Technologies",
    "InnovateTech Systems", "DigiCraft Solutions", "AeroMind Robotics",
    "SmartBuild Construction", "MedTech Innovations", "FinServe India Pvt. Ltd.",
    "AgroTech Solutions", "EduVerse Technologies", "CyberShield Security",
    "LogiFlow Systems", "BioGenesis Labs", "SpaceAge Computing",
    "TrueNorth Analytics", "PharmaCore Research", "SolarGrid Energy",
]

PURPOSES = [
    "development of autonomous vehicle systems including ML models and algorithms",
    "joint research and development of AI-powered healthcare diagnostics",
    "cloud infrastructure partnership and data migration services",
    "software licensing and technical integration project",
    "merger and acquisition due diligence proceedings",
    "financial technology collaboration for digital payment systems",
    "consulting engagement for enterprise software implementation",
    "real estate development and construction project management",
    "pharmaceutical research collaboration and clinical trial data sharing",
    "cybersecurity assessment and penetration testing services",
    "manufacturing process optimization using IoT sensors",
    "educational technology platform development partnership",
    "renewable energy project feasibility study",
    "joint venture for e-commerce marketplace development",
    "supply chain management system integration",
]

ADDRESSES = [
    "Bengaluru, Karnataka 560001, India",
    "Mumbai, Maharashtra 400001, India",
    "Hyderabad, Telangana 500001, India",
    "Chennai, Tamil Nadu 600001, India",
    "Pune, Maharashtra 411001, India",
    "New Delhi 110001, India",
    "Kochi, Kerala 682001, India",
    "Ahmedabad, Gujarat 380001, India",
    "Kolkata, West Bengal 700001, India",
    "Jaipur, Rajasthan 302001, India",
    "Gurugram, Haryana 122001, India",
    "Noida, Uttar Pradesh 201301, India",
]

JURISDICTIONS = [
    "State of Karnataka, India",
    "State of Maharashtra, India",
    "State of Kerala, India",
    "State of Tamil Nadu, India",
    "State of Telangana, India",
    "India",
]

DURATIONS = ["1", "2", "3", "5"]

SIGNATORY_NAMES = [
    ("Rajesh Kumar", "Managing Director"),
    ("Priya Sharma", "Chief Executive Officer"),
    ("Arjun Nair", "Chief Technology Officer"),
    ("Deepika Patel", "Vice President, Legal"),
    ("Vikram Singh", "Director of Operations"),
    ("Ananya Iyer", "Head of Business Development"),
    ("Suresh Menon", "General Counsel"),
    ("Kavitha Rao", "Chief Operating Officer"),
]


def create_full_nda_instruction(nda_type, purpose, party_a, party_b, duration, jurisdiction):
    """Create an instruction for generating a full NDA."""
    instruction = (
        f"Generate a professional {nda_type} Non-Disclosure Agreement.\n\n"
        f"Disclosing Party: {party_a}\n"
        f"Receiving Party: {party_b}\n"
        f"Purpose: {purpose}\n"
        f"Duration: {duration} years\n"
        f"Jurisdiction: {jurisdiction}\n\n"
        "Requirements:\n"
        "- Professional legal formatting with numbered clauses\n"
        "- Include: Definitions, Obligations, Exclusions, Term, Termination, "
        "IP Rights, Remedies, Governing Law, Signatures\n"
        "- Use formal legal language appropriate for Indian jurisdiction\n"
        "- Include signature blocks for both parties"
    )
    return instruction


def create_clause_instruction(clause):
    """Create an instruction for generating a specific clause."""
    instruction = (
        f"Generate a professional {clause['section_type'].replace('_', ' ')} "
        f"clause for a {clause['nda_type']} NDA.\n\n"
        f"Category: {clause.get('category', 'general')}\n"
        "Requirements:\n"
        "- Professional legal language\n"
        "- Numbered sub-clauses where appropriate\n"
        "- Industry-standard terms and conditions"
    )
    return instruction


def generate_training_pairs(templates, clauses, variations_per_template=5):
    """Generate all training pairs."""
    pairs = []

    # --- Type 1: Full NDA generation pairs ---
    print("Generating full NDA pairs...")
    for template in templates:
        # Original pair
        pairs.append({
            "type": "full_nda",
            "instruction": create_full_nda_instruction(
                template["nda_type"],
                "business collaboration",
                "Party A",
                "Party B",
                "2",
                "India"
            ),
            "response": template["text"],
            "nda_type": template["nda_type"],
            "category": template.get("category", "general"),
        })

        # Variations with random Indian companies, addresses etc.
        for _ in range(variations_per_template):
            party_a = random.choice(INDIAN_COMPANIES)
            party_b = random.choice([c for c in INDIAN_COMPANIES if c != party_a])
            purpose = random.choice(PURPOSES)
            duration = random.choice(DURATIONS)
            jurisdiction = random.choice(JURISDICTIONS)

            # Replace placeholders in template text with variation values
            response = template["text"]
            response = re.sub(r'\{\{party_a_name\}\}', party_a, response)
            response = re.sub(r'\{\{party_b_name\}\}', party_b, response)
            response = re.sub(r'\{\{purpose[^}]*\}\}', purpose, response)
            response = re.sub(r'\{\{duration[^}]*\}\}', f"{duration} years", response)
            response = re.sub(r'\{\{jurisdiction[^}]*\}\}', jurisdiction, response)
            response = re.sub(r'\{\{governing_law[^}]*\}\}', jurisdiction, response)

            pairs.append({
                "type": "full_nda",
                "instruction": create_full_nda_instruction(
                    template["nda_type"], purpose,
                    party_a, party_b, duration, jurisdiction
                ),
                "response": response,
                "nda_type": template["nda_type"],
                "category": template.get("category", "general"),
            })

    # --- Type 2: Section/clause generation pairs ---
    print("Generating clause pairs...")
    for clause in clauses:
        if clause["char_count"] > 50:  # Skip tiny clauses
            pairs.append({
                "type": "clause",
                "instruction": create_clause_instruction(clause),
                "response": clause["text"],
                "nda_type": clause["nda_type"],
                "category": clause.get("category", "general"),
                "section_type": clause["section_type"],
            })

    return pairs


def split_train_eval(pairs, eval_ratio=0.15):
    """Split into train and eval sets."""
    random.shuffle(pairs)
    split_idx = int(len(pairs) * (1 - eval_ratio))
    return pairs[:split_idx], pairs[split_idx:]


def run():
    # Load templates
    templates = []
    if TEMPLATES_JSONL.exists():
        with open(TEMPLATES_JSONL) as f:
            for line in f:
                if line.strip():
                    templates.append(json.loads(line))
    print(f"Loaded {len(templates)} templates")

    # Load clauses
    clauses = []
    if CLAUSES_JSONL.exists():
        with open(CLAUSES_JSONL) as f:
            for line in f:
                if line.strip():
                    clauses.append(json.loads(line))
    print(f"Loaded {len(clauses)} clauses")

    if not templates:
        print("\nNo templates found! Run these first:")
        print("  python scripts/ingest_existing_templates.py")
        print("  python scripts/extract_pdf.py  (if you have PDFs)")
        return

    # Generate pairs
    variations = 5 if len(templates) < 50 else 3  # More variations if fewer templates
    pairs = generate_training_pairs(templates, clauses, variations_per_template=variations)
    print(f"\nGenerated {len(pairs)} total training pairs")

    # Split
    train, eval_data = split_train_eval(pairs)

    # Save
    TRAIN_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(TRAIN_FILE, "w", encoding="utf-8") as f:
        for pair in train:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")

    with open(EVAL_FILE, "w", encoding="utf-8") as f:
        for pair in eval_data:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")

    print(f"\nTrain set: {len(train)} pairs -> {TRAIN_FILE}")
    print(f"Eval set:  {len(eval_data)} pairs -> {EVAL_FILE}")

    # Breakdown
    from collections import Counter
    type_counts = Counter(p["type"] for p in train)
    nda_counts = Counter(p["nda_type"] for p in train)
    print(f"\nTraining data breakdown:")
    print(f"  By type: {dict(type_counts)}")
    print(f"  By NDA type: {dict(nda_counts)}")


if __name__ == "__main__":
    run()
