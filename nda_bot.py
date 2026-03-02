# nda_bot.py
# Terminal-based RAG NDA Generator (Gemini + FAISS + SentenceTransformers + PDF export)

import os
import json
import time
import re
import requests
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from datetime import date

#ollama model
MODEL_NAME = "llama3.1:latest"
OLLAMA_URL = "http://localhost:11434/api/generate"

# --------- Knowledge base (RAG) ----------
CLAUSE_FILE = "nda_clauses.json"

DEFAULT_CLAUSES = [
    {"id": "definitions", "text": "Confidential Information means all non-public business, technical, and financial information disclosed by the Disclosing Party."},
    {"id": "obligations", "text": "The Receiving Party shall not disclose or use the Confidential Information except for the agreed Purpose."},
    {"id": "exclusions", "text": "Confidential Information does not include information that is public, already known, or independently developed."},
    {"id": "term", "text": "This Agreement shall remain valid for the specified duration unless terminated earlier."},
    {"id": "termination", "text": "Upon termination, all confidential materials must be returned or destroyed."},
    {"id": "jurisdiction", "text": "This Agreement shall be governed by the laws of the specified jurisdiction."},
    {"id": "non_compete", "text": "The Receiving Party agrees not to compete directly using the confidential information."},
    {"id": "non_solicit", "text": "The Receiving Party agrees not to solicit employees or clients of the Disclosing Party."},
    {"id": "ip", "text": "All intellectual property remains the exclusive property of the Disclosing Party."}
]

def ensure_clause_file():
    if not os.path.exists(CLAUSE_FILE):
        with open(CLAUSE_FILE, "w") as f:
            json.dump(DEFAULT_CLAUSES, f, indent=2)

def load_clauses():
    ensure_clause_file()
    with open(CLAUSE_FILE) as f:
        return json.load(f)

# --------- Embedding + FAISS ----------
class VectorStore:
    def __init__(self, texts):
        self.texts = texts
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        embs = self.model.encode(self.texts)
        self.index = faiss.IndexFlatL2(len(embs[0]))
        self.index.add(np.array(embs))

    def retrieve(self, query, k=3):
        q_emb = self.model.encode([query])
        D, I = self.index.search(np.array(q_emb), k)
        return [self.texts[i] for i in I[0]]

# --------- State ----------
def default_state():
    return {
        "disclosing_party": "",
        "disclosing_address": "",
        "receiving_party": "",
        "receiving_address": "",
        "purpose": "",
        "duration": "",
        "jurisdiction": "",
        "nda_type": "unilateral",  # unilateral or mutual
        "effective_date": str(date.today()),
        "signatory_disclosing_name": "",
        "signatory_disclosing_title": "",
        "signatory_receiving_name": "",
        "signatory_receiving_title": "",
        "clauses": []  # e.g., ["non_compete", "non_solicit", "ip"]
    }

REQUIRED_FIELDS = [
    "disclosing_party",
    "receiving_party",
    "purpose",
    "duration",
    "jurisdiction",
    "nda_type"
]

# --------- Prompt builder ----------
def build_prompt(state, retrieved_chunks):
    context = "\n".join(retrieved_chunks)
    return f"""
Draft a complete Non-Disclosure Agreement.

Reference clauses:
{context}

DETAILS:
Disclosing Party: {state['disclosing_party']}
Disclosing Address: {state['disclosing_address']}
Receiving Party: {state['receiving_party']}
Receiving Address: {state['receiving_address']}
Agreement Type: {state['nda_type']}
Purpose: {state['purpose']}
Duration: {state['duration']} years
Governing Law: {state['jurisdiction']}
Effective Date: {state['effective_date']}

SIGNATORIES:
Disclosing Party Signatory Name: {state['signatory_disclosing_name']}
Disclosing Party Signatory Title: {state['signatory_disclosing_title']}
Receiving Party Signatory Name: {state['signatory_receiving_name']}
Receiving Party Signatory Title: {state['signatory_receiving_title']}

STRICT FORMATTING RULES:
- Plain text only. NO markdown symbols (** # _ *).
- Uppercase section headings.
- Numbered clauses (1., 1.1, 1.2, ...).
- Clear paragraphs and spacing.
- Include sections: DEFINITIONS, OBLIGATIONS, EXCLUSIONS, TERM, TERMINATION, JURISDICTION, MISCELLANEOUS, SIGNATURES.
- Keep professional legal tone.
- Output ONLY the NDA document.
"""

# --------- LLM call with retry ----------
def generate_nda(prompt, retries=3, wait_sec=10):
    for i in range(retries):
        try:
            res = requests.post(
                OLLAMA_URL,
                json={
                    "model": MODEL_NAME,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.0,
                        "num_predict": 1000,     # limit output tokens
                        "num_ctx": 4096          # context window
                    }
                },
                timeout=420   # 7 minutes max for long NDA
            )

            data = res.json()

            if "response" in data:
                return data["response"]
            elif "message" in data:
                return data["message"]["content"]
            else:
                return str(data)

        except Exception as e:
            if i < retries - 1:
                print(f"[ollama error] retrying in {wait_sec}s... ({e})")
                time.sleep(wait_sec)
            else:
                raise

# --------- Output cleaning ----------
def clean_output(text):
    text = text.replace("**", "").replace("*", "").replace("#", "")
    # normalize accidental markdown-like headings
    text = re.sub(r'^\s*[-•]+\s*', '', text, flags=re.MULTILINE)
    return text.strip()

# --------- PDF export ----------
def save_pdf(nda_text, filename="NDA_Output.pdf"):
    doc = SimpleDocTemplate(filename)
    styles = getSampleStyleSheet()
    styles["Normal"].fontName = "Helvetica"
    styles["Normal"].fontSize = 10

    story = []
    for line in nda_text.split("\n"):
        line = line.strip()
        if not line:
            story.append(Spacer(1, 0.15 * inch))
            continue

        # Bold headings if uppercase
        if line.isupper():
            line = f"<b>{line}</b>"
        # Bold leading clause numbers like "1." or "1.1"
        elif re.match(r"^\d+(\.\d+)*\s", line):
            parts = line.split(" ", 1)
            if len(parts) > 1:
                line = f"<b>{parts[0]}</b> {parts[1]}"

        line = line.replace("\n", "<br/>")
        story.append(Paragraph(line, styles["Normal"]))

    doc.build(story)
    return filename

# --------- Helpers ----------
def print_help():
    print("""
NDA BOT v1.0

Commands:
  new                         -> reset all fields
  wizard                      -> guided input flow
  set <field> = <value>       -> update a field
  add clause = <id>           -> add clause (non_compete | non_solicit | ip)
  remove clause = <id>        -> remove clause
  show                        -> show current state
  missing                     -> list missing required fields
  generate                    -> generate NDA text
  export txt [file]           -> save last NDA to .txt
  export pdf [file]           -> save last NDA to .pdf
  help                        -> show commands
  exit                        -> quit
""")

def show_state(state):
    print("\nCURRENT STATE")
    for k, v in state.items():
        if k != "clauses":
            print(f"  {k}: {v}")
    print(f"  clauses: {state['clauses']}\n")

def missing_fields(state):
    miss = [f for f in REQUIRED_FIELDS if not str(state.get(f, "")).strip()]
    if miss:
        print("Missing required fields:", ", ".join(miss))
    else:
        print("All required fields are set.")
    return miss

def parse_set(cmd):
    # set field = value
    m = re.match(r"set\s+([a-zA-Z_]+)\s*=\s*(.+)", cmd)
    if not m:
        return None, None
    return m.group(1).strip(), m.group(2).strip()

def parse_add_clause(cmd):
    m = re.match(r"add\s+clause\s*=\s*([a-zA-Z_]+)", cmd)
    return m.group(1).strip() if m else None

def parse_remove_clause(cmd):
    m = re.match(r"remove\s+clause\s*=\s*([a-zA-Z_]+)", cmd)
    return m.group(1).strip() if m else None

def wizard(state):
    print("\n--- Guided Input ---")
    state["disclosing_party"] = input("Disclosing Party Name: ").strip()
    state["disclosing_address"] = input("Disclosing Party Address: ").strip()
    state["receiving_party"] = input("Receiving Party Name: ").strip()
    state["receiving_address"] = input("Receiving Party Address: ").strip()
    state["purpose"] = input("Purpose of NDA: ").strip()
    state["duration"] = input("Duration (years): ").strip()
    state["jurisdiction"] = input("Governing Law (state/country): ").strip()
    t = input("Type (unilateral/mutual) [unilateral]: ").strip().lower()
    state["nda_type"] = t if t in ["unilateral", "mutual"] else "unilateral"
    state["effective_date"] = input(f"Effective Date [{state['effective_date']}]: ").strip() or state["effective_date"]
    print("Optional signatory details (press enter to skip):")
    state["signatory_disclosing_name"] = input("Disclosing Signatory Name: ").strip()
    state["signatory_disclosing_title"] = input("Disclosing Signatory Title: ").strip()
    state["signatory_receiving_name"] = input("Receiving Signatory Name: ").strip()
    state["signatory_receiving_title"] = input("Receiving Signatory Title: ").strip()
    print("Add optional clauses? (non_compete, non_solicit, ip). Enter comma-separated or blank:")
    extra = input("Clauses: ").strip()
    if extra:
        for c in [x.strip() for x in extra.split(",") if x.strip()]:
            if c not in state["clauses"]:
                state["clauses"].append(c)
    print("Done.\n")

# --------- Main CLI ----------
def main():
    ensure_clause_file()
    clauses_data = load_clauses()
    id_to_text = {c["id"]: c["text"] for c in clauses_data}
    base_texts = [c["text"] for c in clauses_data]
    store = VectorStore(base_texts)

    state = default_state()
    last_nda = ""

    print("NDA BOT v1.0 (Ollama + Llama3.1 + RAG). Type 'help' for commands.\n")

    while True:
        try:
            cmd = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not cmd:
            continue

        if cmd == "help":
            print_help()

        elif cmd == "exit":
            break

        elif cmd == "new":
            state = default_state()
            print("State reset.")

        elif cmd == "wizard":
            wizard(state)

        elif cmd.startswith("set "):
            field, value = parse_set(cmd)
            if not field:
                print("Invalid set command. Use: set field = value")
                continue
            if field not in state:
                print(f"Unknown field: {field}")
                continue
            state[field] = value
            print(f"{field} updated.")

        elif cmd.startswith("add clause"):
            cid = parse_add_clause(cmd)
            if not cid:
                print("Invalid command. Use: add clause = <id>")
                continue
            if cid not in id_to_text:
                print(f"Unknown clause id: {cid}")
                continue
            if cid not in state["clauses"]:
                state["clauses"].append(cid)
                print(f"Added clause: {cid}")
            else:
                print("Clause already present.")

        elif cmd.startswith("remove clause"):
            cid = parse_remove_clause(cmd)
            if not cid:
                print("Invalid command. Use: remove clause = <id>")
                continue
            if cid in state["clauses"]:
                state["clauses"].remove(cid)
                print(f"Removed clause: {cid}")
            else:
                print("Clause not in state.")

        elif cmd == "show":
            show_state(state)

        elif cmd == "missing":
            missing_fields(state)

        elif cmd == "generate":
            miss = missing_fields(state)
            if miss:
                continue

            # Build retrieval query
            query = f"NDA clauses for {state['nda_type']} agreement {state['duration']} years {state['jurisdiction']} {state['purpose']}"
            retrieved = store.retrieve(query, k=2)

            # Add explicitly toggled clauses
            for cid in state["clauses"]:
                retrieved.append(id_to_text.get(cid, ""))

            # Deduplicate
            retrieved = [x for i, x in enumerate(retrieved) if x and x not in retrieved[:i]]

            prompt = build_prompt(state, retrieved)
            print("\n[generating NDA...]\n")
            nda = generate_nda(prompt)
            nda = clean_output(nda)
            last_nda = nda
            print(nda)
            print("\n--- END ---\n")

        elif cmd.startswith("export txt"):
            if not last_nda:
                print("Nothing to export. Run 'generate' first.")
                continue
            parts = cmd.split()
            fname = parts[2] if len(parts) > 2 else "generated_nda.txt"
            with open(fname, "w") as f:
                f.write(last_nda)
            print(f"Saved: {fname}")

        elif cmd.startswith("export pdf"):
            if not last_nda:
                print("Nothing to export. Run 'generate' first.")
                continue
            parts = cmd.split()
            fname = parts[2] if len(parts) > 2 else "generated_nda.pdf"
            out = save_pdf(last_nda, fname)
            print(f"Saved: {out}")

        else:
            print("Unknown command. Type 'help'.")

if __name__ == "__main__":
    main()