# nda_rag_bot.py
# Template-based NDA generator with FAISS retrieval and Groq LLM editing

import os
from dotenv import load_dotenv
load_dotenv()  # Load GROQ_API_KEY from .env
import re
import glob
import numpy as np
import faiss
from datetime import date
from sentence_transformers import SentenceTransformer
import requests

TEMPLATE_DIR = "templates"

# --------- Template loading ----------
def load_templates():
    """Load all .txt templates from the templates/ directory.
    Returns (names, documents) — both lists of strings.
    """
    names = []
    docs = []
    for path in sorted(glob.glob(os.path.join(TEMPLATE_DIR, "*.txt"))):
        name = os.path.splitext(os.path.basename(path))[0]
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        names.append(name)
        docs.append(content)
    return names, docs

# --------- FAISS vector store over templates ----------
class TemplateStore:
    def __init__(self, documents):
        self.documents = documents
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        embs = self.model.encode(self.documents)
        self.index = faiss.IndexFlatL2(embs.shape[1])
        self.index.add(np.array(embs, dtype="float32"))

    def retrieve(self, query, k=3):
        q_emb = self.model.encode([query])
        D, I = self.index.search(np.array(q_emb, dtype="float32"), k)
        return [self.documents[i] for i in I[0] if i < len(self.documents)]

# --------- Default state ----------
def default_state():
    return {
        "disclosing_party": "",
        "disclosing_address": "",
        "receiving_party": "",
        "receiving_address": "",
        "purpose": "",
        "duration": "",
        "jurisdiction": "",
        "nda_type": "unilateral",
        "effective_date": str(date.today()),
        "signatory_disclosing_name": "Rajesh Kumar",
        "signatory_disclosing_title": "Managing Director",
        "signatory_receiving_name": "Priya Sharma",
        "signatory_receiving_title": "Chief Executive Officer",
        "clauses": [],
    }

# --------- Template filling ----------
# Maps state keys to ALL possible {{placeholder}} names used across templates.
# Templates use varied naming: party_a/party_b (mutual), disclosing/receiving (unilateral), etc.
_PLACEHOLDER_MAP = {
    # Party names — covers all template naming styles
    "disclosing_party": [
        "disclosing_party_name", "disclosing_party",
        "party_a_name", "party_a",
        "company_name", "company",
        "licensor_name", "licensor",
        "vendor_name", "vendor",
        "employer_name", "employer",
        "contractor_company_name",
        "owner_name", "owner",
        "investor_name",
    ],
    "disclosing_address": [
        "disclosing_party_address", "disclosing_address",
        "party_a_address",
        "licensor_address",
        "vendor_address",
        "employer_address",
        "owner_address",
    ],
    "receiving_party": [
        "receiving_party_name", "receiving_party",
        "party_b_name", "party_b",
        "recipient_name", "recipient",
        "licensee_name", "licensee",
        "client_name", "client",
        "employee_name", "employee",
        "contractor_name", "contractor",
        "consultant_name", "consultant",
        "buyer_name", "buyer",
    ],
    "receiving_address": [
        "receiving_party_address", "receiving_address",
        "party_b_address",
        "licensee_address",
        "client_address",
        "employee_address",
        "contractor_address",
        "consultant_address",
    ],
    # Purpose
    "purpose": [
        "purpose_of_disclosure",
        "purpose",
        "purpose_of_collaboration",
        "purpose_of_agreement",
        "business_purpose",
        "project_description",
        "scope_of_work",
        "services",
        "engagement_scope",
        "integration_scope",
        "software_scope",
        "licensed_technology",
        "project_scope"
    ],
    # Duration — only replaces {{placeholder}} tokens, not raw text
    "duration": [
        "agreement_duration", "duration", "term",
        "confidentiality_period",
        "non_solicit_period",
    ],
    # Jurisdiction
    "jurisdiction": [
        "governing_law_state", "jurisdiction",
        "jurisdiction_county", "governing_law",
        "governing_jurisdiction",
        "party_a_state", "party_b_state",
        "disclosing_party_state", "receiving_party_state",
        "licensor_state", "licensee_state",
    ],
    # Date
    "effective_date": [
        "effective_date",
        "party_a_signature_date", "party_b_signature_date",
        "disclosing_party_signature_date", "receiving_party_signature_date",
        "licensor_signature_date", "licensee_signature_date",
    ],
    # Signatories — Disclosing / Party A / Licensor
    "signatory_disclosing_name": [
        "disclosing_party_signatory_name",
        "party_a_signatory_name",
        "licensor_signatory_name",
        "vendor_signatory_name",
        "employer_signatory_name",
    ],
    "signatory_disclosing_title": [
        "disclosing_party_signatory_title",
        "party_a_signatory_title",
        "licensor_signatory_title",
        "vendor_signatory_title",
        "employer_signatory_title",
    ],
    # Signatories — Receiving / Party B / Licensee
    "signatory_receiving_name": [
        "receiving_party_signatory_name",
        "party_b_signatory_name",
        "licensee_signatory_name",
        "client_signatory_name",
        "contractor_signatory_name",
        "consultant_signatory_name",
    ],
    "signatory_receiving_title": [
        "receiving_party_signatory_title",
        "party_b_signatory_title",
        "licensee_signatory_title",
        "client_signatory_title",
        "contractor_signatory_title",
        "consultant_signatory_title",
    ],
}

def fill_template(template_text, state):
    """Replace {{placeholder}} tokens in a template with values from state."""
    result = template_text

    # Format duration with "years" suffix for template insertion
    duration_raw = str(state.get("duration", ""))
    duration_value = f"{duration_raw} years" if duration_raw and "years" not in duration_raw else duration_raw

    for state_key, placeholders in _PLACEHOLDER_MAP.items():
        value = str(state.get(state_key, "")) or "[NOT PROVIDED]"
        # Use formatted duration for duration-related placeholders
        if state_key == "duration" and duration_value:
            value = duration_value or "[NOT PROVIDED]"
        for ph in placeholders:
            result = result.replace("{{" + ph + "}}", value)

    # Handle entity type placeholders (not collected in form, use generic)
    result = re.sub(r"\{\{[^}]*entity_type[^}]*\}\}", "company", result)

    # Handle any remaining {{...}} placeholders not in our map
    result = re.sub(r"\{\{[^}]+\}\}", "[NOT PROVIDED]", result)

    return result

# --------- LLM rewrite via Groq (fast cloud API) ----------
def llm_rewrite(document, instruction):
    """Use Groq API to apply user-described edits to the NDA document."""
    from groq import Groq

    client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

    prompt = f"""You are a legal document editor. Below is an NDA document and an edit instruction.
Apply the requested changes to the document and return the COMPLETE updated document.
Do NOT add any commentary or explanation — output ONLY the updated document text.
Use plain text only, no markdown formatting.

CURRENT DOCUMENT:
{document}

EDIT INSTRUCTION:
{instruction}

UPDATED DOCUMENT:"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=4000,
    )
    return response.choices[0].message.content.strip()


