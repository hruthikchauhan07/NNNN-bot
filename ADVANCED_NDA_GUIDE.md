# Advanced NDA Generator — Full Implementation Guide

Upgrade from template-filling to a fine-tuned local LLM that generates
industry-ready NDAs, backed by Pinecone vector storage and section-level editing.

---

## CURRENT vs. TARGET

| Feature | Current System | Target System |
|---------|---------------|---------------|
| Templates | 20 local .txt files | 200+ in Pinecone (txt + pdf) |
| Generation | Regex placeholder fill | Fine-tuned LLM writes clauses |
| Editing | Full-doc rewrite via Groq API | Section-by-section local editing |
| Vector DB | FAISS (in-memory, lost on restart) | Pinecone (persistent, cloud) |
| Model | phi3 generic (not legal-trained) | phi3/Mistral fine-tuned on NDA data |

---

## PHASE 1: DATA COLLECTION (1-2 weeks)

### 1.1 Directory Structure

    data/
    ├── raw_templates/
    │   ├── pdf/               # Original PDF NDAs
    │   └── txt/               # Extracted/cleaned text
    ├── processed/
    │   ├── templates.jsonl    # Cleaned, structured templates
    │   └── clauses.jsonl      # Individual clause library
    └── training/
        ├── train.jsonl        # 80% - fine-tuning data
        └── eval.jsonl         # 20% - evaluation data

### 1.2 Where to Get Real NDA Templates (aim for 200+)

| Source | What You Get |
|--------|-------------|
| SEC EDGAR (sec.gov) | Real corporate NDAs from filings |
| LawInsider.com | Clause-level NDA database |
| GitHub repos | Open-source template collections |
| IndianKanoon.org | Indian jurisdiction NDAs |
| eForms.com | Industry-specific templates |

### 1.3 PDF Extraction Script

Create scripts/extract_pdf.py:

    import pdfplumber, json
    from pathlib import Path

    def extract_pdf(pdf_path):
        with pdfplumber.open(pdf_path) as pdf:
            text = "\n".join(p.extract_text() or "" for p in pdf.pages)
        return text.strip()

    def process_all():
        results = []
        for pdf_file in Path("data/raw_templates/pdf").glob("*.pdf"):
            text = extract_pdf(pdf_file)
            results.append({
                "filename": pdf_file.name,
                "text": text,
                "nda_type": "mutual" if "mutual" in text.lower() else "unilateral"
            })
        with open("data/processed/templates.jsonl", "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")

### 1.4 Training Data Format

Each template becomes an instruction-response pair in JSONL format.
Create 5-10 variations per template (different parties, purposes) to reach 1000+ pairs.

Example line in train.jsonl:

    {"instruction": "Generate a mutual NDA. Party A: TechCorp ...", "response": "MUTUAL NON-DISCLOSURE AGREEMENT\nThis Agreement..."}

---

## PHASE 2: FINE-TUNING THE LLM (2-3 days)

### 2.1 Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU | 8 GB VRAM (RTX 3060) | 16+ GB (RTX 4070 Ti) |
| RAM | 16 GB | 32 GB |
| Disk | 20 GB free | 50 GB free |

No GPU? Use Google Colab Pro ($10/month) — takes ~2-4 hours on T4.

### 2.2 Install Fine-Tuning Stack

    pip install unsloth transformers datasets peft trl bitsandbytes accelerate

### 2.3 Fine-Tuning Script (scripts/finetune.py)

    from unsloth import FastLanguageModel
    from trl import SFTTrainer
    from transformers import TrainingArguments
    from datasets import load_dataset

    # Step 1: Load base model (4-bit quantization = fits 8GB VRAM)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="microsoft/Phi-3-mini-4k-instruct",
        max_seq_length=4096,
        load_in_4bit=True,
    )

    # Step 2: Add LoRA adapters (trains only ~2% of parameters)
    model = FastLanguageModel.get_peft_model(
        model, r=16,
        target_modules=["q_proj","k_proj","v_proj","o_proj",
                         "gate_proj","up_proj","down_proj"],
        lora_alpha=16, lora_dropout=0.05, bias="none",
    )

    # Step 3: Load training data
    dataset = load_dataset("json",
        data_files="data/training/train.jsonl", split="train")

    def format_prompt(example):
        # Format as system + user + assistant for Phi-3
        text = "[SYSTEM] You are a legal NDA drafting assistant. [/SYSTEM]\n"
        text += "[USER] " + example["instruction"] + " [/USER]\n"
        text += "[ASSISTANT] " + example["response"] + " [/ASSISTANT]"
        return {"text": text}

    dataset = dataset.map(format_prompt)

    # Step 4: Train
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=4096,
        args=TrainingArguments(
            output_dir="models/nda-phi3-lora",
            num_train_epochs=3,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            warmup_steps=10,
            logging_steps=25,
            save_strategy="epoch",
            fp16=True,
        ),
    )
    trainer.train()

    # Step 5: Save LoRA adapter
    model.save_pretrained("models/nda-phi3-lora")
    tokenizer.save_pretrained("models/nda-phi3-lora")

### 2.4 Convert to GGUF for Ollama

After fine-tuning, convert so Ollama can serve it:

    # Install llama.cpp
    git clone https://github.com/ggerganov/llama.cpp
    cd llama.cpp && make

    # Merge LoRA + base model, then convert
    python merge_lora.py \
        --base microsoft/Phi-3-mini-4k-instruct \
        --lora models/nda-phi3-lora \
        --output models/nda-phi3-merged

    python convert_hf_to_gguf.py models/nda-phi3-merged \
        --outtype q4_K_M \
        --outfile models/nda-phi3.gguf

### 2.5 Register with Ollama

Create a Modelfile:

    FROM models/nda-phi3.gguf
    SYSTEM "You are an expert legal NDA drafting assistant. Generate professional, industry-standard NDAs."
    PARAMETER temperature 0.1
    PARAMETER num_ctx 4096

Then:

    ollama create nda-phi3 -f Modelfile
    ollama run nda-phi3 "Generate a mutual NDA for two tech companies"

---

## PHASE 3: PINECONE VECTOR DATABASE (3-5 days)

### 3.1 Why Pinecone over FAISS?

| Feature | FAISS (current) | Pinecone (target) |
|---------|----------------|-------------------|
| Persistence | Lost on restart | Cloud-persistent |
| Scalability | Limited by RAM | Millions of vectors |
| Metadata Filtering | Manual | Built-in |
| Updates | Rebuild entire index | Add/remove vectors live |
| Cost | Free | Free tier: 100K vectors |

### 3.2 Setup Pinecone

    pip install pinecone-client

Sign up at pinecone.io (free tier = 100K vectors, 1 index).
Add to .env:

    PINECONE_API_KEY=your-key-here
    PINECONE_INDEX_NAME=nda-templates

### 3.3 Pinecone Integration (scripts/pinecone_store.py)

    import os
    from pinecone import Pinecone, ServerlessSpec
    from sentence_transformers import SentenceTransformer
    from dotenv import load_dotenv
    load_dotenv()

    class NDAVectorStore:
        def __init__(self):
            self.pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
            self.index_name = os.environ.get("PINECONE_INDEX_NAME", "nda-templates")
            self.encoder = SentenceTransformer("all-MiniLM-L6-v2")

            # Create index if not exists
            if self.index_name not in self.pc.list_indexes().names():
                self.pc.create_index(
                    name=self.index_name,
                    dimension=384,  # all-MiniLM-L6-v2 dimension
                    metric="cosine",
                    spec=ServerlessSpec(cloud="aws", region="us-east-1")
                )
            self.index = self.pc.Index(self.index_name)

        def upsert_template(self, template_id, text, metadata=None):
            """Add a template to the vector store."""
            embedding = self.encoder.encode(text).tolist()
            meta = metadata or {}
            meta["text"] = text[:39000]  # Pinecone metadata limit ~40KB
            self.index.upsert(vectors=[{
                "id": template_id,
                "values": embedding,
                "metadata": meta
            }])

        def search(self, query, nda_type=None, top_k=3):
            """Search for relevant templates, optionally filter by type."""
            query_embedding = self.encoder.encode(query).tolist()
            filter_dict = {"nda_type": nda_type} if nda_type else None
            results = self.index.query(
                vector=query_embedding,
                top_k=top_k,
                include_metadata=True,
                filter=filter_dict
            )
            return [match.metadata.get("text", "") for match in results.matches]

        def ingest_all(self, templates_dir="templates"):
            """Bulk-ingest all templates from a directory."""
            import glob
            for path in glob.glob(f"{templates_dir}/*.txt"):
                name = os.path.splitext(os.path.basename(path))[0]
                with open(path) as f:
                    text = f.read()
                nda_type = "mutual" if "mutual" in text.lower() else "unilateral"
                self.upsert_template(
                    template_id=name,
                    text=text,
                    metadata={"nda_type": nda_type, "source": "txt", "filename": name}
                )
                print(f"Ingested: {name}")

### 3.4 Ingest PDF Templates Too

    import pdfplumber

    def ingest_pdfs(store, pdf_dir="data/raw_templates/pdf"):
        for pdf_path in glob.glob(f"{pdf_dir}/*.pdf"):
            with pdfplumber.open(pdf_path) as pdf:
                text = "\n".join(p.extract_text() or "" for p in pdf.pages)
            name = os.path.splitext(os.path.basename(pdf_path))[0]
            nda_type = "mutual" if "mutual" in text.lower() else "unilateral"
            store.upsert_template(
                template_id=f"pdf_{name}",
                text=text.strip(),
                metadata={"nda_type": nda_type, "source": "pdf", "filename": name}
            )

### 3.5 Update nda_rag_bot.py to Use Pinecone

Replace the FAISS TemplateStore class with:

    class TemplateStore:
        def __init__(self):
            self.store = NDAVectorStore()

        def retrieve(self, query, nda_type=None, k=3):
            return self.store.search(query, nda_type=nda_type, top_k=k)

---

## PHASE 4: SECTION-LEVEL EDITING UI (1 week)

### 4.1 Concept

Instead of editing the entire NDA as a single text blob, split it into
editable sections. Users can click any section and modify it independently.

### 4.2 NDA Section Parser

    import re

    NDA_SECTIONS = [
        "PREAMBLE",
        "DEFINITIONS",
        "CONFIDENTIAL INFORMATION",
        "OBLIGATIONS",
        "EXCLUSIONS",
        "TERM AND DURATION",
        "TERMINATION",
        "INTELLECTUAL PROPERTY",
        "REMEDIES",
        "GOVERNING LAW",
        "DISPUTE RESOLUTION",
        "MISCELLANEOUS",
        "SIGNATURES",
    ]

    def parse_nda_sections(nda_text):
        """Split NDA text into named sections."""
        sections = {}
        current_section = "PREAMBLE"
        current_lines = []

        for line in nda_text.split("\n"):
            line_upper = line.strip().upper()
            # Check if this line is a section header
            matched = False
            for section_name in NDA_SECTIONS:
                if section_name in line_upper and len(line.strip()) < 60:
                    # Save previous section
                    if current_lines:
                        sections[current_section] = "\n".join(current_lines).strip()
                    current_section = section_name
                    current_lines = []
                    matched = True
                    break
            if not matched:
                current_lines.append(line)

        # Save last section
        if current_lines:
            sections[current_section] = "\n".join(current_lines).strip()

        return sections

    def reassemble_nda(sections):
        """Reassemble sections back into a complete NDA document."""
        parts = []
        for section_name, content in sections.items():
            if section_name != "PREAMBLE":
                parts.append(f"\n{section_name}\n")
            parts.append(content)
        return "\n".join(parts)

### 4.3 Updated Streamlit UI (rag_nda_bot.py)

Replace the single text_area + modify box with a section editor:

    # After generating the NDA...
    if "nda_sections" not in st.session_state:
        st.session_state.nda_sections = parse_nda_sections(
            st.session_state.nda_document
        )

    st.subheader("Edit NDA Sections")

    updated_sections = {}
    for section_name, content in st.session_state.nda_sections.items():
        with st.expander(section_name, expanded=(section_name == "PREAMBLE")):
            edited = st.text_area(
                f"Edit {section_name}",
                value=content,
                height=200,
                key=f"section_{section_name}"
            )
            updated_sections[section_name] = edited

            col1, col2 = st.columns(2)
            with col1:
                ai_instruction = st.text_input(
                    "AI edit instruction",
                    key=f"ai_{section_name}",
                    placeholder="e.g. Make this stricter"
                )
            with col2:
                if st.button("AI Rewrite", key=f"btn_{section_name}"):
                    rewritten = llm_rewrite_section(content, ai_instruction)
                    updated_sections[section_name] = rewritten
                    st.session_state.nda_sections[section_name] = rewritten
                    st.rerun()

    # Reassemble button
    if st.button("Finalize Document"):
        st.session_state.nda_document = reassemble_nda(updated_sections)
        st.success("Document reassembled from sections!")

    # LLM rewrite for individual sections (much faster - short text)
    def llm_rewrite_section(section_text, instruction):
        """Rewrite just one section using the fine-tuned model."""
        # This is FAST because it's only rewriting ~200 words, not 2000
        prompt = (
            f"Rewrite this NDA section based on the instruction.\n\n"
            f"CURRENT SECTION:\n{section_text}\n\n"
            f"INSTRUCTION: {instruction}\n\n"
            f"REWRITTEN SECTION:"
        )
        # Use local Ollama with fine-tuned model
        import requests
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": "nda-phi3", "prompt": prompt,
                  "stream": False, "options": {"temperature": 0.1}},
            timeout=120
        )
        return response.json().get("response", section_text).strip()

---

## PHASE 5: UPDATED PROJECT STRUCTURE

    NNNN/
    ├── app.py                    # Streamlit + Ollama (simple)
    ├── rag_nda_bot.py            # Streamlit + Section Editor (advanced)
    ├── nda_rag_bot.py            # Backend: Pinecone + LLM
    ├── nda_bot.py                # CLI tool
    │
    ├── scripts/
    │   ├── extract_pdf.py        # PDF to text extraction
    │   ├── build_training_data.py # Create JSONL training data
    │   ├── finetune.py           # QLoRA fine-tuning script
    │   ├── pinecone_store.py     # Pinecone vector DB client
    │   └── ingest_templates.py   # Bulk-ingest to Pinecone
    │
    ├── models/
    │   ├── nda-phi3-lora/        # LoRA adapter weights
    │   ├── nda-phi3-merged/      # Merged full model
    │   └── nda-phi3.gguf         # Quantized for Ollama
    │
    ├── data/
    │   ├── raw_templates/        # Source PDFs and TXTs
    │   ├── processed/            # Cleaned JSONL
    │   └── training/             # train.jsonl + eval.jsonl
    │
    ├── templates/                # Current 20 templates (keep as backup)
    ├── Modelfile                 # Ollama model registration
    ├── requirements.txt
    ├── .env                      # API keys
    └── README.md

---

## TIMELINE

| Phase | Task | Duration | Dependencies |
|-------|------|----------|-------------|
| 1 | Collect 200+ NDA templates | 1-2 weeks | Manual effort |
| 1 | Extract PDFs, build training data | 2-3 days | Phase 1 templates |
| 2 | Fine-tune Phi-3 with QLoRA | 2-4 hours | GPU or Colab |
| 2 | Convert to GGUF + Ollama | 1 day | Fine-tuned model |
| 3 | Setup Pinecone + ingest | 2-3 days | Pinecone account |
| 3 | Integrate into backend | 2 days | Phase 3 setup |
| 4 | Build section editor UI | 3-5 days | Phases 2+3 |
| 4 | Testing + polish | 2-3 days | Everything |
| **Total** | | **4-6 weeks** | |

---

## KEY DEPENDENCIES TO INSTALL

    # Fine-tuning (run on GPU machine or Colab)
    pip install unsloth transformers datasets peft trl bitsandbytes accelerate

    # Pinecone
    pip install pinecone-client

    # PDF processing
    pip install pdfplumber

    # Existing (already installed)
    pip install streamlit sentence-transformers faiss-cpu requests python-dotenv

---

## QUICK START CHECKLIST

    [ ] 1. Collect 200+ NDA templates (PDF + TXT)
    [ ] 2. Run scripts/extract_pdf.py to convert PDFs
    [ ] 3. Run scripts/build_training_data.py to create JSONL
    [ ] 4. Run scripts/finetune.py (on GPU or Colab)
    [ ] 5. Convert model to GGUF and register with Ollama
    [ ] 6. Sign up for Pinecone (free tier)
    [ ] 7. Run scripts/ingest_templates.py to load vectors
    [ ] 8. Update nda_rag_bot.py to use Pinecone
    [ ] 9. Add section editor to rag_nda_bot.py
    [ ] 10. Test end-to-end and polish UI
