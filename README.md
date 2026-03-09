# AI NDA Generator

A RAG-powered NDA (Non-Disclosure Agreement) generator with two interfaces:

1. **CLI** (`nda_bot.py`) — Interactive terminal-based NDA builder using Ollama + FAISS
2. **Streamlit UI** (`app.py`) — Web form using Ollama for generation
3. **Template-based UI** (`rag_nda_bot.py`) — Web form that fills real NDA templates + Groq for editing

## Setup

```bash
# Create and activate virtual environment
python -m venv nda_env
source nda_env/bin/activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

## Environment Variables

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | API key from [console.groq.com](https://console.groq.com) |

## Usage

### CLI Mode
```bash
python nda_bot.py
```
Type `help` to see available commands, or `wizard` for guided input.

### Streamlit Web UI (Ollama-based)
```bash
# Requires Ollama running locally with phi3 model
ollama pull phi3:latest
streamlit run app.py
```

### Template-based Web UI (Groq-based)
```bash
streamlit run rag_nda_bot.py
```

## Project Structure

```
├── app.py                # Streamlit UI (Ollama generation)
├── nda_bot.py            # Core NDA engine + CLI
├── rag_nda_bot.py        # Streamlit UI (template-based + Groq editing)
├── nda_rag_bot.py        # Backend for template loading, filling, and LLM rewriting
├── nda_clauses.json      # Knowledge base of NDA clause snippets
├── templates/            # 20 real NDA templates for RAG retrieval
├── check_models.py       # Utility to list available Gemini models
└── requirements.txt      # Python dependencies
```

## Templates

The `templates/` directory contains 20 diverse NDA templates covering:
technology partnerships, employee confidentiality, M&A, healthcare,
government contracts, real estate, consulting, manufacturing, and more.
