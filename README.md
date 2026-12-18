# Support Ticket Agent (RAG)

An AI agent that reads customer support tickets and, for each one, decides whether to reply or escalate, classifies it, and writes a response grounded in a support knowledge base. It handles tickets for three products: **HackerRank**, **Claude (Anthropic)** and **Visa**.

The whole pipeline runs locally: embeddings with `sentence-transformers`, generation with `llama3.1:8b` through Ollama. No API keys, no external vector database.

---

## What it produces

For every ticket in the input CSV, the agent writes one row with:

| Column          | Values |
| --------------- | ------ |
| `status`        | `replied` or `escalated` |
| `product_area`  | The most specific support category, taken from the retrieved docs |
| `response`      | A user-facing answer grounded in the retrieved docs |
| `justification` | One sentence explaining the decision |
| `request_type`  | `product_issue`, `feature_request`, `bug` or `invalid` |

---

## How it works

```
support corpus (773 files, ~5.8M chars)
        ↓
split into 400-char chunks with 80-char overlap
        ↓
embed each chunk with all-MiniLM-L6-v2 (local)
        ↓
keep embeddings in a numpy matrix (no vector DB)

for each ticket:
        ↓
embed "company + subject + issue"
        ↓
cosine similarity against every chunk → top 8
        ↓
send the 8 chunks + ticket to llama3.1:8b (temperature 0)
        ↓
parse and validate the JSON reply (up to 3 attempts)
        ↓
post-processing guards → output row
```

**Why RAG instead of putting the corpus in the prompt?** The corpus is ~5.8M characters, far beyond what a local 8B model can take. An earlier version truncated the corpus to fit and the answers were mostly ungrounded. Retrieving only the chunks relevant to each ticket fixed that.

**Why numpy instead of a vector DB?** About 18k chunks fit comfortably in memory, and a brute-force cosine search over them is instant. A numpy matrix removed a dependency (ChromaDB's SQLite requirement caused install problems on Windows).

### Reliability guards

- **Schema validation:** the reply must be JSON with all five fields and allowed values for `status` and `request_type`. If not, the model is re-prompted (up to 3 attempts), then the ticket is escalated.
- **Dangerous commands:** a response containing things like `rm -rf` or `DROP TABLE` is replaced and escalated.
- **Invented time periods:** a response that states a duration ("30 days", "2 years") is replaced with a safe deferral, because the small model often made these up.

### Escalation

The prompt tells the model to escalate when the retrieved docs don't answer the question, or the ticket involves a financial dispute, legal threat, account deletion, security issue or a harmful request.

---

## Project structure

```
.
├── README.md
├── requirements.txt
├── code/
│   └── main.py              # the agent (entry point)
├── data/                    # support corpus — not included, see Setup
└── support_tickets/         # input/output CSVs — not included, see Setup
```

---

## Setup

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/download), installed and running

### 1. Clone and install

```bash
git clone https://github.com/<pranaviyalala-hub>/support-ticket-agent.git
cd support-ticket-agent

python -m venv venv
# macOS/Linux
source venv/bin/activate
# Windows (PowerShell)
venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Pull the model

```bash
ollama pull llama3.1:8b
```

Check that `http://localhost:11434` shows "Ollama is running".

### 3. Add the data

The support corpus and ticket CSVs are not included in this repository. Place your own like this:

```
data/hackerrank/   data/claude/   data/visa/
support_tickets/support_tickets.csv
support_tickets/sample_support_tickets.csv
```

Any folder of `.md`, `.txt` or `.html` files under `data/` works as a corpus. Any CSV with `issue`, `subject` and `company` columns works as input.

---

## Running

```bash
# Full ticket set (default)
python code/main.py

# Sample tickets, for development
python code/main.py --input support_tickets/sample_support_tickets.csv

# Custom output path
python code/main.py --output results.csv
```

The first run downloads the embedding model (~90 MB) and embeds the corpus. That took about 7 minutes on a CPU-only laptop. Progress is printed to the console and written to `log.txt`.

---

## Configuration

Settings are constants at the top of `code/main.py`:

| Setting         | Value              | Purpose |
| --------------- | ------------------ | ------- |
| `MODEL`         | `llama3.1:8b`      | Ollama model for classification and response |
| `EMBED_MODEL`   | `all-MiniLM-L6-v2` | Local sentence embedding model |
| `CHUNK_SIZE`    | 400 chars          | Corpus chunk size |
| `CHUNK_OVERLAP` | 80 chars           | Overlap between chunks |
| `TOP_K`         | 8                  | Chunks retrieved per ticket |
| `num_ctx`       | 16384              | Model context window |
| `temperature`   | 0                  | Deterministic output |

---

## Results and limitations

On the 10 labelled sample tickets the agent scored **82.1%** across the output fields.

Where it falls short, and what I'd change next:

- **Under-escalation.** An 8B model tends to answer rather than escalate, even for sensitive tickets like identity theft or score disputes. Next step: move escalation into a deterministic rule-based check before the LLM call, rather than relying on the prompt.
- **Retrieval mixes up brands.** The search runs over all three companies' docs at once, so a HackerRank ticket can pull Claude or Visa chunks. Filtering chunks by the ticket's `company` would fix most of this.
- **`product_area` is free text.** The model invents labels. Constraining it to a fixed list per company would make it consistent.
- **Blunt time-period guard.** It also catches correct durations that are in the docs. It should check whether the duration appears in the retrieved chunks.
- **No embedding cache.** The corpus is re-embedded on every run. Saving the matrix to disk would make re-runs near-instant.

---

## Tech stack

Python · pandas · numpy · sentence-transformers · Ollama (llama3.1:8b) via the OpenAI-compatible API
