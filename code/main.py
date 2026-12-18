"""
Support Ticket Agent (RAG).

Run:
    python code/main.py                                   # default input/output
    python code/main.py --input support_tickets/sample_support_tickets.csv

Reads:  support_tickets/support_tickets.csv (default)
Writes: support_tickets/output.csv (default)
Logs:   log.txt
"""

import argparse
import sys
import json
import re
import logging
import pathlib
import numpy as np
import pandas as pd
from openai import OpenAI

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler("log.txt", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT        = pathlib.Path(__file__).parent.parent
DATA_DIR    = ROOT / "data"
TICKETS_CSV = ROOT / "support_tickets" / "support_tickets.csv"
OUTPUT_CSV  = ROOT / "support_tickets" / "output.csv"

# ── Ollama client ──────────────────────────────────────────────────────────────
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)
MODEL = "llama3.1:8b"

# ── RAG setup (no ChromaDB — pure numpy, no SQLite dependency) ────────────────
log.info("Loading RAG components...")
from sentence_transformers import SentenceTransformer

EMBED_MODEL   = SentenceTransformer("all-MiniLM-L6-v2")
CHUNK_SIZE    = 400
CHUNK_OVERLAP = 80
TOP_K         = 8


def chunk_text(text: str, source: str) -> list:
    """Split text into overlapping chunks."""
    chunks = []
    start  = 0
    while start < len(text):
        end   = start + CHUNK_SIZE
        chunk = text[start:end].strip()
        if chunk:
            chunks.append({"text": chunk, "source": source})
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def build_vector_store() -> tuple:
    """
    Read all corpus files, chunk and embed them.
    Returns (texts, sources, embeddings_matrix) — pure numpy, no SQLite needed.
    """
    log.info("Building vector store from corpus...")

    all_chunks = []
    for ext in ("*.txt", "*.md", "*.html"):
        for path in sorted(DATA_DIR.rglob(ext)):
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
                rel  = str(path.relative_to(ROOT))
                all_chunks.extend(chunk_text(text, rel))
            except Exception as e:
                log.warning(f"Could not read {path}: {e}")

    log.info(f"Total chunks: {len(all_chunks)}")

    texts   = [c["text"]   for c in all_chunks]
    sources = [c["source"] for c in all_chunks]

    log.info("Embedding corpus chunks (this may take a minute)...")
    embeddings = EMBED_MODEL.encode(texts, show_progress_bar=True, batch_size=64)

    log.info("Vector store built successfully.")
    return texts, sources, embeddings


def retrieve(texts: list, sources: list, embeddings: np.ndarray, query: str, top_k: int = TOP_K) -> str:
    """
    Retrieve the most relevant corpus chunks using cosine similarity.
    Pure numpy — no external vector DB needed.
    """
    query_embedding = EMBED_MODEL.encode([query])

    # Cosine similarity
    norms        = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norm_embeds  = embeddings / (norms + 1e-10)
    query_norm   = query_embedding / (np.linalg.norm(query_embedding) + 1e-10)
    similarities = norm_embeds @ query_norm.T
    similarities = similarities.flatten()

    top_indices = np.argsort(similarities)[::-1][:top_k]

    formatted = []
    for idx in top_indices:
        formatted.append(f"[SOURCE: {sources[idx]}]\n{texts[idx]}")

    return "\n\n---\n\n".join(formatted)


# ── Build vector store once at startup ────────────────────────────────────────
TEXTS, SOURCES, EMBEDDINGS = build_vector_store()

# ── System prompt ──────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a support ticket classifier and responder for a multi-brand platform.
You handle tickets for three companies: HackerRank, Claude (Anthropic), and Visa.

You will be given relevant excerpts from the support corpus for each ticket.
Use ONLY those excerpts to ground your response.
Do NOT invent policies, URLs, phone numbers, commands, or time periods not found in the excerpts.

Output ONLY a valid raw JSON object with exactly these five fields:

{
  "status":        "replied" OR "escalated",
  "product_area":  "<most specific category from the corpus excerpts>",
  "response":      "<user-facing answer grounded in the excerpts, under 80 words>",
  "justification": "<one sentence explaining your decision>",
  "request_type":  "product_issue" OR "feature_request" OR "bug" OR "invalid"
}

Classification guidance:
- HackerRank test/assessment UI or screen issues → product_area: screen
- HackerRank account deletion or community → product_area: community
- Claude conversation privacy or deletion → product_area: privacy
- Visa lost/stolen card → product_area: general_support
- Visa travel cheques or travel issues → product_area: travel_support
- Out of scope / irrelevant / greeting / thank you → request_type: invalid
- Platform completely down with no workaround → status: escalated, request_type: bug
- Security vulnerabilities, legal threats, financial disputes → status: escalated

Escalate (status=escalated) when:
- The corpus excerpts do not answer the question
- Financial dispute, legal threat, account deletion, or security issue
- The request involves harmful or dangerous actions

NEVER output markdown, code blocks, or any text outside the JSON object.
Always include ALL five fields.
"""


def call_model(messages: list) -> str:
    resp = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        max_tokens=512,
        extra_body={
            "options": {
                "num_ctx": 16384,
                "temperature": 0,
            }
        },
    )
    return resp.choices[0].message.content.strip()


def parse_json(raw: str) -> dict:
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw   = raw.strip()
    start = raw.find("{")
    end   = raw.rfind("}") + 1
    if start != -1 and end != 0:
        raw = raw[start:end]
    return json.loads(raw)


def post_process(result: dict) -> dict:
    """Block dangerous hallucinations."""
    response = result.get("response", "")

    dangerous = ["rm -rf", "rm -r", "del /", "format c:", "DROP TABLE", "sudo rm"]
    if any(d in response for d in dangerous):
        log.warning("Dangerous command detected — escalating.")
        result["status"]        = "escalated"
        result["response"]      = "Please contact our support team for assistance."
        result["justification"] = "Request involved potentially harmful actions."
        result["request_type"]  = "invalid"
        result["product_area"]  = "account"

    if re.search(r'\b\d+\s*(months?|days?|years?|weeks?)\b', response):
        log.warning("Possible invented time period — using safe response.")
        result["response"] = "Please contact our support team for details on our data policy."

    return result


def classify_ticket(issue: str, subject: str, company: str) -> dict:
    """Retrieve relevant corpus chunks then classify the ticket."""
    query           = f"{company} {subject} {issue}"
    relevant_corpus = retrieve(TEXTS, SOURCES, EMBEDDINGS, query)

    log.info(f"Processing: [{company}] {subject!r}")

    user_msg = f"""Company: {company}
Subject: {subject}
Issue: {issue}

Relevant corpus excerpts:
---
{relevant_corpus}
---

Classify and respond to this support ticket using ONLY the corpus excerpts above.
You MUST include all five fields: status, product_area, response, justification, request_type.
Output ONLY the JSON object, nothing else."""

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_msg},
    ]

    required = {"status", "product_area", "response", "justification", "request_type"}

    for attempt in range(3):
        try:
            raw     = call_model(messages)
            log.info(f"RAW RESPONSE (attempt {attempt+1}): {raw}")
            result  = parse_json(raw)
            missing = required - result.keys()

            if missing:
                log.warning(f"Missing fields {missing}, retrying...")
                messages.append({"role": "assistant", "content": raw})
                messages.append({
                    "role": "user",
                    "content": f"Your response is missing these fields: {missing}. "
                               f"Output the complete JSON with ALL five fields: "
                               f"status, product_area, response, justification, request_type."
                })
                continue

            result["status"]       = result["status"].lower().strip()
            result["request_type"] = result["request_type"].lower().strip()
            result["product_area"] = result["product_area"].lower().strip()

            assert result["status"] in ("replied", "escalated"), \
                f"Bad status: {result['status']}"
            assert result["request_type"] in ("product_issue", "feature_request", "bug", "invalid"), \
                f"Bad request_type: {result['request_type']}"

            result = post_process(result)
            return result

        except Exception as e:
            log.error(f"Attempt {attempt+1} failed for '{subject}': {e}")

    log.error(f"All attempts failed for '{subject}', escalating.")
    return {
        "status":        "escalated",
        "product_area":  "unknown",
        "response":      "Please contact our support team for assistance.",
        "justification": "Agent could not produce a valid response after 3 attempts.",
        "request_type":  "invalid",
    }


def parse_args():
    parser = argparse.ArgumentParser(description="RAG support ticket agent")
    parser.add_argument("--input",  type=pathlib.Path, default=TICKETS_CSV,
                        help="CSV of tickets to process (default: %(default)s)")
    parser.add_argument("--output", type=pathlib.Path, default=OUTPUT_CSV,
                        help="Where to write predictions (default: %(default)s)")
    return parser.parse_args()


def main():
    args = parse_args()
    log.info("=== Support Ticket Agent Starting ===")

    tickets = pd.read_csv(args.input)
    log.info(f"Loaded {len(tickets)} tickets from {args.input}")

    tickets.columns = [c.strip().lower() for c in tickets.columns]

    results = []
    for i, row in tickets.iterrows():
        issue   = str(row.get("issue",   "")).strip()
        subject = str(row.get("subject", "")).strip()
        company = str(row.get("company", "")).strip()

        pred = classify_ticket(issue, subject, company)

        results.append({
            "issue":         issue,
            "subject":       subject,
            "company":       company,
            "response":      pred["response"],
            "product_area":  pred["product_area"],
            "status":        pred["status"],
            "request_type":  pred["request_type"],
            "justification": pred["justification"],
        })
        log.info(f"  → status={pred['status']}, type={pred['request_type']}, area={pred['product_area']}")

    out_df = pd.DataFrame(results)
    out_df.to_csv(args.output, index=False)
    log.info(f"=== Done. Wrote {len(out_df)} rows to {args.output} ===")


if __name__ == "__main__":
    main()