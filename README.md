# Plum Claims Processing — LangGraph + Streamlit

Multi-agent health insurance claims pipeline. Submit a claim → the system verifies
documents, OCRs and extracts fields, checks fraud signals, evaluates policy rules, and
returns `APPROVED` / `PARTIAL` / `REJECTED` / `MANUAL_REVIEW` with a full trace.

**16/16 tests pass** (12 assignment test cases + 4 OCR/extraction tests).

---

## Setup

```bash
# System dependency: Tesseract OCR
sudo apt-get install tesseract-ocr      # macOS: brew install tesseract

python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Optional — only needed for live parsing of real document uploads
export ANTHROPIC_API_KEY=sk-ant-...
```

## Run

```bash
pytest tests/ -v                  # run all tests
streamlit run app.py              # open the demo console (localhost:8501)
```

---

## How to go through this (suggested order)

1. **`ARCHITECTURE.md`** — 2-minute read. The pipeline diagram, the 5 files, and the
   reasoning behind the main decisions (why OCR+Claude split, why policy math is pure
   Python, why fraud can't auto-reject, why every node is fault-tolerant).

2. **`policy_engine.py`** — the core rule engine. No LLM, no LangGraph — just reads
   `policy_terms.json` and runs 9 checks + the amount calculation pipeline (network
   discount → sub-limit → co-pay → annual cap). Look at `_calculate_approved_amount` for
   the TC010 math.

3. **`agents.py`** — the individual agent functions, each independently testable:
   - `run_ocr` — Tesseract on `.jpg`/`.png`
   - `verify_documents` — the early-stop checks (TC001–003)
   - `extract_fields` — Claude parses OCR text into structured JSON (with a regex
     fallback if no API key)
   - `check_fraud` — pattern signals (TC009)
   - `adjudicate` — the final decision-priority logic

4. **`graph.py`** — wires the above into a `StateGraph`. `build_graph()` shows the node
   graph; `process_claim()` is the single entry point. Each node function shows the
   try/except → trace-entry → safe-default pattern that guarantees TC011 ("never crash").

5. **`tests/test_pipeline.py`** — run `pytest tests/ -v`. Each of the 12 assignment cases
   is one test function calling `process_claim()` directly — no mocking, this is the real
   pipeline.

6. **`app.py`** — run `streamlit run app.py`. Three modes in the sidebar:
   - **Test Case Presets**: pick TC001–TC012 from a dropdown, see decision + full trace
     (expand each trace step to see the JSON detail).
   - **Run Full Eval Suite**: all 12 at once, pass/fail summary + per-case trace.
   - **Upload Real Documents**: upload `.jpg`/`.png` (try `sample_docs/*.png`), see the
     raw OCR text, then extracted fields, then the decision.

---

## Files

```
policy_engine.py      pure rule engine (no LLM)
agents.py              OCR, verification, extraction, fraud, adjudication
graph.py                LangGraph wiring + process_claim() entry point
app.py                   Streamlit UI
tests/test_pipeline.py  pytest — 16/16
ARCHITECTURE.md          design rationale
policy_terms.json        (provided)
test_cases.json           (provided)
sample_docs/              generated sample prescription/bill images for the upload demo
```
