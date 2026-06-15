# Architecture — Plum Claims Processing System

## What this is

A multi-agent claims pipeline built with **LangGraph**. A claim (member, category,
amount, documents) goes in; a decision (`APPROVED` / `PARTIAL` / `REJECTED` /
`MANUAL_REVIEW`) with a full step-by-step trace comes out.

```
(app.py, pre-graph)
run_ocr ──> classify_document_type ──> doc_type
                                              │
                                              ▼
verify_documents ──[fail]──> stop (decision=None, specific message)
       │
     [pass]
       │
       ▼
extract_fields ──> fraud_check ──> policy_check ──> adjudicate ──> END
```

`run_ocr` and `classify_document_type` run in `app.py` before `process_claim()` is
called — they populate each document's `doc_type` from the OCR text instead of relying
on a user-supplied dropdown. The LangGraph `StateGraph` itself starts at
`verify_documents`. Each box below `verify_documents` is one LangGraph node (a plain
Python function in `agents.py`, wired up in `graph.py`). Every node appends a
`{agent, status, summary, detail, duration_ms}` entry to `state["trace"]` — that list
**is** the explainability output shown in Streamlit.

---

## Files

| File | What it does |
|---|---|
| `policy_engine.py` | Pure Python, zero LLM calls. All 9 policy checks + the discount→sub-limit→co-pay→annual-cap money math. Reads `policy_terms.json` directly — no hardcoded rules. |
| `agents.py` | The agent functions: OCR (`pytesseract`), document type classification, document verification, Claude-based field extraction, fraud signal detection, adjudication logic. |
| `graph.py` | LangGraph `StateGraph` wiring the above into nodes + conditional edges. `process_claim()` is the single entry point. |
| `app.py` | Streamlit UI — 3 modes: test-case presets, real `.jpg/.png` upload, full eval suite. |
| `tests/test_pipeline.py` | All 12 test cases + OCR smoke tests. `pytest tests/ -v` → 16/16. |

---

## Key decisions

**OCR + Claude split, not Claude vision directly.** `pytesseract` extracts raw text from
`.jpg/.png`. Claude then turns that messy OCR text into structured JSON (patient name,
diagnosis, line items, totals). This keeps the system runnable with zero API key for
testing (a regex fallback kicks in — see `agents._fallback_extraction`), and makes the
OCR→LLM boundary an explicit, inspectable step in the trace rather than a black box.

**Document type is classified, not chosen by the user.** `agents.classify_document_type`
takes the raw OCR text and returns one of the `DocumentType` values plus a confidence
score, using Claude when available and a keyword/regex fallback (`_fallback_classify`)
otherwise. The upload UI no longer has a per-document "type" dropdown — the detected
type is shown to the user as read-only context (with its confidence) and fed straight
into `verify_documents`. This removes a step where the user could mislabel a document
and have it pass verification on the strength of the wrong label.

**Policy math is pure Python.** TC010 requires *exact* sequential math — 20% network
discount, then 10% co-pay, in that order, on ₹4,500 → ₹3,240. An LLM asked to do this
will get the order or rounding wrong often enough to matter when real money is involved.
`policy_engine.py` has zero model calls; it's the most boring, most heavily tested file
in the project on purpose.

**Document Verifier runs first and can short-circuit the whole graph.** If the wrong
documents were uploaded, or one is unreadable, or two documents belong to different
patients, the graph routes straight to `stop` via `route_after_verification` — no OCR, no
fraud check, no policy math runs on a claim that's missing its hospital bill. The
`user_message` names the specific problem (TC001–TC003).

**Fraud detection can only request `MANUAL_REVIEW`, never `REJECTED`.** Mirrors how real
fraud teams operate — pattern signals go to a human, they don't auto-convict (TC009).

**Every node is wrapped in try/except.** On any exception, the node logs a `FAILED`/
`SKIPPED` trace entry, substitutes a safe default, and the graph continues. This is what
makes "never crash" (TC011) a structural guarantee rather than something that happens to
be true today. `simulate_component_failure=True` models the Fraud Detector timing out —
the trace shows it `SKIPPED`, the Policy Engine still runs, and the final confidence is
capped at 0.6 (vs ~0.95 for a normal approval).

---

## What I'd do with more time

- **Parallelize fraud_check and extract_fields** — fraud's same-day/frequency checks
  don't depend on parsed document fields, so they could run concurrently via
  `asyncio`/LangGraph's parallel branches. Kept sequential here for simplicity and
  trace-ordering clarity.
- **Persistence.** `claims_history` and `ytd_claims_amount` are passed in by the caller.
  In production these come from a claims database, which is also where `MANUAL_REVIEW`
  cases would land for a human queue.
- **Policy config per employer.** `PolicyEngine` already takes a policy dict in its
  constructor — swapping the single `policy_terms.json` for a per-`policy_id` lookup is a
  loading-mechanism change, not a logic change.
- **Low-confidence classification handling.** `classify_document_type` returns a
  confidence score that is currently shown but not acted on. A production version could
  route low-confidence classifications (e.g. < 0.5) to a manual review step, or prompt
  the user to confirm/correct the detected type before proceeding.

---

## How to run

```bash
pip install -r requirements.txt
# optional: export ANTHROPIC_API_KEY=sk-ant-...   (for live OCR-text parsing)

pytest tests/ -v                  # 16/16
streamlit run app.py              # opens the demo console
```

In the Streamlit app:
- **Test Case Presets** — pick any of TC001–TC012, click Process Claim. No API key needed.
- **Run Full Eval Suite** — runs all 12 at once, shows pass/fail + full trace per case.
- **Upload Real Documents** — upload `.jpg`/`.png` files (try the ones in `sample_docs/`),
  see the raw OCR text, then the extracted fields and decision. Works without an API key
  (regex fallback) but is noticeably better with one.
