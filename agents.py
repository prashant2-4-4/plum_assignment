"""
agents.py — The individual agent functions used as LangGraph nodes.

Each function takes the shared pipeline state (a dict / TypedDict, see graph.py) and
returns a partial state update. This keeps every agent a plain, independently testable
Python function — LangGraph just wires them into a graph with conditional edges.

Agents:
  - run_ocr            : .jpg/.png -> raw text (pytesseract)
  - verify_documents   : check required doc types are present, readable, same patient
  - extract_fields      : raw OCR text (or pre-supplied dict) -> structured fields via Claude
  - check_fraud         : same-day / monthly / high-value pattern signals
  - run_policy_engine   : wraps policy_engine.PolicyEngine.evaluate
  - adjudicate          : combine everything into a final decision
"""

from __future__ import annotations
import json
import logging
import os
import re
from enum import Enum
from typing import Optional

from PIL import Image
import pytesseract

import pytesseract

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

from policy_engine import PolicyEngine, LineItem

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────
# Document type requirements (mirrors policy_terms.json document_requirements)
# ─────────────────────────────────────────────────────────────────

REQUIRED_DOCS = {
    "CONSULTATION": ["PRESCRIPTION", "HOSPITAL_BILL"],
    "DIAGNOSTIC": ["PRESCRIPTION", "LAB_REPORT", "HOSPITAL_BILL"],
    "PHARMACY": ["PRESCRIPTION", "PHARMACY_BILL"],
    "DENTAL": ["HOSPITAL_BILL"],
    "VISION": ["PRESCRIPTION", "HOSPITAL_BILL"],
    "ALTERNATIVE_MEDICINE": ["PRESCRIPTION", "HOSPITAL_BILL"],
}

DOC_TYPE_NAMES = {
    "PRESCRIPTION": "Medical Prescription (Doctor's Rx)",
    "HOSPITAL_BILL": "Hospital Bill / Clinic Invoice",
    "PHARMACY_BILL": "Pharmacy Bill",
    "LAB_REPORT": "Lab / Diagnostic Report",
    "DIAGNOSTIC_REPORT": "Diagnostic Report",
    "DISCHARGE_SUMMARY": "Discharge Summary",
    "DENTAL_REPORT": "Dental Report",
    "UNKNOWN": "Unknown Document",
}


class DocumentType(str, Enum):
    """Canonical document types the classifier can assign (mirrors DOC_TYPE_NAMES)."""
    PRESCRIPTION = "PRESCRIPTION"
    HOSPITAL_BILL = "HOSPITAL_BILL"
    PHARMACY_BILL = "PHARMACY_BILL"
    LAB_REPORT = "LAB_REPORT"
    DIAGNOSTIC_REPORT = "DIAGNOSTIC_REPORT"
    DISCHARGE_SUMMARY = "DISCHARGE_SUMMARY"
    DENTAL_REPORT = "DENTAL_REPORT"
    UNKNOWN = "UNKNOWN"


# ─────────────────────────────────────────────────────────────────
# Document Type Classification
# ─────────────────────────────────────────────────────────────────

CLASSIFY_PROMPT_TEMPLATE = """You are classifying an Indian medical document from its OCR text.
The text below was produced by Tesseract OCR and may contain errors, missing characters,
or garbled words — especially around stamps, handwriting, and signatures.

OCR text:
---
{ocr_text}
---

Classify this document into exactly ONE of the following types:
{doc_types}

Respond with ONLY a JSON object (no markdown fences, no preamble):
{{
  "doc_type": "...",
  "confidence": 0.0
}}

Rules:
- "doc_type" must be exactly one of the values listed above.
- If the text doesn't clearly match any type, or is too garbled/empty to tell, use "UNKNOWN".
- "confidence" is your own estimate (0.0-1.0) of how confident you are in this classification.
- Never refuse — always return your best-effort JSON.
"""

# Keyword/regex signals for the fallback classifier, checked in order.
# Each entry: (DocumentType, [regex patterns]) — first match wins.
_CLASSIFY_KEYWORD_RULES = [
    (DocumentType.PRESCRIPTION, [
        r"\bRx\b", r"prescription", r"\bDr\.?\s", r"signature", r"sig\s*:",
        r"dosage", r"take\s+\d+\s*tab", r"morning\s*[-/]\s*afternoon\s*[-/]\s*night",
    ]),
    (DocumentType.PHARMACY_BILL, [
        r"pharmacy", r"medical\s*store", r"chemist", r"drug\s*store", r"medicines?\s*bill",
    ]),
    (DocumentType.LAB_REPORT, [
        r"lab\s*report", r"laboratory", r"pathology", r"specimen", r"reference\s*range",
        r"test\s*result", r"sample\s*type", r"hemoglobin", r"\bCBC\b",
    ]),
    (DocumentType.DIAGNOSTIC_REPORT, [
        r"diagnostic\s*report", r"radiology", r"\bMRI\b", r"\bCT\s*scan\b", r"\bX-?Ray\b",
        r"ultrasound", r"impression\s*:", r"findings\s*:",
    ]),
    (DocumentType.DISCHARGE_SUMMARY, [
        r"discharge\s*summary", r"date\s*of\s*admission", r"date\s*of\s*discharge",
        r"discharged\s*on", r"course\s*in\s*hospital",
    ]),
    (DocumentType.DENTAL_REPORT, [
        r"dental", r"dentist", r"tooth", r"teeth", r"\borthodont", r"root\s*canal",
    ]),
    (DocumentType.HOSPITAL_BILL, [
        r"hospital\s*bill", r"invoice", r"clinic", r"hospital", r"total\s*amount",
        r"bill\s*no", r"receipt", r"\bIPD\b", r"\bOPD\b", r"consultation\s*fee",
    ]),
]


def classify_document_type(ocr_text: str, claude_client=None) -> dict:
    """
    Classify a document's type from its raw OCR text.

    Returns {"doc_type": str, "confidence": float} where doc_type is one of
    DocumentType's values (as a plain string).

    If claude_client is None or the Claude call fails, falls back to a
    keyword/regex-based classifier so the pipeline still runs end-to-end
    without an API key.
    """
    if not ocr_text or not ocr_text.strip():
        return {"doc_type": DocumentType.UNKNOWN.value, "confidence": 0.0}

    if claude_client is None:
        return _fallback_classify(ocr_text)

    doc_types_list = ", ".join(f'"{dt.value}"' for dt in DocumentType)
    prompt = CLASSIFY_PROMPT_TEMPLATE.format(ocr_text=ocr_text[:4000], doc_types=doc_types_list)

    try:
        response = claude_client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}]
        )
        raw = response.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        data = json.loads(raw.strip())

        doc_type = str(data.get("doc_type", "UNKNOWN")).upper()
        if doc_type not in DocumentType.__members__:
            doc_type = DocumentType.UNKNOWN.value

        confidence = data.get("confidence", 0.5)
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            confidence = 0.5
        confidence = max(0.0, min(1.0, confidence))

        return {"doc_type": doc_type, "confidence": round(confidence, 2)}

    except Exception as e:
        logger.error(f"Claude document classification failed: {e}")
        result = _fallback_classify(ocr_text)
        result["confidence"] = min(result.get("confidence", 0.4), 0.4)
        return result


def _fallback_classify(ocr_text: str) -> dict:
    """Keyword/regex-based classifier used when no Claude API key is configured."""
    text = ocr_text.lower()

    for doc_type, patterns in _CLASSIFY_KEYWORD_RULES:
        matches = sum(1 for p in patterns if re.search(p, text, re.IGNORECASE))
        if matches:
            # More keyword hits -> higher confidence, capped at 0.75 (regex can't be fully sure)
            confidence = min(0.4 + 0.1 * matches, 0.75)
            return {"doc_type": doc_type.value, "confidence": round(confidence, 2)}

    return {"doc_type": DocumentType.UNKNOWN.value, "confidence": 0.2}


# ─────────────────────────────────────────────────────────────────
# OCR
# ─────────────────────────────────────────────────────────────────

def run_ocr(image_path: str) -> dict:
    """
    Run Tesseract OCR on a .jpg/.png file.
    Returns {"text": str, "confidence": float, "quality": "GOOD"|"DEGRADED"|"UNREADABLE"}
    """
    try:
        img = Image.open(image_path)
        # Basic preprocessing: convert to grayscale for better OCR on phone photos
        gray = img.convert("L")

        text = pytesseract.image_to_string(gray)

        # Use Tesseract's confidence data to estimate quality
        data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT)
        confidences = [int(c) for c in data["conf"] if c != "-1"]
        avg_conf = (sum(confidences) / len(confidences) / 100) if confidences else 0.0

        text_clean = text.strip()
        if not text_clean or avg_conf < 0.25:
            quality = "UNREADABLE"
        elif avg_conf < 0.55:
            quality = "DEGRADED"
        else:
            quality = "GOOD"

        return {"text": text_clean, "confidence": round(avg_conf, 2), "quality": quality}

    except Exception as e:
        logger.error(f"OCR failed for {image_path}: {e}")
        return {"text": "", "confidence": 0.0, "quality": "UNREADABLE", "error": str(e)}


# ─────────────────────────────────────────────────────────────────
# Document Verification
# ─────────────────────────────────────────────────────────────────

def verify_documents(claim_category: str, documents: list[dict]) -> dict:
    """
    documents: list of {"file_id", "file_name", "doc_type", "quality", "patient_name"?}
    Checks (in order): readability -> required types present -> patient name consistency.

    Returns {"passed": bool, "errors": list[str]}
    """
    errors = []

    # 1. Readability
    unreadable = [d for d in documents if d.get("quality") == "UNREADABLE"]
    if unreadable:
        for d in unreadable:
            dtype = d.get("doc_type", "UNKNOWN")
            errors.append(
                f"Document '{d['file_name']}' ({DOC_TYPE_NAMES.get(dtype, dtype)}) could not be read — "
                f"the image appears blurry or too low quality. Please re-upload a clear, "
                f"well-lit photo or scan of this document."
            )
        return {"passed": False, "errors": errors}

    # 2. Required document types present
    required = REQUIRED_DOCS.get(claim_category, [])
    present_types = {d.get("doc_type") for d in documents}
    missing = [r for r in required if r not in present_types]

    if missing:
        present_desc = ", ".join(
            f"'{d['file_name']}' ({DOC_TYPE_NAMES.get(d.get('doc_type', 'UNKNOWN'), d.get('doc_type'))})"
            for d in documents
        )
        for m in missing:
            errors.append(
                f"Missing required document for {claim_category} claim: "
                f"'{DOC_TYPE_NAMES[m]}' is required but was not found. "
                f"Documents uploaded so far: {present_desc}. "
                f"Please upload a '{DOC_TYPE_NAMES[m]}'."
            )
        return {"passed": False, "errors": errors}

    # 3. Patient name consistency
    names = {d["file_name"]: d["patient_name"] for d in documents if d.get("patient_name")}
    unique = set(n.lower().strip().replace(".", "") for n in names.values())
    if len(unique) > 1:
        details = "; ".join(f"'{f}' → '{n}'" for f, n in names.items())
        errors.append(
            f"Documents belong to different patients. Patient names found: {details}. "
            f"All documents in a single claim must belong to the same patient. "
            f"Please re-upload documents for a single patient."
        )
        return {"passed": False, "errors": errors}

    return {"passed": True, "errors": []}


# ─────────────────────────────────────────────────────────────────
# Field Extraction (Claude parses raw OCR text -> structured JSON)
# ─────────────────────────────────────────────────────────────────

EXTRACTION_PROMPT_TEMPLATE = """You are extracting structured data from an Indian medical document.
The text below was produced by OCR (Tesseract) and may contain errors, missing characters,
or garbled words — especially around stamps, handwriting, and signatures.

Document type: {doc_type}

OCR text:
---
{ocr_text}
---

Extract the following fields and respond with ONLY a JSON object (no markdown fences, no preamble):
{{
  "patient_name": "...",
  "doctor_name": "...",
  "doctor_registration": "...",
  "hospital_name": "...",
  "date": "...",
  "diagnosis": "...",
  "treatment": "...",
  "medicines": ["..."],
  "tests_ordered": ["..."],
  "line_items": [{{"description": "...", "amount": 0.0}}],
  "total": 0.0,
  "confidence": 0.0,
  "warnings": ["..."]
}}

Rules:
- Use null for any field you cannot find.
- "confidence" is your own estimate (0.0-1.0) of how reliable this extraction is, given
  OCR quality and document legibility.
- If text is garbled/illegible in places, extract what you can and note it in "warnings".
- Never refuse — always return your best-effort JSON.
- Common Indian medical abbreviations: HTN=Hypertension, T2DM=Type 2 Diabetes,
  URI=Upper Respiratory Infection.
"""


def extract_fields(ocr_text: str, doc_type: str, claude_client=None) -> dict:
    """
    Parse raw OCR text into structured fields using Claude.
    If claude_client is None (no API key), falls back to a minimal regex-based extraction
    so the pipeline still runs end-to-end without an API key.

    Returns a dict matching the JSON schema in EXTRACTION_PROMPT_TEMPLATE.
    """
    if not ocr_text.strip():
        return {
            "patient_name": None, "doctor_name": None, "doctor_registration": None,
            "hospital_name": None, "date": None, "diagnosis": None, "treatment": None,
            "medicines": [], "tests_ordered": [], "line_items": [], "total": None,
            "confidence": 0.2, "warnings": ["No text extracted from document (OCR returned empty)"]
        }

    if claude_client is None:
        return _fallback_extraction(ocr_text, doc_type)

    prompt = EXTRACTION_PROMPT_TEMPLATE.format(doc_type=doc_type, ocr_text=ocr_text[:4000])

    try:
        response = claude_client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}]
        )
        raw = response.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        data = json.loads(raw.strip())
        return data
    except Exception as e:
        logger.error(f"Claude extraction failed: {e}")
        result = _fallback_extraction(ocr_text, doc_type)
        result["warnings"].append(f"LLM extraction failed ({e}); used fallback regex extraction")
        result["confidence"] = min(result.get("confidence", 0.5), 0.4)
        return result


def _fallback_extraction(ocr_text: str, doc_type: str) -> dict:
    """Minimal regex-based extraction used when no Claude API key is configured."""
    import re

    result = {
        "patient_name": None, "doctor_name": None, "doctor_registration": None,
        "hospital_name": None, "date": None, "diagnosis": None, "treatment": None,
        "medicines": [], "tests_ordered": [], "line_items": [], "total": None,
        "confidence": 0.5, "warnings": ["No LLM configured — used basic regex extraction"]
    }

    patient_match = re.search(r"Patient[:\s]+([A-Za-z\s.]+)", ocr_text, re.IGNORECASE)
    if patient_match:
        result["patient_name"] = patient_match.group(1).strip().split("\n")[0][:40]

    doctor_match = re.search(r"Dr\.?\s+([A-Za-z\s.]+)", ocr_text)
    if doctor_match:
        result["doctor_name"] = ("Dr. " + doctor_match.group(1).strip().split("\n")[0])[:40]

    total_match = re.search(r"Total[:\s]*(?:Amount)?[:\s]*₹?\s*([\d,]+\.?\d*)", ocr_text, re.IGNORECASE)
    if total_match:
        try:
            result["total"] = float(total_match.group(1).replace(",", ""))
        except ValueError:
            pass

    return result


# ─────────────────────────────────────────────────────────────────
# Fraud Detection
# ─────────────────────────────────────────────────────────────────

def check_fraud(claim: dict, policy: dict, simulate_failure: bool = False) -> dict:
    """
    Returns {"fraud_score": float, "signals": list[str], "requires_manual_review": bool,
             "skipped": bool, "skip_reason": str|None}
    """
    if simulate_failure:
        return {
            "fraud_score": 0.0, "signals": [], "requires_manual_review": False,
            "skipped": True, "skip_reason": "Simulated TimeoutError in FraudDetectionAgent"
        }

    config = policy.get("fraud_thresholds", {})
    history = claim.get("claims_history", [])
    treatment_date = claim["treatment_date"]
    signals, score = [], 0.0

    same_day_limit = config.get("same_day_claims_limit", 2)
    same_day = [h for h in history if h.get("date") == treatment_date]
    if len(same_day) >= same_day_limit:
        providers = ", ".join(h.get("provider", "Unknown") for h in same_day)
        signals.append(
            f"Unusual same-day claim pattern: {len(same_day)} prior claims on "
            f"{treatment_date} (limit: {same_day_limit}). Providers: {providers}"
        )
        score += 0.4

    monthly_limit = config.get("monthly_claims_limit", 6)
    month = treatment_date[:7]
    monthly = [h for h in history if h.get("date", "")[:7] == month]
    if len(monthly) >= monthly_limit:
        signals.append(f"High claim frequency: {len(monthly)} claims this month (limit: {monthly_limit})")
        score += 0.25

    high_value = config.get("high_value_claim_threshold", 25000)
    if claim["claimed_amount"] > high_value:
        signals.append(f"High-value claim: ₹{claim['claimed_amount']:,.0f} exceeds threshold ₹{high_value:,.0f}")
        score += 0.15

    auto_manual = config.get("auto_manual_review_above", 25000)
    if claim["claimed_amount"] > auto_manual:
        signals.append(f"Auto-flagged for manual review: amount > ₹{auto_manual:,.0f}")
        score = max(score, config.get("fraud_score_manual_review_threshold", 0.80))

    score = min(score, 1.0)
    threshold = config.get("fraud_score_manual_review_threshold", 0.80)
    return {
        "fraud_score": score, "signals": signals,
        "requires_manual_review": score >= threshold or len(same_day) >= same_day_limit,
        "skipped": False, "skip_reason": None
    }


# ─────────────────────────────────────────────────────────────────
# Adjudication
# ─────────────────────────────────────────────────────────────────

def adjudicate(policy_result, fraud_result: dict, parsing_confidence: float,
               component_failures: list[str]) -> dict:
    """
    Combine policy result + fraud signals + component failures into a final decision.
    Priority: fraud manual-review > component failure (hard) > component failure (soft)
              > policy rejection > partial > approved.

    Returns {"decision", "approved_amount", "reason", "confidence_score"}
    """
    # 1. Fraud requires manual review
    if fraud_result["requires_manual_review"] and not fraud_result["skipped"]:
        reason = "Claim flagged for manual review due to suspicious patterns: " + "; ".join(fraud_result["signals"])
        confidence = max(0.7, 1.0 - fraud_result["fraud_score"])
        return {"decision": "MANUAL_REVIEW", "approved_amount": 0.0, "reason": reason, "confidence_score": confidence}

    # 2. Component failure + policy couldn't be evaluated
    if component_failures and not policy_result.passed:
        reason = (f"Claim requires manual review: component failures occurred during processing. "
                  f"Failed: {', '.join(component_failures)}. Policy could not be fully evaluated.")
        return {"decision": "MANUAL_REVIEW", "approved_amount": 0.0, "reason": reason, "confidence_score": 0.4}

    # 3. Component failure but policy completed
    if component_failures and policy_result.passed:
        has_partial = any(li.approved is False for li in policy_result.line_item_decisions)
        decision = "PARTIAL" if has_partial else "APPROVED"
        reason = (
            f"{'Partially approved' if has_partial else 'Approved'} — ₹{policy_result.approved_amount:,.2f}. "
            f"NOTE: Some components failed during processing ({', '.join(component_failures)}). "
            f"Manual review is recommended as processing was incomplete."
        )
        return {"decision": decision, "approved_amount": policy_result.approved_amount, "reason": reason, "confidence_score": 0.6}

    # 4. Policy rejection
    if not policy_result.passed:
        reason = "Claim rejected: " + "; ".join(policy_result.check_failures)
        return {"decision": "REJECTED", "approved_amount": 0.0, "reason": reason, "confidence_score": 0.95}

    # 5. Partial approval (line items)
    if any(li.approved is False for li in policy_result.line_item_decisions):
        rejected = [li for li in policy_result.line_item_decisions if not li.approved]
        approved = [li for li in policy_result.line_item_decisions if li.approved]
        reason = (
            f"Partial approval: ₹{policy_result.approved_amount:,.2f} approved. "
            f"Approved items: {', '.join(li.description for li in approved)}. "
            f"Rejected items: {'; '.join(f'{li.description} (₹{li.amount:,.0f}) — {li.rejection_reason}' for li in rejected)}."
        )
        confidence = min(0.92 * parsing_confidence, 0.97)
        return {"decision": "PARTIAL", "approved_amount": policy_result.approved_amount, "reason": reason, "confidence_score": confidence}

    # 6. Full approval
    steps_desc = [f"{s['name']}: {s.get('note', '')}" for s in policy_result.amount_breakdown.get("steps", [])]
    reason = f"Approved: ₹{policy_result.approved_amount:,.2f}." + (" " + "; ".join(steps_desc) if steps_desc else "")
    confidence = min(0.95 * parsing_confidence, 0.98)
    return {"decision": "APPROVED", "approved_amount": policy_result.approved_amount, "reason": reason, "confidence_score": confidence}
