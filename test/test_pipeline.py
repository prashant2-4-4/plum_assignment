"""
tests/test_pipeline.py — All 12 test cases from test_cases.json, run through the
LangGraph pipeline end-to-end (graph.process_claim).

These use content_dict (pre-extracted fields) rather than real images, so they exercise
Document Verification -> Fraud Detection -> Policy Engine -> Adjudication without
needing OCR or an Anthropic API key. OCR itself is tested separately in
TestOCR below using a generated sample image.
"""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from graph import process_claim
import agents

POLICY_PATH = str(Path(__file__).parent.parent / "policy_terms.json")
TEST_CASES_PATH = Path(__file__).parent.parent / "test_cases.json"


@pytest.fixture(scope="module")
def test_cases():
    with open(TEST_CASES_PATH) as f:
        return {tc["case_id"]: tc for tc in json.load(f)["test_cases"]}


def _build_documents(tc_input: dict) -> list[dict]:
    """Convert test_cases.json document entries into the pipeline's document format."""
    docs = []
    for d in tc_input.get("documents", []):
        docs.append({
            "file_id": d["file_id"],
            "file_name": d.get("file_name", d["file_id"]),
            "doc_type": d.get("actual_type", "UNKNOWN"),
            "quality": d.get("quality", "GOOD"),
            "patient_name": d.get("patient_name_on_doc") or (d.get("content") or {}).get("patient_name"),
            "content": d.get("content"),
        })
    return docs


def _build_claim(tc_input: dict) -> dict:
    return {
        "member_id": tc_input["member_id"],
        "policy_id": tc_input["policy_id"],
        "claim_category": tc_input["claim_category"],
        "treatment_date": tc_input["treatment_date"],
        "claimed_amount": tc_input["claimed_amount"],
        "hospital_name": tc_input.get("hospital_name"),
        "ytd_claims_amount": tc_input.get("ytd_claims_amount", 0.0),
        "claims_history": tc_input.get("claims_history", []),
        "simulate_component_failure": tc_input.get("simulate_component_failure", False),
    }


def _run(tc):
    claim = _build_claim(tc["input"])
    docs = _build_documents(tc["input"])
    return process_claim(claim, docs, policy_path=POLICY_PATH)


# ─────────────────────────────────────────────────────────────────
# TC001-003: Document verification stops
# ─────────────────────────────────────────────────────────────────

def test_tc001_wrong_document_uploaded(test_cases):
    out = _run(test_cases["TC001"])
    assert out["decision"] is None
    msg = out["user_message"].lower()
    assert "hospital bill" in msg
    assert "prescription" in msg


def test_tc002_unreadable_document(test_cases):
    out = _run(test_cases["TC002"])
    assert out["decision"] is None
    assert "upload" in out["user_message"].lower()


def test_tc003_different_patient_names(test_cases):
    out = _run(test_cases["TC003"])
    assert out["decision"] is None
    msg = out["user_message"].lower()
    assert "rajesh" in msg and "arjun" in msg


# ─────────────────────────────────────────────────────────────────
# TC004, TC010: Approvals with correct math
# ─────────────────────────────────────────────────────────────────

def test_tc004_clean_consultation_approval(test_cases):
    out = _run(test_cases["TC004"])
    assert out["decision"] == "APPROVED"
    assert abs(out["approved_amount"] - 1350) < 5
    assert out["confidence_score"] >= 0.85


def test_tc010_network_discount_then_copay(test_cases):
    out = _run(test_cases["TC010"])
    assert out["decision"] == "APPROVED"
    assert abs(out["approved_amount"] - 3240) < 5


# ─────────────────────────────────────────────────────────────────
# TC005, 007, 008, 012: Rejections
# ─────────────────────────────────────────────────────────────────

def test_tc005_waiting_period_diabetes(test_cases):
    out = _run(test_cases["TC005"])
    assert out["decision"] == "REJECTED"
    assert "waiting" in out["reason"].lower()


def test_tc007_mri_no_pre_auth(test_cases):
    out = _run(test_cases["TC007"])
    assert out["decision"] == "REJECTED"
    assert "pre-auth" in out["reason"].lower()


def test_tc008_per_claim_limit_exceeded(test_cases):
    out = _run(test_cases["TC008"])
    assert out["decision"] == "REJECTED"
    assert "5,000" in out["reason"] or "5000" in out["reason"]
    assert "7,500" in out["reason"] or "7500" in out["reason"]


def test_tc012_excluded_treatment(test_cases):
    out = _run(test_cases["TC012"])
    assert out["decision"] == "REJECTED"
    assert out["confidence_score"] >= 0.90


# ─────────────────────────────────────────────────────────────────
# TC006, 009, 011: Special cases
# ─────────────────────────────────────────────────────────────────

def test_tc006_dental_partial_approval(test_cases):
    out = _run(test_cases["TC006"])
    assert out["decision"] == "PARTIAL"
    assert abs(out["approved_amount"] - 8000) < 5
    assert any(li["approved"] is False for li in out["line_item_decisions"])


def test_tc009_fraud_manual_review(test_cases):
    out = _run(test_cases["TC009"])
    assert out["decision"] == "MANUAL_REVIEW"
    assert len(out["fraud_signals"]) > 0
    assert any("same-day" in s.lower() for s in out["fraud_signals"])


def test_tc011_graceful_degradation(test_cases):
    out = _run(test_cases["TC011"])
    assert out["decision"] in ("APPROVED", "MANUAL_REVIEW")
    assert len(out["component_failures"]) > 0
    assert out["confidence_score"] < 0.85
    failed_steps = [s for s in out["trace"] if s["status"] in ("FAILED", "SKIPPED")]
    assert len(failed_steps) > 0


# ─────────────────────────────────────────────────────────────────
# OCR + extraction smoke tests (no API key required)
# ─────────────────────────────────────────────────────────────────

class TestOCR:

    def test_ocr_on_generated_image(self, tmp_path):
        """Generate a simple text image and confirm Tesseract can read it back."""
        from PIL import Image, ImageDraw

        img = Image.new("RGB", (600, 200), color="white")
        draw = ImageDraw.Draw(img)
        draw.text((20, 20), "Patient: Rajesh Kumar", fill="black")
        draw.text((20, 60), "Diagnosis: Viral Fever", fill="black")
        draw.text((20, 100), "Total: 1500.00", fill="black")

        img_path = tmp_path / "test_prescription.png"
        img.save(img_path)

        result = agents.run_ocr(str(img_path))

        assert result["quality"] in ("GOOD", "DEGRADED")
        assert "Rajesh" in result["text"] or "Patient" in result["text"]

    def test_ocr_on_missing_file_returns_unreadable(self):
        result = agents.run_ocr("/nonexistent/path.png")
        assert result["quality"] == "UNREADABLE"

    def test_fallback_extraction_without_llm(self):
        """extract_fields without a Claude client uses regex fallback, never raises."""
        ocr_text = "Patient: Rajesh Kumar\nDr. Arun Sharma\nTotal: 1500.00"
        result = agents.extract_fields(ocr_text, "PRESCRIPTION", claude_client=None)
        assert result["patient_name"] is not None
        assert "confidence" in result

    def test_extract_fields_empty_text(self):
        result = agents.extract_fields("", "PRESCRIPTION", claude_client=None)
        assert result["confidence"] < 0.5
        assert len(result["warnings"]) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
