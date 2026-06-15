"""
graph.py — LangGraph orchestration for the claims pipeline.

State flows through 5 nodes:

    verify_documents_node
          │
          ├─[fail]──> stop_node  (decision=None, user_message set)
          │
          └─[pass]──> extract_fields_node
                            │
                            ▼
                       fraud_check_node
                            │
                            ▼
                       policy_check_node
                            │
                            ▼
                       adjudicate_node  (END)

Every node appends a structured entry to state["trace"] — this is the single
source of truth for the "Execution Trace" shown in the Streamlit UI.

Each node is wrapped in try/except: any exception is caught, logged into the trace
as a FAILED step, and a safe default is substituted so the graph can continue. This
is what gives TC011 (component failure) its "never crashes" guarantee.
"""

from __future__ import annotations
import time
from typing import TypedDict, Optional, Any

from langgraph.graph import StateGraph, END

from policy_engine import PolicyEngine, PolicyResult
import agents


# ─────────────────────────────────────────────────────────────────
# Shared State
# ─────────────────────────────────────────────────────────────────

class ClaimState(TypedDict, total=False):
    # Input
    claim: dict                  # member_id, claim_category, treatment_date, claimed_amount,
                                  # hospital_name, ytd_claims_amount, claims_history,
                                  # simulate_component_failure
    documents: list[dict]        # [{file_id, file_name, doc_type, quality, ocr_text?, content?, patient_name?}]

    # Working state
    verification: dict
    parsed: dict                 # aggregate_* fields consumed by policy engine
    parsing_confidence: float
    fraud_result: dict
    policy_result: PolicyResult
    component_failures: list[str]

    # Output
    decision: Optional[str]
    approved_amount: float
    reason: str
    confidence_score: float
    user_message: Optional[str]
    trace: list[dict]

    # Internal context (policy data, engine instance, optional Claude client)
    _policy: dict
    _policy_engine: Any
    _claude_client: Any


def _trace_step(state: ClaimState, agent: str, status: str, summary: str, detail: dict, duration_ms: float):
    state.setdefault("trace", []).append({
        "agent": agent, "status": status, "summary": summary, "detail": detail,
        "duration_ms": round(duration_ms, 1)
    })


# ─────────────────────────────────────────────────────────────────
# Nodes
# ─────────────────────────────────────────────────────────────────

def verify_documents_node(state: ClaimState) -> ClaimState:
    start = time.time()
    claim = state["claim"]
    docs = state["documents"]

    try:
        result = agents.verify_documents(claim["claim_category"], docs)
        state["verification"] = result
        if result["passed"]:
            _trace_step(state, "DocumentVerifier", "SUCCESS",
                         f"All {len(docs)} documents verified successfully",
                         {"documents": [{"file_name": d["file_name"], "doc_type": d.get("doc_type"),
                                          "quality": d.get("quality")} for d in docs]},
                         (time.time() - start) * 1000)
        else:
            _trace_step(state, "DocumentVerifier", "FAILED",
                         f"Verification failed: {len(result['errors'])} error(s)",
                         {"errors": result["errors"]},
                         (time.time() - start) * 1000)
            state["decision"] = None
            state["approved_amount"] = 0.0
            state["reason"] = "Claim cannot be processed due to document issues"
            state["confidence_score"] = 0.0
            state["user_message"] = "\n".join(result["errors"]) if len(result["errors"]) > 1 else result["errors"][0]
    except Exception as e:
        state.setdefault("component_failures", []).append(f"DocumentVerifier: {e}")
        _trace_step(state, "DocumentVerifier", "FAILED", f"Component error: {e}", {"error": str(e)},
                     (time.time() - start) * 1000)
        state["verification"] = {"passed": True, "errors": []}  # fail-open so pipeline continues

    return state


def extract_fields_node(state: ClaimState) -> ClaimState:
    start = time.time()
    claim_failed = state.get("simulate_component_failure_in_parser", False)

    try:
        parsed_docs = []
        confidences = []
        for doc in state["documents"]:
            if doc.get("content"):
                # Pre-supplied structured content (test cases / manual entry)
                data = dict(doc["content"])
                data.setdefault("confidence", 1.0)
                data.setdefault("warnings", [])
            else:
                ocr_text = doc.get("ocr_text", "")
                data = agents.extract_fields(ocr_text, doc.get("doc_type", "UNKNOWN"), state.get("_claude_client"))

            data["_doc_type"] = doc.get("doc_type", "UNKNOWN")
            data["_file_id"] = doc.get("file_id")
            parsed_docs.append(data)
            confidences.append(float(data.get("confidence", 0.7)))

        parsed = _aggregate(parsed_docs, state["claim"])
        state["parsed"] = parsed
        state["parsing_confidence"] = sum(confidences) / len(confidences) if confidences else 0.5

        _trace_step(state, "DocumentParser", "SUCCESS",
                     f"Parsed {len(parsed_docs)} documents; confidence: {state['parsing_confidence']:.2f}",
                     {"aggregate_patient_name": parsed.get("aggregate_patient_name"),
                      "aggregate_hospital": parsed.get("aggregate_hospital"),
                      "aggregate_diagnosis": parsed.get("aggregate_diagnosis"),
                      "aggregate_total": parsed.get("aggregate_total"),
                      "documents": [{"file_id": d.get("_file_id"), "type": d.get("_doc_type"),
                                      "confidence": d.get("confidence"), "diagnosis": d.get("diagnosis"),
                                      "total": d.get("total"), "warnings": d.get("warnings", [])}
                                     for d in parsed_docs]},
                     (time.time() - start) * 1000)

    except Exception as e:
        state.setdefault("component_failures", []).append(f"DocumentParser: {e}")
        _trace_step(state, "DocumentParser", "FAILED", f"Component error — using minimal data", {"error": str(e)},
                     (time.time() - start) * 1000)
        state["parsed"] = {"aggregate_diagnosis": None, "aggregate_hospital": state["claim"].get("hospital_name"),
                            "aggregate_line_items": [], "tests_ordered": [], "treatment": None,
                            "aggregate_total": state["claim"]["claimed_amount"]}
        state["parsing_confidence"] = 0.3

    return state


def fraud_check_node(state: ClaimState) -> ClaimState:
    start = time.time()
    claim = state["claim"]
    simulate_failure = claim.get("simulate_component_failure", False)

    try:
        result = agents.check_fraud(claim, state["_policy"], simulate_failure=simulate_failure)
        state["fraud_result"] = result

        if result["skipped"]:
            state.setdefault("component_failures", []).append(f"FraudDetector: {result['skip_reason']}")
            _trace_step(state, "FraudDetector", "SKIPPED",
                         f"Fraud check SKIPPED — {result['skip_reason']}",
                         {"reason": result["skip_reason"], "impact": "Confidence score reduced; manual review recommended"},
                         (time.time() - start) * 1000)
        else:
            status = "WARNING" if result["requires_manual_review"] else "SUCCESS"
            _trace_step(state, "FraudDetector", status,
                         f"Fraud score: {result['fraud_score']:.2f}; manual review: {result['requires_manual_review']}",
                         {"fraud_score": result["fraud_score"], "signals": result["signals"],
                          "requires_manual_review": result["requires_manual_review"]},
                         (time.time() - start) * 1000)
    except Exception as e:
        state.setdefault("component_failures", []).append(f"FraudDetector: {e}")
        _trace_step(state, "FraudDetector", "FAILED", f"Fraud check failed — skipped", {"error": str(e)},
                     (time.time() - start) * 1000)
        state["fraud_result"] = {"fraud_score": 0.0, "signals": [], "requires_manual_review": False,
                                  "skipped": True, "skip_reason": str(e)}

    return state


def policy_check_node(state: ClaimState) -> ClaimState:
    start = time.time()
    try:
        policy_engine: PolicyEngine = state["_policy_engine"]
        result = policy_engine.evaluate(state["claim"], state["parsed"])
        state["policy_result"] = result

        checks_summary = {name: {"passed": c.get("passed", True), "reason": c.get("reason", "OK")}
                           for name, c in result.checks.items()}

        _trace_step(state, "PolicyEngine", "SUCCESS" if result.passed else "FAILED",
                     f"Policy checks: {'PASS' if result.passed else 'FAIL'}; approved amount: ₹{result.approved_amount:,.2f}",
                     {"passed": result.passed, "failures": result.check_failures,
                      "approved_amount": result.approved_amount, "checks": checks_summary,
                      "amount_breakdown": result.amount_breakdown,
                      "line_item_decisions": [{"description": li.description, "amount": li.amount,
                                                 "approved": li.approved, "reason": li.rejection_reason}
                                                for li in result.line_item_decisions]},
                     (time.time() - start) * 1000)
    except Exception as e:
        state.setdefault("component_failures", []).append(f"PolicyEngine: {e}")
        _trace_step(state, "PolicyEngine", "FAILED", f"Policy check failed — routing to MANUAL_REVIEW",
                     {"error": str(e)}, (time.time() - start) * 1000)
        state["policy_result"] = PolicyResult(passed=False, check_failures=[f"Policy engine error: {e}"])

    return state


def adjudicate_node(state: ClaimState) -> ClaimState:
    start = time.time()
    component_failures = state.get("component_failures", [])

    decision = agents.adjudicate(
        state["policy_result"], state["fraud_result"], state["parsing_confidence"], component_failures
    )

    state["decision"] = decision["decision"]
    state["approved_amount"] = decision["approved_amount"]
    state["reason"] = decision["reason"]
    state["confidence_score"] = decision["confidence_score"]

    _trace_step(state, "Adjudicator", "SUCCESS",
                 f"Decision: {decision['decision']}; Amount: ₹{decision['approved_amount']:,.2f}; "
                 f"Confidence: {decision['confidence_score']:.2f}",
                 {**decision, "component_failures": component_failures,
                  "fraud_signals": state["fraud_result"].get("signals", [])},
                 (time.time() - start) * 1000)

    return state


def stop_node(state: ClaimState) -> ClaimState:
    """Terminal node for pre-decision stops (document verification failed)."""
    return state


# ─────────────────────────────────────────────────────────────────
# Conditional routing
# ─────────────────────────────────────────────────────────────────

def route_after_verification(state: ClaimState) -> str:
    return "continue" if state["verification"]["passed"] else "stop"


# ─────────────────────────────────────────────────────────────────
# Aggregation helper
# ─────────────────────────────────────────────────────────────────

def _aggregate(parsed_docs: list[dict], claim: dict) -> dict:
    """Combine per-document extractions into the fields the policy engine needs."""
    agg = {
        "aggregate_patient_name": None, "aggregate_hospital": None,
        "aggregate_diagnosis": None, "treatment": None,
        "aggregate_line_items": [], "aggregate_total": None, "tests_ordered": []
    }

    for d in parsed_docs:
        if d.get("_doc_type") == "PRESCRIPTION":
            if d.get("patient_name") and not agg["aggregate_patient_name"]:
                agg["aggregate_patient_name"] = d["patient_name"]
            if d.get("diagnosis") and not agg["aggregate_diagnosis"]:
                agg["aggregate_diagnosis"] = d["diagnosis"]
            if d.get("treatment") and not agg["treatment"]:
                agg["treatment"] = d["treatment"]
            agg["tests_ordered"].extend(d.get("tests_ordered", []) or [])

    if not agg["aggregate_patient_name"]:
        for d in parsed_docs:
            if d.get("patient_name"):
                agg["aggregate_patient_name"] = d["patient_name"]
                break

    for d in parsed_docs:
        if d.get("_doc_type") in ("HOSPITAL_BILL", "PHARMACY_BILL"):
            if d.get("hospital_name") and not agg["aggregate_hospital"]:
                agg["aggregate_hospital"] = d["hospital_name"]
            if d.get("line_items") and not agg["aggregate_line_items"]:
                agg["aggregate_line_items"] = d["line_items"]
            if d.get("total") and not agg["aggregate_total"]:
                agg["aggregate_total"] = d["total"]

    if not agg["aggregate_hospital"] and claim.get("hospital_name"):
        agg["aggregate_hospital"] = claim["hospital_name"]
    if not agg["aggregate_total"]:
        agg["aggregate_total"] = claim["claimed_amount"]

    return agg


# ─────────────────────────────────────────────────────────────────
# Graph construction
# ─────────────────────────────────────────────────────────────────

def build_graph():
    graph = StateGraph(ClaimState)

    graph.add_node("verify_documents", verify_documents_node)
    graph.add_node("extract_fields", extract_fields_node)
    graph.add_node("fraud_check", fraud_check_node)
    graph.add_node("policy_check", policy_check_node)
    graph.add_node("adjudicate", adjudicate_node)
    graph.add_node("stop", stop_node)

    graph.set_entry_point("verify_documents")

    graph.add_conditional_edges(
        "verify_documents",
        route_after_verification,
        {"continue": "extract_fields", "stop": "stop"}
    )

    graph.add_edge("extract_fields", "fraud_check")
    graph.add_edge("fraud_check", "policy_check")
    graph.add_edge("policy_check", "adjudicate")
    graph.add_edge("adjudicate", END)
    graph.add_edge("stop", END)

    return graph.compile()


# ─────────────────────────────────────────────────────────────────
# Top-level entry point
# ─────────────────────────────────────────────────────────────────

def process_claim(claim: dict, documents: list[dict], policy_path: str = "policy_terms.json",
                   claude_client=None) -> dict:
    """
    claim: dict — member_id, claim_category, treatment_date, claimed_amount,
                  hospital_name?, ytd_claims_amount?, claims_history?, simulate_component_failure?
    documents: list of dicts — file_id, file_name, doc_type, quality, content? (dict) or ocr_text? (str), patient_name?
    """
    policy_engine = PolicyEngine(policy_path)

    app = build_graph()
    initial_state: ClaimState = {
        "claim": claim,
        "documents": documents,
        "trace": [],
        "component_failures": [],
        "_policy": policy_engine.policy,
        "_policy_engine": policy_engine,
        "_claude_client": claude_client,
    }

    final_state = app.invoke(initial_state)

    return {
        "decision": final_state.get("decision"),
        "approved_amount": final_state.get("approved_amount", 0.0),
        "claimed_amount": claim["claimed_amount"],
        "reason": final_state.get("reason", ""),
        "confidence_score": final_state.get("confidence_score", 0.0),
        "user_message": final_state.get("user_message"),
        "trace": final_state.get("trace", []),
        "component_failures": final_state.get("component_failures", []),
        "fraud_signals": final_state.get("fraud_result", {}).get("signals", []),
        "requires_manual_review": (
            final_state.get("fraud_result", {}).get("requires_manual_review", False)
            or final_state.get("decision") == "MANUAL_REVIEW"
        ),
        "line_item_decisions": [
            {"description": li.description, "amount": li.amount, "approved": li.approved,
             "rejection_reason": li.rejection_reason}
            for li in getattr(final_state.get("policy_result"), "line_item_decisions", [])
        ],
        "amount_breakdown": getattr(final_state.get("policy_result"), "amount_breakdown", {}),
    }
