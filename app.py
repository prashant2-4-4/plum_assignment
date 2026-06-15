"""
app.py — Streamlit demo console for the Plum Claims Processing pipeline.

Run with:
    streamlit run app.py

Two modes:
  1. "Upload Documents" — upload real .jpg/.png files, runs Tesseract OCR ->
     (optional) Claude extraction -> LangGraph pipeline.
  2. "Test Case Presets" — load any of the 12 assignment test cases with
     pre-extracted fields (no OCR / API key needed) and run the full pipeline,
     or run all 12 at once for the eval report.
"""

import json
import os
import tempfile
from pathlib import Path

import streamlit as st

from graph import process_claim
import agents

st.set_page_config(page_title="Plum Claims Console", page_icon="🩺", layout="wide")

POLICY_PATH = str(Path(__file__).parent / "policy_terms.json")
TEST_CASES_PATH = Path(__file__).parent / "test_cases.json"

CLAIM_CATEGORIES = ["CONSULTATION", "DIAGNOSTIC", "PHARMACY", "DENTAL", "VISION", "ALTERNATIVE_MEDICINE"]


@st.cache_resource
def get_claude_client():
    """Returns an Anthropic client if ANTHROPIC_API_KEY is set, else None."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    try:
        import anthropic
        return anthropic.Anthropic(api_key=api_key)
    except Exception:
        return None


@st.cache_data
def load_policy():
    with open(POLICY_PATH) as f:
        return json.load(f)


@st.cache_data
def load_test_cases():
    with open(TEST_CASES_PATH) as f:
        return json.load(f)["test_cases"]


# ─────────────────────────────────────────────────────────────────
# Rendering helpers
# ─────────────────────────────────────────────────────────────────

DECISION_COLORS = {
    "APPROVED": "🟢", "PARTIAL": "🟡", "REJECTED": "🔴", "MANUAL_REVIEW": "🟣", None: "⛔"
}


def render_result(out: dict):
    decision = out["decision"]

    if decision is None:
        st.error("**⛔ Processing Stopped — Action Required**")
        st.markdown(out["user_message"].replace("\n", "\n\n"))
        render_trace(out["trace"])
        return

    icon = DECISION_COLORS.get(decision, "⚪")
    col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
    with col1:
        st.markdown(f"### {icon} {decision.replace('_', ' ')}")
    with col2:
        st.metric("Approved", f"₹{out['approved_amount']:,.2f}")
    with col3:
        st.metric("Claimed", f"₹{out['claimed_amount']:,.2f}")
    with col4:
        st.metric("Confidence", f"{out['confidence_score']*100:.0f}%")

    st.write(out["reason"])

    badges = []
    if out["requires_manual_review"]:
        badges.append("🚩 Manual review")
    if out["component_failures"]:
        badges.append(f"⚠️ {len(out['component_failures'])} component issue(s)")
    if out["fraud_signals"]:
        badges.append(f"🛈 {len(out['fraud_signals'])} fraud signal(s)")
    if badges:
        st.caption(" · ".join(badges))

    if out["line_item_decisions"]:
        st.markdown("#### Line Item Breakdown")
        rows = []
        for li in out["line_item_decisions"]:
            status = "✅ Approved" if li["approved"] else f"❌ Rejected — {li['rejection_reason']}"
            rows.append({"Description": li["description"], "Amount": f"₹{li['amount']:,.0f}", "Status": status})
        st.table(rows)

    breakdown = out.get("amount_breakdown", {})
    if breakdown.get("steps"):
        st.markdown("#### Amount Calculation")
        rows = [{"Step": "Base Amount", "Adjustment": "—", "Running Total": f"₹{breakdown['base_amount']:,.2f}"}]
        for s in breakdown["steps"]:
            rows.append({
                "Step": f"{s['name']} — {s.get('note','')}",
                "Adjustment": f"₹{s['amount']:,.2f}",
                "Running Total": f"₹{s['running_total']:,.2f}"
            })
        st.table(rows)

    render_trace(out["trace"])


def render_trace(trace: list[dict]):
    st.markdown("#### Execution Trace")
    status_icon = {"SUCCESS": "✅", "WARNING": "⚠️", "FAILED": "❌", "SKIPPED": "⏭️"}
    for step in trace:
        icon = status_icon.get(step["status"], "•")
        with st.expander(f"{icon} **{step['agent']}** — {step['summary']}  ({step['duration_ms']}ms)"):
            st.json(step["detail"])


# ─────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────

st.sidebar.title("🩺 Plum Claims")
st.sidebar.caption("Multi-agent claims processing — demo console")

claude_client = get_claude_client()
if claude_client:
    st.sidebar.success("Anthropic API key detected — Claude will parse OCR text.")
else:
    st.sidebar.warning(
        "No ANTHROPIC_API_KEY set. Real document uploads will use a basic regex "
        "fallback for field extraction (good enough for the demo, not production)."
    )

mode = st.sidebar.radio("Mode", ["Test Case Presets", "Upload Real Documents", "Run Full Eval Suite"])

policy = load_policy()
members = policy["members"]


# ─────────────────────────────────────────────────────────────────
# Mode 1: Test Case Presets
# ─────────────────────────────────────────────────────────────────

if mode == "Test Case Presets":
    st.title("Test Case Presets")
    st.caption("Run any of the 12 assignment test cases through the full LangGraph pipeline.")

    test_cases = load_test_cases()
    options = {f"{tc['case_id']} — {tc['case_name']}": tc for tc in test_cases}
    selected_label = st.selectbox("Choose a test case", list(options.keys()))
    tc = options[selected_label]

    st.write(tc["description"])
    with st.expander("Raw test case input"):
        st.json(tc["input"])

    if st.button("▶ Process Claim", type="primary"):
        inp = tc["input"]
        claim = {
            "member_id": inp["member_id"], "policy_id": inp["policy_id"],
            "claim_category": inp["claim_category"], "treatment_date": inp["treatment_date"],
            "claimed_amount": inp["claimed_amount"], "hospital_name": inp.get("hospital_name"),
            "ytd_claims_amount": inp.get("ytd_claims_amount", 0.0),
            "claims_history": inp.get("claims_history", []),
            "simulate_component_failure": inp.get("simulate_component_failure", False),
        }
        docs = []
        for d in inp.get("documents", []):
            docs.append({
                "file_id": d["file_id"], "file_name": d.get("file_name", d["file_id"]),
                "doc_type": d.get("actual_type", "UNKNOWN"), "quality": d.get("quality", "GOOD"),
                "patient_name": d.get("patient_name_on_doc") or (d.get("content") or {}).get("patient_name"),
                "content": d.get("content"),
            })

        with st.spinner("Running pipeline..."):
            out = process_claim(claim, docs, policy_path=POLICY_PATH, claude_client=claude_client)

        st.divider()
        render_result(out)


# ─────────────────────────────────────────────────────────────────
# Mode 2: Upload Real Documents
# ─────────────────────────────────────────────────────────────────

elif mode == "Upload Real Documents":
    st.title("Submit a Claim")
    st.caption("Upload .jpg/.png documents — Tesseract OCR reads them, Claude (if configured) "
               "extracts structured fields, then the full pipeline runs.")

    col1, col2 = st.columns(2)
    with col1:
        member_options = {f"{m['member_id']} — {m['name']} ({m['relationship']})": m["member_id"] for m in members}
        member_label = st.selectbox("Member", list(member_options.keys()))
        member_id = member_options[member_label]
        category = st.selectbox("Claim Category", CLAIM_CATEGORIES)
        treatment_date = st.date_input("Treatment Date").isoformat()
    with col2:
        claimed_amount = st.number_input("Claimed Amount (₹)", min_value=0.0, value=1500.0, step=100.0)
        hospital_name = st.text_input("Hospital / Clinic Name (optional)")
        ytd_amount = st.number_input("YTD Claims Amount (₹)", min_value=0.0, value=0.0, step=100.0)

    simulate_failure = st.checkbox("Simulate component failure (tests graceful degradation)")

    st.markdown("#### Documents")
    n_docs = st.number_input("Number of documents", min_value=1, max_value=5, value=2)

    uploaded_docs = []
    for i in range(n_docs):
        uploaded_file = st.file_uploader(f"Document {i+1} file (.jpg/.png)", type=["jpg", "jpeg", "png"], key=f"file_{i}")
        if uploaded_file:
            uploaded_docs.append({"file": uploaded_file})

    if st.button("▶ Process Claim", type="primary"):
        if not uploaded_docs:
            st.error("Please upload at least one document.")
        else:
            claim = {
                "member_id": member_id, "policy_id": policy["policy_id"],
                "claim_category": category, "treatment_date": treatment_date,
                "claimed_amount": claimed_amount, "hospital_name": hospital_name or None,
                "ytd_claims_amount": ytd_amount, "claims_history": [],
                "simulate_component_failure": simulate_failure,
            }

            docs = []
            with st.spinner("Running OCR on uploaded documents..."):
                for i, ud in enumerate(uploaded_docs):
                    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(ud["file"].name).suffix) as tmp:
                        tmp.write(ud["file"].read())
                        tmp_path = tmp.name

                    ocr_result = agents.run_ocr(tmp_path)
                    os.unlink(tmp_path)

                    classification = agents.classify_document_type(ocr_result["text"], claude_client)
                    detected_type = classification["doc_type"]

                    docs.append({
                        "file_id": f"F{i+1:03d}", "file_name": ud["file"].name,
                        "doc_type": detected_type, "quality": ocr_result["quality"],
                        "ocr_text": ocr_result["text"], "patient_name": None,
                    })

                    with st.expander(f"OCR result — {ud['file'].name} (quality: {ocr_result['quality']})"):
                        st.markdown(
                            f"**Detected document type:** {agents.DOC_TYPE_NAMES.get(detected_type, detected_type)} "
                            f"({classification['confidence']*100:.0f}% confidence)"
                        )
                        st.text(ocr_result["text"] or "(no text extracted)")

            with st.spinner("Running pipeline..."):
                out = process_claim(claim, docs, policy_path=POLICY_PATH, claude_client=claude_client)

            st.divider()
            render_result(out)


# ─────────────────────────────────────────────────────────────────
# Mode 3: Run Full Eval Suite
# ─────────────────────────────────────────────────────────────────

else:
    st.title("Full Eval Suite — All 12 Test Cases")
    st.caption("Runs every test case in test_cases.json through the pipeline and checks the result "
               "against the expected outcome.")

    if st.button("▶ Run All 12 Test Cases", type="primary"):
        test_cases = load_test_cases()
        results = []

        progress = st.progress(0)
        for i, tc in enumerate(test_cases):
            inp = tc["input"]
            claim = {
                "member_id": inp["member_id"], "policy_id": inp["policy_id"],
                "claim_category": inp["claim_category"], "treatment_date": inp["treatment_date"],
                "claimed_amount": inp["claimed_amount"], "hospital_name": inp.get("hospital_name"),
                "ytd_claims_amount": inp.get("ytd_claims_amount", 0.0),
                "claims_history": inp.get("claims_history", []),
                "simulate_component_failure": inp.get("simulate_component_failure", False),
            }
            docs = []
            for d in inp.get("documents", []):
                docs.append({
                    "file_id": d["file_id"], "file_name": d.get("file_name", d["file_id"]),
                    "doc_type": d.get("actual_type", "UNKNOWN"), "quality": d.get("quality", "GOOD"),
                    "patient_name": d.get("patient_name_on_doc") or (d.get("content") or {}).get("patient_name"),
                    "content": d.get("content"),
                })

            out = process_claim(claim, docs, policy_path=POLICY_PATH, claude_client=claude_client)
            expected = tc.get("expected", {})

            # Simple match check
            match = True
            details = []
            exp_decision = expected.get("decision")
            if exp_decision is not None:
                ok = out["decision"] == exp_decision
                details.append(f"Decision: expected={exp_decision}, got={out['decision']}")
                match = match and ok
            else:
                ok = out["decision"] is None
                details.append(f"Decision: expected=null (stop), got={out['decision']}")
                match = match and ok

            exp_amount = expected.get("approved_amount")
            if exp_amount is not None:
                ok = abs(out["approved_amount"] - exp_amount) < 5
                details.append(f"Amount: expected=₹{exp_amount:,.0f}, got=₹{out['approved_amount']:,.0f}")
                match = match and ok

            results.append({"case_id": tc["case_id"], "case_name": tc["case_name"],
                             "match": match, "details": details, "out": out})
            progress.progress((i + 1) / len(test_cases))

        passed = sum(1 for r in results if r["match"])
        st.success(f"**{passed}/{len(results)} test cases passed**")

        for r in results:
            icon = "✅" if r["match"] else "❌"
            with st.expander(f"{icon} {r['case_id']} — {r['case_name']}"):
                for d in r["details"]:
                    st.write(f"- {d}")
                st.divider()
                render_result(r["out"])
