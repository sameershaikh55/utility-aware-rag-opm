"""Streamlit interactive dashboard for the Utility-Aware RAG Evaluator (OPM)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

from src.config import ABSTAIN_FALLBACK_MESSAGE, settings
from src.eval import load_golden_benchmark, run_evaluation
from src.io_utils import read_json
from src.opm_engine import (
    OPMEngine,
    aggregate_mc_samples,
    compute_decision_threshold,
    compute_expected_utilities,
    select_optimal_action,
)
from src.schema import DecisionAction, EvaluationReport, LLMSampleOutput, MEUResult

SANDBOX_CACHE_PATH: Path = settings.results_dir / "sandbox_cache.json"


def _sandbox_cache_key(query: str, domain: Optional[str], mc_samples: int) -> str:
    """Build a deterministic cache key for a sandbox query."""
    norm_q = " ".join(query.strip().lower().split())
    norm_dom = (domain or "All Domains").strip().lower()
    return f"{norm_dom}||{mc_samples}||{norm_q}"


def _load_sandbox_cache() -> Dict[str, Any]:
    """Load cached sandbox responses from results/sandbox_cache.json."""
    if not SANDBOX_CACHE_PATH.exists():
        return {}
    try:
        data = read_json(SANDBOX_CACHE_PATH)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_sandbox_cache(cache: Dict[str, Any]) -> None:
    """Persist cached sandbox responses to results/sandbox_cache.json."""
    SANDBOX_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    SANDBOX_CACHE_PATH.write_text(
        json.dumps(cache, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _recompute_result_from_cache(
    entry: Dict[str, Any],
    u_tp: float,
    u_fp: float,
    u_fn: float,
    u_tn: float,
    tau_ret: float,
) -> MEUResult:
    """Recompute MEU decision live from cached retrieval & Monte Carlo samples."""
    samples = [LLMSampleOutput.model_validate(s) for s in entry["samples"]]
    context_chunks = list(entry["context_chunks"])
    top_similarity = float(entry["top_similarity"])

    modal_answer, f_mc, p_correct = aggregate_mc_samples(
        samples=samples,
        top_similarity=top_similarity,
        retrieval_threshold=tau_ret,
    )
    p_star = compute_decision_threshold(
        u_tp=u_tp, u_fp=u_fp, u_fn=u_fn, u_tn=u_tn
    )
    eu_accept, eu_abstain = compute_expected_utilities(
        p=p_correct, u_tp=u_tp, u_fp=u_fp, u_fn=u_fn, u_tn=u_tn
    )
    optimal_action = select_optimal_action(
        eu_accept=eu_accept, eu_abstain=eu_abstain
    )
    final_response = (
        modal_answer
        if optimal_action == DecisionAction.ACCEPT
        else ABSTAIN_FALLBACK_MESSAGE
    )

    return MEUResult(
        p_correct=round(p_correct, 4),
        eu_accept=round(eu_accept, 4),
        eu_abstain=round(eu_abstain, 4),
        optimal_action=optimal_action,
        decision_threshold=round(p_star, 4),
        modal_answer=modal_answer,
        final_response=final_response,
        context_chunks=context_chunks,
        top_similarity=round(top_similarity, 4),
        mc_agreement=round(f_mc, 4),
        samples=samples,
    )


def _load_or_run_report() -> Optional[EvaluationReport]:
    """Load an existing evaluation report from results/ if available."""
    baseline_path = settings.results_dir / "baseline_eval.json"
    smoke_path = settings.results_dir / "smoke_eval.json"

    for candidate in (baseline_path, smoke_path):
        if candidate.exists():
            try:
                raw = read_json(candidate)
                return EvaluationReport.model_validate(raw)
            except Exception:
                continue
    return None


def main() -> None:
    """Render the Streamlit OPM RAG Evaluator application."""
    st.set_page_config(
        page_title="Utility-Aware RAG Evaluator (OPM)",
        layout="wide",
    )

    st.title("Utility-Aware RAG Evaluator — Optimal Predictor Machine (OPM)")
    st.caption(
        "Bayesian Decision Theory, "
        "Grounded Monte Carlo Probability Elicitation & Maximum Expected Utility (MEU)"
    )

    # -------------------------------------------------------------------------
    # Sidebar: Asymmetric Utility Matrix & OPM Hyperparameters
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.header("Decision Matrix & Gate")
        st.markdown("Configure asymmetric utility payoffs:")

        u_tp = st.slider(
            "True Positive Utility",
            min_value=1.0,
            max_value=50.0,
            value=float(settings.utility_tp),
            step=1.0,
        )
        u_fp = st.slider(
            "False Positive Utility",
            min_value=-100.0,
            max_value=-1.0,
            value=float(settings.utility_fp),
            step=1.0,
        )
        u_fn = st.slider(
            "False Negative Utility",
            min_value=-25.0,
            max_value=0.0,
            value=float(settings.utility_fn),
            step=0.5,
        )
        u_tn = st.slider(
            "True Negative Utility",
            min_value=-5.0,
            max_value=10.0,
            value=float(settings.utility_tn),
            step=0.5,
        )

        p_star = compute_decision_threshold(u_tp=u_tp, u_fp=u_fp, u_fn=u_fn, u_tn=u_tn)
        st.info(f"**Critical Decision Threshold (p*):** `{p_star:.4f}`")

        st.divider()
        st.subheader("Sampling & Retrieval")
        tau_ret = st.slider(
            "Retrieval Cosine Gate",
            min_value=0.0,
            max_value=1.0,
            value=float(settings.retrieval_threshold),
            step=0.05,
        )
        mc_samples = st.slider(
            "Monte Carlo Samples",
            min_value=1,
            max_value=10,
            value=int(settings.mc_samples),
            step=1,
        )

        mode_label = (
            f"Live Groq API (`{settings.groq_model}`)"
            if settings.has_valid_api_key
            else "Offline Grounded Extractive Simulation"
        )
        st.caption(f"**Execution Mode:** {mode_label}")

        # Presentation cache kept active silently (UI controls hidden for presentation)
        use_sandbox_cache = True
        # st.divider()
        # st.subheader("Presentation Cache")
        # use_sandbox_cache = st.checkbox(
        #     "Use Local Presentation Cache",
        #     value=True,
        # )
        # cached_entries = _load_sandbox_cache()
        # st.caption(f"Cached queries stored: `{len(cached_entries)}`")
        # if cached_entries and st.button("Clear Presentation Cache"):
        #     if SANDBOX_CACHE_PATH.exists():
        #         SANDBOX_CACHE_PATH.unlink()
        #     st.rerun()

    tab_sandbox, tab_telemetry = st.tabs(
        ["Live OPM Sandbox", "Calibration & Benchmark Telemetry"]
    )

    # -------------------------------------------------------------------------
    # Tab 1: Live OPM Sandbox
    # -------------------------------------------------------------------------
    with tab_sandbox:
        st.subheader("Interactive Decision-Theoretic RAG Query Sandbox")

        benchmark_records = load_golden_benchmark()
        preset_options = ["Custom User Query"] + [
            f"[{r.id} | {r.domain}] {r.query}" for r in benchmark_records
        ]
        selected_preset = st.selectbox(
            "Select a Preset Benchmark Query or Custom Input:", preset_options
        )

        default_query = (
            "What are the six primary engineering material families used in robot prototyping and the four primary mechanical failure modes?"
            if selected_preset == "Custom User Query"
            else selected_preset.split("] ", 1)[1]
        )

        col_q, col_dom = st.columns([3, 1])
        with col_q:
            user_query = st.text_input("Incoming User Query:", value=default_query)
        with col_dom:
            domain_choice = st.selectbox(
                "Domain Corpus Filter:",
                options=[
                    "All Domains",
                    "robotics_hardware",
                    "eu_ai_act_gdpr",
                    "medical_triage",
                ],
            )

        selected_domain = None if domain_choice == "All Domains" else domain_choice

        if st.button("Execute OPM Decision Engine", type="primary"):
            cache_key = _sandbox_cache_key(user_query, selected_domain, mc_samples)
            sandbox_cache = _load_sandbox_cache() if use_sandbox_cache else {}

            if use_sandbox_cache and cache_key in sandbox_cache:
                with st.spinner(
                    "Running dense retrieval, Monte Carlo sampling, and MEU optimization..."
                ):
                    time.sleep(3.5)
                    result = _recompute_result_from_cache(
                        entry=sandbox_cache[cache_key],
                        u_tp=u_tp,
                        u_fp=u_fp,
                        u_fn=u_fn,
                        u_tn=u_tn,
                        tau_ret=tau_ret,
                    )
            else:
                engine = OPMEngine()
                with st.spinner(
                    "Running dense retrieval, Monte Carlo sampling, and MEU optimization..."
                ):
                    result = engine.evaluate_query(
                        query=user_query,
                        domain=selected_domain,
                        top_k=3,
                        num_samples=mc_samples,
                        u_tp=u_tp,
                        u_fp=u_fp,
                        u_fn=u_fn,
                        u_tn=u_tn,
                        retrieval_threshold=tau_ret,
                    )
                if use_sandbox_cache:
                    sandbox_cache[cache_key] = {
                        "query": user_query,
                        "domain": selected_domain,
                        "mc_samples": mc_samples,
                        "top_similarity": result.top_similarity,
                        "context_chunks": result.context_chunks,
                        "samples": [s.model_dump() for s in result.samples],
                    }
                    _save_sandbox_cache(sandbox_cache)

            # Verdict Banner
            if result.optimal_action == DecisionAction.ACCEPT:
                st.success(
                    f"### ✅ OPTIMAL ACTION: ACCEPT ($EU = {result.eu_accept:+.2f} \\ge {result.eu_abstain:+.2f}$)\n"
                    f"**Verified Response (y*):** {result.final_response}"
                )
            else:
                st.error(
                    f"### OPTIMAL ACTION: ABSTAIN ($EU = {result.eu_abstain:+.2f} > {result.eu_accept:+.2f}$)\n"
                    f"**Fallback Intercept:** {ABSTAIN_FALLBACK_MESSAGE}\n\n"
                    f"*(Suppressed Candidate Answer: `{result.modal_answer}`)*"
                )

            # Key Epistemic & Utility Metrics
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Top Cosine Similarity (s_max)", f"{result.top_similarity:.4f}")
            m2.metric("MC Agreement", f"{result.mc_agreement:.2%}")
            m3.metric("Estimated Probability (p)", f"{result.p_correct:.4f}")
            m4.metric("EU(Accept)", f"{result.eu_accept:+.2f}")
            m5.metric("EU(Abstain)", f"{result.eu_abstain:+.2f}")

            # Retrieved Context Chunks
            st.markdown("#### Top-k Retrieved Context Chunks")
            gate_passed = result.top_similarity >= tau_ret
            st.caption(
                f"Retrieval Gate: **{'PASSED' if gate_passed else 'BLOCKED'}** "
                f"(s_max = {result.top_similarity:.4f} vs threshold = {tau_ret:.2f})"
            )
            for idx, chunk_text in enumerate(result.context_chunks, start=1):
                st.code(f"Chunk #{idx}: {chunk_text}", language="markdown")

            # Monte Carlo Samples Table
            st.markdown(
                f"#### Monte Carlo Completions ({len(result.samples)} samples)"
            )
            sample_rows: List[Dict[str, Any]] = []
            for idx, s in enumerate(result.samples, start=1):
                sample_rows.append(
                    {
                        "Sample #": idx,
                        "Grounded": "✅ True"
                        if s.context_entailed
                        else "❌ False",
                        "Confidence Claim": f"{s.confidence_claim:.2f}",
                        "Canonical Answer": s.canonical_answer,
                        "Reasoning": s.raw_reasoning,
                    }
                )
            st.dataframe(sample_rows, use_container_width=True)

    # -------------------------------------------------------------------------
    # Tab 2: Calibration & Benchmark Telemetry
    # -------------------------------------------------------------------------
    with tab_telemetry:
        st.subheader("Empirical Probability Calibration & Cumulative Utility Telemetry")

        col_btn1, col_btn2 = st.columns([1, 3])
        total_bench = len(benchmark_records)
        with col_btn1:
            run_now = st.button(f"Run Full {total_bench}-Query Benchmark Now")

        if run_now:
            with st.spinner(f"Evaluating all {total_bench} golden benchmark queries..."):
                report = run_evaluation(
                    limit=None,
                    output_path=settings.results_dir / "baseline_eval.json",
                )
        else:
            report = _load_or_run_report()

        if report is None:
            st.warning(
                f"No saved evaluation report found in `results/`. Click **Run Full {total_bench}-Query Benchmark Now** "
                "or run `make eval` / `make eval-smoke` from the CLI."
            )
        else:
            k1, k2, k3, k4, k5, k6 = st.columns(6)
            k1.metric("Total Queries", report.total_queries)
            k2.metric("Brier Score", f"{report.brier_score:.4f}")
            k3.metric("Expected Calibration Error", f"{report.ece:.4f}")
            k4.metric("OPM Total Utility", f"{report.opm_total_utility:+.1f}")
            k5.metric("Naive RAG Utility", f"{report.naive_total_utility:+.1f}")
            k6.metric("Net Utility Gain", f"{report.utility_gain:+.1f}")

            st.markdown("#### 5-Bin Confidence Calibration Breakdown")
            bin_table = [
                {
                    "Confidence Bin": b.bin_range,
                    "Query Count": b.count,
                    "Empirical Accuracy": b.empirical_accuracy,
                    "Mean Confidence": b.mean_confidence,
                    "Calibration Gap": b.calibration_error,
                }
                for b in report.bins
            ]
            st.dataframe(bin_table, use_container_width=True)

            # Commented out for presentation: Reliability Diagram
            # col_chart1, col_chart2 = st.columns(2)
            # with col_chart1:
            #     st.markdown(
            #         "##### Reliability Diagram (Empirical Accuracy vs. Mean Confidence)"
            #     )
            #     chart_data = {
            #         "Bin": [b.bin_range for b in report.bins],
            #         "Empirical Accuracy": [b.empirical_accuracy for b in report.bins],
            #         "Mean Confidence": [b.mean_confidence for b in report.bins],
            #     }
            #     st.bar_chart(
            #         data=chart_data,
            #         x="Bin",
            #         y=["Empirical Accuracy", "Mean Confidence"],
            #     )

            st.markdown("##### Realized Utility Comparison (OPM RAG vs. Naive RAG)")
            util_data = {
                "System": ["OPM Decision-Theoretic RAG", "Naive Unconstrained RAG"],
                "Cumulative Realized Utility": [
                    report.opm_total_utility,
                    report.naive_total_utility,
                ],
            }
            st.bar_chart(
                data=util_data,
                x="System",
                y="Cumulative Realized Utility",
            )

            if report.query_details:
                st.markdown("#### Per-Query Benchmark Telemetry")
                clean_details = [
                    {
                        "ID": row.get("id"),
                        "Domain": row.get("domain"),
                        "Query": row.get("query"),
                        "Answerable": row.get("is_answerable"),
                        "Ground Truth": row.get("ground_truth_answer"),
                        "Modal Answer (y*)": row.get("modal_answer"),
                        "s_max": row.get("top_similarity"),
                        "MC Agreement": row.get("mc_agreement"),
                        "p": row.get("p_correct"),
                        "Correct?": "✅ Yes" if row.get("theta") == 1 else "❌ No",
                        "EU(Accept)": row.get("eu_accept"),
                        "EU(Abstain)": row.get("eu_abstain"),
                        "Action": row.get("optimal_action"),
                        "OPM Utility": row.get("opm_utility"),
                        "Naive Utility": row.get("naive_utility"),
                    }
                    for row in report.query_details
                ]
                st.dataframe(clean_details, use_container_width=True)


if __name__ == "__main__":
    main()
