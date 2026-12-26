"""SentinelAI Streamlit dashboard."""

from pathlib import Path
import hashlib

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.detect import detect_csv, load_model
from src.explain import build_knowledge_index, explain_attack, retrieve_notes
from src.schema import CLASS_NAMES


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "random_forest.joblib"
KNOWLEDGE_PATH = ROOT / "knowledge"
CHROMA_PATH = ROOT / "models" / "chroma"

load_dotenv(ROOT / ".env")
st.set_page_config(page_title="SentinelAI", page_icon="???", layout="wide")


@st.cache_resource
def cached_model(model_path: str, modified_at: float):
    return load_model(Path(model_path))


@st.cache_resource
def cached_knowledge_index(knowledge_path: str, chroma_path: str):
    return build_knowledge_index(Path(knowledge_path), Path(chroma_path))


st.title("SentinelAI")
st.caption("Network intrusion detection powered by NSL-KDD and Random Forest.")

if not MODEL_PATH.is_file():
    st.warning(
        "No trained model is available. Add NSL-KDD data files at "
        "`data/KDDTrain+.txt` and `data/KDDTest+.txt`, then run "
        "`python src\\train.py`."
    )
    st.stop()

try:
    model = cached_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
except Exception as error:
    st.error(f"Could not load the trained model: {error}")
    st.stop()
uploaded_file = st.file_uploader(
    "Upload a CSV of network connection records",
    type=["csv"],
    help=(
        "Include a header row with all 41 NSL-KDD feature names. "
        "Optional `label` and `difficulty` columns are ignored."
    ),
)

upload_key = None
if uploaded_file is not None:
    upload_key = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
    if st.session_state.get("analysis_key") != upload_key:
        st.session_state.pop("analysis", None)
        st.session_state.pop("explanations", None)
elif "analysis" in st.session_state or "analysis_key" in st.session_state:
    st.session_state.pop("analysis", None)
    st.session_state.pop("analysis_key", None)
    st.session_state.pop("explanations", None)

if uploaded_file is not None and st.button("Analyze connections", type="primary"):
    try:
        st.session_state["analysis"] = detect_csv(uploaded_file, model)
        st.session_state["analysis_key"] = upload_key
    except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
        st.error(f"Could not validate this CSV: {error}")

results = (
    st.session_state.get("analysis")
    if upload_key is not None
    and st.session_state.get("analysis_key") == upload_key
    else None
)
if results is not None:
    predictions = results["predicted_class"]
    alerts = results[results["is_alert"]]
    total = len(results)
    alert_count = len(alerts)
    alert_rate = alert_count / total if total else 0

    metric_columns = st.columns(3)
    metric_columns[0].metric("Connections analyzed", total)
    metric_columns[1].metric("Alerts", alert_count)
    metric_columns[2].metric("Alert rate", f"{alert_rate:.1%}")

    st.subheader("Predicted class distribution")
    counts = predictions.value_counts().reindex(CLASS_NAMES, fill_value=0)
    st.bar_chart(counts.rename_axis("Class").to_frame("Connections"))

    st.subheader("Alerts")
    if alerts.empty:
        st.success("No non-normal records were predicted in this upload.")
    else:
        st.dataframe(alerts, use_container_width=True, hide_index=True)

    st.download_button(
        "Download analyzed CSV",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="sentinelai_results.csv",
        mime="text/csv",
    )

    attack_classes = [
        name for name in CLASS_NAMES if name != "normal" and name in set(predictions)
    ]
    if attack_classes:
        st.subheader("Attack explanations and response guidance")
        st.caption(
            "Gemini receives only each predicted class and retrieved local notes, "
            "not the uploaded connection records."
        )
        if st.button("Explain detected attack types"):
            try:
                collection = cached_knowledge_index(
                    str(KNOWLEDGE_PATH), str(CHROMA_PATH)
                )
                explanations = {}
                for attack_class in attack_classes:
                    notes = retrieve_notes(collection, attack_class)
                    explanations[attack_class] = explain_attack(attack_class, notes)
                st.session_state["explanations"] = explanations
            except Exception as error:
                st.error(f"Could not generate explanations: {error}")

        for attack_class, explanation in st.session_state.get(
            "explanations", {}
        ).items():
            if attack_class in attack_classes:
                with st.expander(attack_class, expanded=True):
                    st.markdown(explanation)
