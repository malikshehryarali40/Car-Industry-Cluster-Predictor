"""Car Industry Cluster Predictor — inference-only dashboard for the saved KNN pipeline."""
from __future__ import annotations

from pathlib import Path
import logging
import math

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "car_industry_knn_pipeline.joblib"
FEATURES = ["ModelYear", "Year", "UnitsSold", "IllustrativePriceUSD_Min", "IllustrativePriceUSD_Max"]
INTEGER_FEATURES = {"ModelYear", "Year", "UnitsSold"}
DEFAULT_VALUES = {
    "ModelYear": 2024, "Year": 2023, "UnitsSold": 125000,
    "IllustrativePriceUSD_Min": 18000.0, "IllustrativePriceUSD_Max": 30000.0,
}
FIELD_LABELS = {
    "ModelYear": "Model year",
    "Year": "Sales year",
    "UnitsSold": "Units sold",
    "IllustrativePriceUSD_Min": "Minimum illustrative price (USD)",
    "IllustrativePriceUSD_Max": "Maximum illustrative price (USD)",
}
LOGGER = logging.getLogger(__name__)

STYLE = """
<style>
:root {
  --car-ink:#142339; --car-muted:#56647a; --car-line:#d8dee8;
  --car-paper:#f3f5f8; --car-blue:#1460bd; --car-orange:#bd5a26;
}
.stApp { background:var(--car-paper); color:var(--car-ink); }
[data-testid="stHeader"] {background:rgba(243,245,248,.95)}
[data-testid="stMainBlockContainer"] { max-width:1180px; padding-top:4.2rem; padding-bottom:2rem; }
.ci-mast {display:flex; align-items:center; justify-content:space-between; gap:12px; margin-bottom:14px;}
.ci-brand {display:flex; align-items:center; gap:11px; color:var(--car-ink); font-size:20px; font-weight:820; letter-spacing:-.035em;}
.ci-mark {display:grid; place-items:center; width:35px;height:35px; border-radius:11px; background:#183250; color:white;font-size:18px;}
.ci-tag {font:700 10px system-ui; letter-spacing:.12em; color:#4c5f76; border:1px solid #c9d3e0; border-radius:30px; padding:7px 11px;white-space:nowrap;}
.ci-hero {position:relative; display:grid; grid-template-columns:minmax(0,1.6fr) minmax(180px,1fr); gap:30px;
  padding:34px 38px; border-radius:23px; overflow:hidden; isolation:isolate;
  background:linear-gradient(120deg,#14263e 0%,#203c55 74%,#244a68); color:#fff;}
.ci-hero:before {content:"";position:absolute; inset:0 0 0 57%;background:
  repeating-linear-gradient(90deg,#ffffff10 0 1px,transparent 1px 29px),
  repeating-linear-gradient(0deg,#ffffff10 0 1px,transparent 1px 29px);
  mask-image:linear-gradient(90deg,transparent,#000);pointer-events:none}
.ci-hero-content {z-index:1}
.ci-eyebrow {font:800 11px system-ui; letter-spacing:.17em; color:#ffbe8e;}
.ci-hero h1 {font-size:clamp(29px,4.7vw,46px); line-height:1.08; margin:12px 0 10px; padding:0;color:#fff;letter-spacing:-.045em;}
.ci-hero p {font:15px/1.6 system-ui;color:#d7e1ec; max-width:530px; margin:0;}
.ci-bands {display:flex;gap:7px; flex-wrap:wrap;margin-top:19px}
.ci-bands span {padding:6px 11px; border:1px solid #58718b; background:#293f58; border-radius:50px;color:#f1f7ff;font:700 11px system-ui;}
.ci-drawing {display:grid; place-items:center; z-index:1; overflow:hidden; min-height:138px;}
.ci-drawing svg {width:100%; max-width:295px;}
.ci-grid {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:11px;margin:2px 0 6px;}
.ci-metric {background:white;border:1px solid var(--car-line);border-radius:15px;padding:14px 17px;}
.ci-metric b {display:block;color:var(--car-ink);font-size:27px;letter-spacing:-.04em;}
.ci-metric small {display:block;color:var(--car-muted);font:12px/1.4 system-ui;}
.ci-metric .ci-over {font:800 10px system-ui;color:var(--car-blue);letter-spacing:.11em;}
.st-key-car_input, .st-key-car_result {background:#fff;border:1px solid var(--car-line);border-radius:19px;padding:18px; color:var(--car-ink);}
[data-testid="stForm"] {border:0;padding:0}
.ci-kicker {font:800 10px system-ui;letter-spacing:.14em;color:var(--car-blue);}
.ci-section h2 {font-size:24px;margin:5px 0 5px;padding:0;color:var(--car-ink);letter-spacing:-.035em;}
.ci-section p {color:var(--car-muted);font:13px/1.45 system-ui;margin:0;}
.ci-empty {padding:25px 15px; border:1px dashed #c4d2e3; border-radius:13px;
  background:#f7f9fc;color:var(--car-muted);font:14px/1.6 system-ui;}
.ci-result {background:#183250;border:1px solid #183250;border-radius:15px;padding:17px 19px;display:flex;justify-content:space-between;align-items:center;gap:15px;}
.ci-result small {font:800 10px system-ui;color:#f2b386;letter-spacing:.1em;text-transform:uppercase;display:block}
.ci-result b {font:800 31px system-ui;color:#fff;letter-spacing:-.04em;}
.ci-result span {font:12px system-ui;color:#d9e5f2;}
.ci-prob-row {margin:12px 0; font:13px system-ui;color:#31445e;}
.ci-prob-label {display:flex;justify-content:space-between;gap:8px;margin-bottom:5px;}
.ci-prob-track {height:7px;background:#e8edf4;border-radius:99px;overflow:hidden;}
.ci-prob-track span {height:100%;display:block;background:#86a6c7;border-radius:99px;}
.ci-prob-row.ci-winning .ci-prob-track span {background:#1460bd;}
.stApp [data-testid="stCaptionContainer"] p, .stApp [data-testid="stWidgetLabel"] p {color:var(--car-muted)}
.stApp [data-testid="stNumberInput"] input {background:#fff;color:#13243a;}
.stApp [data-testid="stNumberInput"] [data-baseweb="input"] {background:#fff;color:#13243a;}
.stApp [data-testid="stNumberInput"] button {background:#edf1f6;color:#334b62;}
.stApp [data-testid="stFormSubmitButton"] button {background:#1460bd;color:#fff;border:0;border-radius:12px;font-weight:750;min-height:43px;}
.stApp [data-testid="stExpander"] details {background:white;color:#142339;border-color:var(--car-line);}
.stApp [data-testid="stExpander"] summary, .stApp [data-testid="stExpander"] p,
.st-key-car_input [data-testid="stMarkdownContainer"] p, .st-key-car_result [data-testid="stMarkdownContainer"] p {color:#334762;}
.ci-foot {font:12px/1.5 system-ui;color:#65748a;padding-top:9px;border-top:1px solid var(--car-line);}
@media(max-width:740px) {
 [data-testid="stMainBlockContainer"] {padding:3.75rem 1rem 1.3rem;}
 .ci-hero {grid-template-columns:1fr;padding:24px 19px;gap:0;border-radius:17px;}
 .ci-drawing {display:none;}
 .ci-grid {grid-template-columns:repeat(3,minmax(0,1fr));gap:6px;}
 .ci-metric {padding:10px 7px;}
 .ci-metric b {font-size:20px;}
 .ci-metric small {font-size:10px;}
 .ci-tag {letter-spacing:.03em;font-size:9px;padding:5px 6px;}
 .ci-brand {font-size:17px;}
 [data-testid="stHorizontalBlock"]:has(.st-key-car_input) {flex-direction:column;}
 [data-testid="stHorizontalBlock"]:has(.st-key-car_input)>[data-testid="stColumn"]{width:100%!important;flex:auto!important;}
 .st-key-car_input,.st-key-car_result {padding:13px;}
}
.ci-drawing {background-image:url("data:image/svg+xml;charset=UTF-8,%3Csvg%20viewBox%3D%220%200%20310%20162%22%20fill%3D%22none%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%0A%20%20%20%3Cpath%20d%3D%22M22%20112%20L26%2093%20Q42%2080%2083%2075%20L118%2040%20Q159%2022%20196%2040%20L238%2074%20Q276%2080%20288%2095%20L291%20119%20L261%20119%20Q245%2094%20229%20119%20L84%20119%20Q69%2092%2051%20119%20L22%20119%20Z%22%20fill%3D%22%2335617e%22%20fill-opacity%3D%22.6%22%20stroke%3D%22%23acccd9%22%20stroke-width%3D%222%22%2F%3E%0A%20%20%20%3Cpath%20d%3D%22M93%2075%20L125%2045%20Q155%2033%20191%2047%20L222%2075%20Z%22%20fill%3D%22%23152d45%22%20stroke%3D%22%238cb2cb%22%2F%3E%0A%20%20%20%3Cpath%20d%3D%22M158%2038V108%22%20stroke%3D%22%239cbdd1%22%20stroke-opacity%3D%22.6%22%2F%3E%0A%20%20%20%3Ccircle%20cx%3D%2267%22%20cy%3D%22120%22%20r%3D%2220%22%20fill%3D%22%23152c43%22%20stroke%3D%22%23b9d3df%22%20stroke-width%3D%222%22%2F%3E%3Ccircle%20cx%3D%22244%22%20cy%3D%22120%22%20r%3D%2220%22%20fill%3D%22%23152c43%22%20stroke%3D%22%23b9d3df%22%20stroke-width%3D%222%22%2F%3E%0A%20%20%20%3Cpath%20d%3D%22M25%2095L48%2094M264%2091L286%2094%22%20stroke%3D%22%23ffbd8e%22%20stroke-width%3D%225%22%20stroke-linecap%3D%22round%22%2F%3E%0A%20%20%20%3Cpath%20d%3D%22M22%20149H292%22%20stroke%3D%22%238db2c9%22%20stroke-opacity%3D%22.5%22%20stroke-dasharray%3D%225%206%22%2F%3E%0A%20%20%3C%2Fsvg%3E");background-size:contain;background-position:center;background-repeat:no-repeat;}
.stApp [data-testid="stFormSubmitButton"] button p {color:#fff!important;font-weight:750;}
.st-key-car_input [data-testid="stCaptionContainer"] p,.st-key-car_result [data-testid="stCaptionContainer"] p {color:#56647a!important;opacity:1;}
</style>
"""
HERO = """
<div class="ci-mast">
 <div class="ci-brand"><span class="ci-mark" aria-hidden="true">◩</span> Car Industry Intelligence</div>
 <span class="ci-tag">MACHINE LEARNING / KNN</span>
</div>
<section class="ci-hero">
 <div class="ci-hero-content">
  <span class="ci-eyebrow">AUTOMOTIVE MARKET SEGMENTATION</span>
  <h1>Predict a vehicle sales cluster.</h1>
  <p>Enter a sales record and price range to reproduce the saved K-Means grouping with a trained K-Nearest Neighbors classifier.</p>
  <div class="ci-bands"><span>5 model features</span><span>4 clusters</span><span>Saved pipeline</span></div>
 </div>
 <div class="ci-drawing" aria-hidden="true">

 </div>
</section>
<div class="ci-grid">
 <div class="ci-metric"><span class="ci-over">MODEL</span><b>KNN</b><small>3 neighbors · distance weight</small></div>
 <div class="ci-metric"><span class="ci-over">OUTPUT SPACE</span><b>4</b><small>K-Means-generated cluster IDs</small></div>
 <div class="ci-metric"><span class="ci-over">SAVED STUDY</span><b>99.8%</b><small>Reported held-out cluster agreement, not market accuracy</small></div>
</div>
"""

def validate_car_data(data: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Preserve feature order, training ranges, numeric type and price ordering."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")
    if data.empty:
        raise ValueError("At least one vehicle record is required.")
    if data.columns.duplicated().any():
        raise ValueError("Duplicate input columns are not supported.")
    features = bundle["features"]
    missing = [column for column in features if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required fields: {', '.join(missing)}")
    result = data[features].copy()
    for column in features:
        if any(isinstance(value, (bool, np.bool_)) for value in result[column]):
            raise ValueError(f"{FIELD_LABELS[column]} must be a number.")
        result[column] = pd.to_numeric(result[column], errors="coerce")
    if result.isna().any().any() or not np.isfinite(result.to_numpy(dtype=float)).all():
        raise ValueError("All input fields must contain finite numbers.")
    for column in features:
        low, high = bundle["feature_ranges"][column]["min"], bundle["feature_ranges"][column]["max"]
        if not result[column].between(low, high).all():
            raise ValueError(f"{FIELD_LABELS[column]} must be between {low:g} and {high:g} (training range).")
        if column in INTEGER_FEATURES:
            if not np.equal(result[column].to_numpy(dtype=float), np.floor(result[column].to_numpy(dtype=float))).all():
                raise ValueError(f"{FIELD_LABELS[column]} must be a whole number.")
            result[column] = result[column].astype("int64")
    if (result["IllustrativePriceUSD_Min"] > result["IllustrativePriceUSD_Max"]).any():
        raise ValueError("Minimum illustrative price cannot exceed the maximum.")
    return result

@st.cache_resource(show_spinner=False)
def load_model_bundle(model_path: str, modified_ns: int) -> dict:
    """Load only the fixed repository checkpoint; no user supplied pickle files."""
    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or list(bundle.get("features", [])) != FEATURES:
        raise ValueError("Unexpected model feature metadata.")
    if "model" not in bundle or "feature_ranges" not in bundle:
        raise ValueError("Missing model metadata.")
    if tuple(map(int, bundle["model"].classes_)) != (0, 1, 2, 3):
        raise ValueError("Unexpected saved cluster labels.")
    for feature in FEATURES:
        rng = bundle["feature_ranges"][feature]
        if not (math.isfinite(float(rng["min"])) and math.isfinite(float(rng["max"])) and rng["min"] <= rng["max"]):
            raise ValueError("Invalid saved model range.")
    return bundle


def score_panel(prediction: int, labels: list[int], probabilities: list[float]) -> str:
    # Cluster labels are validated integers, not arbitrary HTML input.
    winning_share = probabilities[labels.index(prediction)]
    ordered = sorted(zip(labels, probabilities), key=lambda pair: (-pair[1], pair[0]))
    body = [
        f'<div class="ci-result"><div><small>Assigned cluster</small><b>Cluster {prediction}</b>'
        f'</div><div><small>Vote share</small><b>{winning_share:.1%}</b></div></div>'
    ]
    for label, score in ordered:
        width = min(100.0, max(0.0, score * 100))
        body.append(
            f'<div class="ci-prob-row {"ci-winning" if label == prediction else ""}">'
            f'<div class="ci-prob-label"><span>Cluster {label}</span><b>{width:.1f}%</b></div>'
            f'<div class="ci-prob-track" aria-hidden="true"><span style="width:{width:.4f}%"></span></div></div>'
        )
    return "".join(body)


def _field(feature: str, ranges: dict):
    low = ranges[feature]["min"]
    high = ranges[feature]["max"]
    default = min(max(DEFAULT_VALUES[feature], low), high)
    help_text = f"Observed training range: {low:g} to {high:g}."
    if feature in INTEGER_FEATURES:
        if low == high:
            # Avoid min==max widget constraints; the fixed training value is not editable.
            return st.number_input(FIELD_LABELS[feature], value=int(low), step=1, disabled=True,
                                   help=help_text, key=feature)
        return st.number_input(FIELD_LABELS[feature], min_value=int(low), max_value=int(high), value=int(default),
                               step=1, help=help_text, key=feature)
    return st.number_input(FIELD_LABELS[feature], min_value=float(low), max_value=float(high), value=float(default),
                           step=100.0, format="%.2f", help=help_text, key=feature)


def main():
    st.set_page_config(page_title="Car Industry Intelligence · Cluster Predictor", page_icon="🚗", layout="wide")
    st.html(STYLE)
    st.html(HERO)
    if not MODEL_PATH.is_file():
        st.error("Model file missing. Restore car_industry_knn_pipeline.joblib beside app.py.")
        st.stop()
    try:
        model_bundle = load_model_bundle(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
    except Exception:
        LOGGER.exception("Unable to load the bundled KNN pipeline")
        st.error("The saved model could not be loaded. Use the original checkpoint and the Python 3.12 requirements.")
        st.stop()
    model = model_bundle["model"]
    ranges = model_bundle["feature_ranges"]
    left, right = st.columns([1.2, 1], gap="medium")
    with left:
        with st.container(key="car_input"):
            st.html('<section class="ci-section"><span class="ci-kicker">01 / DATA ENTRY</span>'
                    '<h2>Vehicle sales record</h2><p>All fields are constrained to the saved training domain.</p></section>')
            with st.form("car_prediction_form"):
                first, second = st.columns(2)
                with first:
                    model_year = _field("ModelYear", ranges)
                with second:
                    sales_year = _field("Year", ranges)
                units = _field("UnitsSold", ranges)
                p1, p2 = st.columns(2)
                with p1:
                    price_min = _field("IllustrativePriceUSD_Min", ranges)
                with p2:
                    price_max = _field("IllustrativePriceUSD_Max", ranges)
                st.caption("Model year is fixed to 2024 because the training dataset contains only that model year.")
                submitted = st.form_submit_button("Validate and predict cluster", width="stretch", type="primary")
            if submitted:
                st.session_state.pop("car_prediction", None)
                try:
                    entered = pd.DataFrame([dict(zip(FEATURES, [model_year, sales_year, units, price_min, price_max]))])
                    validated = validate_car_data(entered, model_bundle)
                    prediction = int(model.predict(validated)[0])
                    labels = list(map(int, model.classes_))
                    probabilities = list(map(float, model.predict_proba(validated)[0]))
                    if prediction not in labels or not all(math.isfinite(x) and 0 <= x <= 1 for x in probabilities):
                        raise RuntimeError("Invalid probability output.")
                    st.session_state.car_prediction = (prediction, labels, probabilities, validated)
                    st.success("Input validated. The saved pipeline returned a cluster.")
                except (ValueError, TypeError) as error:
                    st.error(f"Input validation failed: {error}")
                except Exception:
                    LOGGER.exception("Saved KNN pipeline prediction failed")
                    st.error("Prediction failed. Check the original checkpoint and the pinned environment.")
    with right:
        with st.container(key="car_result"):
            st.html('<section class="ci-section"><span class="ci-kicker">02 / CLUSTER OUTPUT</span>'
                    '<h2>Model assignment</h2><p>Distance-weighted KNN votes across the four labels.</p></section>')
            result = st.session_state.get("car_prediction")
            if result is not None:
                prediction, labels, probabilities, validated = result
                st.html(score_panel(prediction, labels, probabilities))
                st.caption("Last submitted record. Vote shares are not calibrated probabilities or independently verified sales categories.")
                st.markdown("**Validated input**")
                st.dataframe(validated.rename(columns=FIELD_LABELS).T.rename(columns={0:"Value"}),
                             width="stretch")
            else:
                st.html('<div class="ci-empty"><strong>Ready for inference.</strong><br>'
                        'Submit a valid sales record on the left to view its assigned cluster and vote shares. '
                        'No prediction is shown before submission.</div>')
    with st.expander("Model card · study metrics, input boundaries and limitations"):
        st.markdown(
            "**Selected model:** K-Nearest Neighbors · standard scaler · 3 distance-weighted neighbors. "
            "The target is K-Means-generated cluster ID 0–3. The original README reports 99.8% test accuracy "
            "and 0.994299 cross-validation macro F1 for reproducing those cluster IDs; these are not "
            "independent measurements of real-world market outcomes."
        )
        st.dataframe(pd.DataFrame([{"Field":FIELD_LABELS[f], "Observed minimum":ranges[f]["min"],
                                    "Observed maximum":ranges[f]["max"]} for f in FEATURES]),
                     hide_index=True, width="stretch")
        st.caption("Illustrative USD price values are inputs, not live quotes or valuation advice. "
                   "The model uses the original saved pipeline without retraining.")
    st.html('<div class="ci-foot">Shehryar Ali · Car Industry Cluster Predictor · Inference-only dashboard</div>')


if __name__ == "__main__":
    main()
