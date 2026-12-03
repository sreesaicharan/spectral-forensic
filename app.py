"""Spectral Forensics: Mission Control (Streamlit app)

Run with:   streamlit run app.py

Every number on screen is computed live by the same modules the command-line
pipeline uses. Nothing is hard-coded.

Design notes
------------
Palette    ivory #F4F0E6 on warm charcoal #0F0C04, one accent (amber #CF9802).
Type       Newsreader (headings, figures) + Instrument Sans (interface).
Rule       Amber is reserved for the primary action, the selected tab,
           active status and the headline verdict figure.
The Streamlit theme itself (sliders, toggles, progress, tables) is set in
.streamlit/config.toml, so keep that file next to this one.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402

from config import ROOT, load_config, resolve_config  # noqa: E402
from data_engine.dataset_loader import export_processed, is_processed, load_dataset, load_metadata  # noqa: E402
from data_engine.spectral_analysis import calculate_cva  # noqa: E402
from data_engine.graph_algorithms import component_visit_order  # noqa: E402
from data_engine.spatial_analysis import compare_spatial_methods, summarize_comparison  # noqa: E402
from mesa_system.investigation_model import CLASS_NAMES, run_full_investigation  # noqa: E402
from research_module import visualization as viz  # noqa: E402
from research_module.baseline import run_baseline  # noqa: E402
from research_module.evaluation import evaluate, predicted_change  # noqa: E402
from research_module.run_experiments import run_suite  # noqa: E402
from research_module.synthetic_generator import ensure_demo_dataset  # noqa: E402

st.set_page_config(page_title="Spectral Forensics", page_icon="🛰️", layout="wide")

# --------------------------------------------------------------- design tokens
# Muted text is #A29D90 rather than the brief's #77736A: the latter is only
# 4:1 on the dark ground, the former is 7:1. #77736A is kept for rules and
# non-essential detail.
CSS = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600&family=Newsreader:opsz,wght@6..72,400;6..72,500&display=swap');

  :root {
    --bg: #0F0C04;
    --surface: #17130A;
    --raised: #1F1A0E;
    --line: #2A2518;
    --line-strong: #3E3823;
    --text: #F4F0E6;
    --muted: #A29D90;
    --faint: #77736A;
    --accent: #CF9802;
    --accent-hover: #E2AB14;
    --on-accent: #0F0C04;
    --genuine: #8FAE7E;
    --noise: #C4694F;
    --uncertain: #CF9802;
    --none: #77736A;
    --radius: 6px;
    --serif: 'Newsreader', Georgia, 'Times New Roman', serif;
    --sans: 'Instrument Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
  }

  /* ---- base ---- */
  .stApp { background: var(--bg); color: var(--text); font-family: var(--sans); }
  .stApp p, .stApp li, .stApp label, .stApp [data-testid="stMarkdownContainer"],
  .stApp [data-testid="stCaptionContainer"] { font-family: var(--sans); }
  .stApp p, .stApp li { color: var(--text); line-height: 1.6; }
  .stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p {
    color: var(--muted); font-size: .86rem; line-height: 1.5;
  }
  header[data-testid="stHeader"] { background: transparent; }
  .block-container { padding-top: 2.4rem; padding-bottom: 4rem; max-width: 76rem; }
  hr { border-color: var(--line); }

  /* ---- headings ---- */
  .stApp h1, .stApp h2, .stApp h3 {
    font-family: var(--serif); font-weight: 500; color: var(--text); letter-spacing: -.01em;
  }
  .stApp h3 { font-size: 1.55rem; line-height: 1.25; margin-bottom: .4rem; }
  .stApp h4 {
    font-family: var(--sans); font-weight: 600; font-size: 1rem; color: var(--text);
    margin: 2rem 0 .3rem 0; padding-top: 1.2rem; border-top: 1px solid var(--line);
  }
  [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h4 { border: 0; padding: 0; }

  /* ---- masthead ---- */
  .masthead { padding: .2rem 0 1.6rem 0; margin-bottom: 1rem; border-bottom: 1px solid var(--line); }
  .masthead .kicker { color: var(--accent); font-size: .9rem; font-weight: 500; margin-bottom: .5rem; }
  .masthead h1 {
    margin: 0; font-family: var(--serif); font-weight: 400; font-size: 2.9rem;
    line-height: 1.05; letter-spacing: -.02em; color: var(--text);
  }
  .masthead p { margin: .8rem 0 0 0; max-width: 38rem; color: var(--muted); font-size: 1.05rem; line-height: 1.55; }
  .masthead p b { color: var(--text); font-weight: 500; font-style: italic; }

  /* ---- sidebar: flat, full height ---- */
  [data-testid="stSidebar"] { background: var(--surface); border-right: 1px solid var(--line); }
  [data-testid="stSidebarContent"] { scrollbar-width: thin; scrollbar-color: var(--line-strong) transparent; }
  [data-testid="stSidebarHeader"] { padding: .8rem 1.2rem 0 1.2rem; }
  [data-testid="stSidebarUserContent"] { padding: .2rem 1.2rem 1.6rem 1.2rem; }
  .side-title {
    font-family: var(--serif); font-size: 1.25rem; color: var(--text);
    margin: 1.7rem 0 .6rem 0; padding-top: 1.3rem; border-top: 1px solid var(--line);
  }
  .side-title.first { margin-top: .2rem; padding-top: 0; border-top: 0; }
  [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { font-size: .84rem; }

  /* scene source: selectable rows */
  [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] { gap: .45rem; }
  [data-testid="stSidebar"] [data-testid="stRadio"] label {
    width: 100%; padding: .6rem .8rem; background: var(--bg);
    border: 1px solid var(--line); border-radius: var(--radius);
    transition: border-color .15s ease, background-color .15s ease;
  }
  [data-testid="stSidebar"] [data-testid="stRadio"] label:hover { border-color: var(--line-strong); }
  [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    border-color: var(--accent); background: rgba(207,152,2,.08);
  }
  [data-testid="stSidebar"] [data-testid="stRadio"] label p { color: var(--text); font-size: .88rem; line-height: 1.4; }

  /* sliders */
  div[data-baseweb="slider"] div[role="slider"] {
    width: 16px; height: 16px; background-color: var(--accent);
    border: 2px solid var(--surface); box-shadow: 0 0 0 1px var(--accent);
  }
  [data-testid="stSliderThumbValue"] { color: var(--accent); font-weight: 600; font-variant-numeric: tabular-nums; }
  [data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] { color: var(--faint); font-size: .75rem; }

  /* number input steppers, toggle label */
  [data-testid="stNumberInputStepUp"], [data-testid="stNumberInputStepDown"] {
    background: transparent; color: var(--muted); transition: color .15s ease;
  }
  [data-testid="stNumberInputStepUp"]:hover, [data-testid="stNumberInputStepDown"]:hover { color: var(--accent); }
  [data-testid="stSidebar"] [data-testid="stCheckbox"] p { color: var(--text); font-size: .9rem; }

  /* investigator chips */
  [data-testid="stPills"] { gap: .4rem; }
  button[data-testid="stBaseButton-pills"] {
    background: var(--bg); color: var(--muted); border: 1px solid var(--line-strong);
    min-height: 0; padding: .3rem .75rem; font-size: .85rem;
  }
  button[data-testid="stBaseButton-pills"]:hover { border-color: var(--accent); color: var(--text); }
  button[data-testid="stBaseButton-pillsActive"] {
    background: rgba(207,152,2,.14); color: var(--text); border: 1px solid var(--accent);
    min-height: 0; padding: .3rem .75rem; font-size: .85rem;
  }

  /* launch button */
  [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
    padding: .7rem 1rem; font-size: .95rem; margin-top: .8rem;
  }

  /* ---- tabs ---- */
  .stTabs [data-baseweb="tab-list"] { gap: 1.8rem; border-bottom: 1px solid var(--line); }
  .stTabs [data-baseweb="tab"] {
    padding: .7rem 0; background: transparent; color: var(--muted);
    font-family: var(--sans); font-size: .96rem; font-weight: 500;
    transition: color .15s ease;
  }
  .stTabs [data-baseweb="tab"]:hover { color: var(--text); }
  .stTabs [aria-selected="true"] { color: var(--text); }
  .stTabs [data-baseweb="tab-highlight"] { background-color: var(--accent); height: 2px; }
  .stTabs [data-baseweb="tab-border"] { background-color: var(--line); }

  /* ---- buttons ---- */
  .stButton > button, button[data-testid^="stBaseButton"] {
    border-radius: var(--radius); font-family: var(--sans); font-weight: 500;
    transition: background-color .15s ease, border-color .15s ease, color .15s ease;
  }
  button[data-testid="stBaseButton-primary"], .stButton > button[kind="primary"] {
    background: var(--accent); color: var(--on-accent); border: 1px solid var(--accent); font-weight: 600;
  }
  button[data-testid="stBaseButton-primary"]:hover, .stButton > button[kind="primary"]:hover {
    background: var(--accent-hover); border-color: var(--accent-hover); color: var(--on-accent);
  }
  button[data-testid="stBaseButton-secondary"], .stButton > button[kind="secondary"] {
    background: transparent; color: var(--text); border: 1px solid var(--line-strong);
  }
  button[data-testid="stBaseButton-secondary"]:hover, .stButton > button[kind="secondary"]:hover {
    border-color: var(--accent); color: var(--text); background: transparent;
  }
  .stButton > button:disabled { opacity: .4; }
  .stButton > button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

  /* ---- inputs ---- */
  div[data-baseweb="input"], div[data-baseweb="base-input"], div[data-baseweb="select"] > div {
    background: var(--bg); border-color: var(--line-strong); border-radius: var(--radius);
  }
  div[data-baseweb="input"]:focus-within, div[data-baseweb="select"] > div:focus-within {
    border-color: var(--accent);
  }
  span[data-baseweb="tag"] { background: rgba(207,152,2,.16); color: var(--text); border-radius: 4px; }
  .stApp label, .stApp [data-testid="stWidgetLabel"] p { color: var(--muted); font-size: .86rem; font-weight: 500; }

  /* ---- metrics ---- */
  div[data-testid="stMetric"] { padding: .2rem 0; }
  div[data-testid="stMetricLabel"] p { color: var(--muted); font-size: .84rem; }
  div[data-testid="stMetricValue"] {
    color: var(--text); font-family: var(--serif); font-weight: 400;
    font-size: 2rem; font-variant-numeric: lining-nums tabular-nums;
  }

  /* ---- notices (empty, info, warning, error) ---- */
  div[data-testid="stAlert"] {
    background: var(--surface); border: 1px solid var(--line); border-left: 2px solid var(--accent);
    border-radius: var(--radius); color: var(--text);
  }
  div[data-testid="stAlert"] p { color: var(--text); }

  /* ---- expander ---- */
  div[data-testid="stExpander"] { border: 1px solid var(--line); border-radius: var(--radius); background: transparent; }
  div[data-testid="stExpander"] summary { color: var(--text); }

  /* ---- progress ---- */
  .stProgress > div > div > div > div { background-color: var(--accent); }
  .stProgress > div > div > div { background-color: var(--line); }

  /* ---- agent board ---- */
  .agent { padding: .9rem 0 .3rem 0; border-top: 1px solid var(--line-strong); }
  .agent .name { font-family: var(--serif); font-size: 1.3rem; color: var(--text); line-height: 1.2; }
  .agent .role { color: var(--muted); font-size: .88rem; line-height: 1.45; margin: .35rem 0 .5rem 0; min-height: 2.6rem; }
  .agent .status { font-size: .82rem; font-weight: 600; }
  .agent .status.on { color: var(--accent); }
  .agent .status.off { color: var(--faint); }

  /* ---- verdict ---- */
  .verdict { padding: 1.4rem 0 1.6rem 0; margin-bottom: 1.4rem; border-bottom: 1px solid var(--line); }
  .verdict .label { color: var(--muted); font-size: .9rem; margin-bottom: .2rem; }
  .verdict .figure {
    font-family: var(--serif); font-weight: 400; font-size: 4.2rem; line-height: 1;
    color: var(--accent); letter-spacing: -.02em; font-variant-numeric: lining-nums;
  }
  .verdict .sentence { margin-top: .7rem; max-width: 40rem; color: var(--text); font-size: 1.05rem; line-height: 1.55; }
  .tally { padding: .7rem 0 .4rem 0; border-top: 2px solid var(--line-strong); }
  .tally .name { color: var(--muted); font-size: .9rem; }
  .tally .count {
    font-family: var(--serif); font-size: 2rem; line-height: 1.2; color: var(--text);
    font-variant-numeric: lining-nums tabular-nums;
  }

  /* ---- explain ---- */
  .step { display: grid; grid-template-columns: 3rem 1fr; gap: .4rem; padding: 1rem 0; border-top: 1px solid var(--line); }
  .step .num { font-family: var(--serif); font-size: 1.5rem; color: var(--accent); line-height: 1.2; }
  .step .title { font-weight: 600; color: var(--text); margin-bottom: .2rem; }
  .step .text { color: var(--muted); max-width: 44rem; line-height: 1.6; }

  /* ---- small screens ---- */
  @media (max-width: 760px) {
    .block-container { padding: 1.4rem 1rem 3rem 1rem; }
    .masthead h1 { font-size: 2.1rem; }
    .masthead p { font-size: 1rem; }
    .verdict .figure { font-size: 3.2rem; }
    .stTabs [data-baseweb="tab-list"] { gap: 1.1rem; overflow-x: auto; }
    .agent .role { min-height: 0; }
    .step { grid-template-columns: 2.2rem 1fr; }
  }
  @media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

st.markdown(
    '<div class="masthead"><div class="kicker">Mission control</div><h1>Spectral Forensics</h1>'
    "<p>Six software agents investigate <b>why</b> a satellite scene changed, "
    "not just <b>whether</b> it changed.</p></div>",
    unsafe_allow_html=True,
)

# Evidence maps share one warm sequential scale: dark = no evidence, ivory = strong.
EVIDENCE_CMAP = LinearSegmentedColormap.from_list(
    "evidence", ["#17130A", "#6B4E04", "#CF9802", "#F4F0E6"]
)

AGENT_CARDS = [
    ("spectral", "Spectral Agent", "Did the material's colour signature change? (SAM angle + CVA size)"),
    ("wavelet", "Wavelet Agent", "Is the change broad and structural, or sharp and fine-scale?"),
    ("temporal", "Temporal Agent", "Is the difference between the two dates substantial?"),
    ("spatial", "Spatial Agent", "Uses BFS graph connectivity to find coherent change clusters, Algorithims to check result metrics
    ."),
    ("noise", "Noise Agent", "Could this be a disturbance: isolated, sharp, or weakly supported?"),
    ("decision", "Decision Agent", "Weighs all evidence and gives a verdict, or 'uncertain' when agents disagree."),
]
VERDICT_STYLE = {
    0: ("No change", "#77736A"),
    1: ("Genuine change", "#8FAE7E"),
    2: ("Noise-suspected", "#C4694F"),
    3: ("Uncertain / conflicting", "#CF9802"),
}


@st.cache_data(show_spinner="Loading scene ...")
def load_scene(source_key: str, data_dir: str, seed: int):
    path = Path(data_dir)
    cfg = resolve_config({"random_seed": seed})
    meta = load_metadata(path)
    t1, t2, gt = load_dataset(path, cfg["dataset"]["expected_bands"], cfg["dataset"]["mat_keys"])
    return t1, t2, gt, meta


def scene_source(choice: str, seed: int):
    if choice.startswith("Hermiston"):
        cfg = load_config()
        processed = ROOT / cfg["dataset"]["processed_dir"]
        if is_processed(processed):
            return "hermiston", processed, None

        raw = ROOT / cfg["dataset"]["raw_dir"]
        if raw.exists() and any(raw.rglob("*.mat")):
            try:
                with st.spinner("Preparing the local Hermiston MAT files ..."):
                    export_processed(
                        raw,
                        processed,
                        cfg["dataset"]["expected_bands"],
                        cfg["dataset"]["mat_keys"],
                    )
                return "hermiston", processed, None
            except Exception as exc:
                return None, None, f"Could not prepare the raw dataset at {raw}: {exc}"

        return None, None, (
            f"No prepared arrays were found at {processed}, and no MATLAB files were found under {raw}. "
            "This app copy cannot access the local dataset. Run it from the project folder that contains "
            "your dataset, or prepare/copy the data into dataset/processed."
        )
    demo = ensure_demo_dataset(ROOT / "dataset" / "demo", resolve_config({"random_seed": seed}))
    return "demo", demo, None


# ------------------------------------------------------------------ sidebar
base_cfg = load_config()
with st.sidebar:
    st.markdown('<div class="side-title first">Case file</div>', unsafe_allow_html=True)
    choice = st.radio(
        "Scene source",
        ["Demo scene (synthetic, ground truth known)", "Hermiston dataset (processed folder)"],
        index=0,
    )
    seed = st.number_input("Random seed", value=int(base_cfg["random_seed"]), step=1)
    source_key, data_dir, source_error = scene_source(choice, int(seed))
    if source_key is None:
        st.warning(source_error or "Hermiston is unavailable. Showing the demo scene.")
        source_key, data_dir, _ = scene_source("Demo", int(seed))

    st.markdown('<div class="side-title">Detective settings</div>', unsafe_allow_html=True)
    st.caption("Proposed starting values. Move them to see how each decision changes.")
    dec = base_cfg["decision"]
    genuine_min = st.slider("Genuine-change threshold (G)", 0.0, 1.0, float(dec["genuine_min"]), 0.01)
    noise_high = st.slider("Noise-suspicion threshold (N)", 0.0, 1.0, float(dec["noise_high"]), 0.01)
    candidate_k = st.slider("Candidate sensitivity (k sigma)", 0.0, 3.0, float(base_cfg["spectral"]["candidate_k"]), 0.1)
    count_uncertain = st.toggle("Count 'uncertain' as change", value=bool(dec["count_uncertain_as_change"]))

    st.markdown('<div class="side-title">Ablation playground</div>', unsafe_allow_html=True)
    agent_names = {"spectral": "Spectral", "wavelet": "Wavelet", "temporal": "Temporal",
                   "spatial": "Spatial", "noise": "Noise"}
    enabled = st.pills(
        "Active investigators",
        options=list(agent_names), selection_mode="multi", default=list(agent_names),
        format_func=lambda k: agent_names[k],
    )
    enabled = enabled or []
    st.caption(f"{len(enabled)} of {len(agent_names)} active. The Decision Agent always runs.")
    if not enabled:
        st.error("Enable at least one investigator.")
    run = st.button("Launch investigation", type="primary", disabled=not enabled, width="stretch")

live_cfg = resolve_config({
    "random_seed": int(seed),
    "spectral": {"candidate_k": candidate_k},
    "decision": {"genuine_min": genuine_min, "noise_high": noise_high,
                 "count_uncertain_as_change": count_uncertain},
    "enabled_agents": enabled or ["spectral"],
})
t1, t2, gt, meta = load_scene(source_key, str(data_dir), int(seed))
has_truth = bool(meta.get("is_synthetic")) or source_key == "hermiston"

if run:
    with st.spinner("Agents are investigating ..."):
        st.session_state["result"] = run_full_investigation(t1, t2, live_cfg)
        st.session_state.pop("graph_search", None)
        st.session_state["baseline"] = run_baseline(
            st.session_state["result"]["t1"], st.session_state["result"]["t2"],
            st.session_state["result"]["valid"], base_cfg["baseline"]["k"],
        )
        st.session_state["scene_key"] = (source_key, int(seed))
result = st.session_state.get("result")
if result is not None and st.session_state.get("scene_key") != (source_key, int(seed)):
    st.info("The scene or seed changed. Launch the investigation again to refresh results.")

tab_scene, tab_board, tab_verdict, tab_spatial, tab_lab, tab_explain = st.tabs(
    ["The scene", "Agent board", "Verdict", "Spatial comparison", "Experiment lab", "Keywords"]
)

# ------------------------------------------------------------------ scene
with tab_scene:
    st.subheader(meta.get("name", "Scene"))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Image size", f"{t1.shape[0]} × {t1.shape[1]}")
    c2.metric("Spectral bands", t1.shape[2])
    c3.metric("Acquisition", "2 dates")
    c4.metric("Labelled change pixels", f"{int(gt.sum()):,}" if has_truth else "unknown")
    st.caption("Two satellite observations of the same place. Bright regions in the change map are where the scene differs most.")
    fig = viz.plot_scene(t1, t2, gt if has_truth else None, fractions=tuple(base_cfg["display_bands_fraction"]))
    st.pyplot(fig)
    plt.close(fig)
    with st.expander("What am I looking at?"):
        st.write("The left two panels show each date as a false-colour picture built from three spectral bands. "
                 "The right panel shows the size of the spectral change at every pixel. "
                 "The agents never see the reference map on the far right: it is only used to score their answers.")

# ------------------------------------------------------------------ agent board
with tab_board:
    if result is None:
        st.info("Press **Launch investigation** in the sidebar to send the agents out.")
    else:
        st.caption("Each agent is a real Mesa agent. Its heat map is the evidence it wrote to the shared record.")
        reports = result["agent_reports"]
        layout = st.columns(3)
        for idx, (key, name, role) in enumerate(AGENT_CARDS):
            with layout[idx % 3]:
                evidence = result.get(key) if key != "decision" else result["final_score"]
                active = key == "decision" or key in result["available"]
                mean_val = float(evidence[result["valid"]].mean()) if active else float("nan")
                status = "Active" if active else "Benched"
                st.markdown(
                    f'<div class="agent"><div class="name">{name}</div>'
                    f'<div class="role">{role}</div>'
                    f'<div class="status {"on" if active else "off"}">{status}</div></div>',
                    unsafe_allow_html=True,
                )
                if active and not np.isnan(mean_val):
                    st.metric("Average score", f"{mean_val:.2f}")
                    st.progress(min(max(mean_val, 0.0), 1.0))
                    hm, ax = plt.subplots(figsize=(3.2, 2.6))
                    ax.imshow(evidence, cmap=EVIDENCE_CMAP, vmin=0, vmax=1)
                    ax.axis("off")
                    viz._style(hm)
                    st.pyplot(hm)
                    plt.close(hm)
                    report_key = "Decision Agent" if key == "decision" else name
                    if report_key in reports:
                        st.caption(" · ".join(f"{k}: {v}" for k, v in reports[report_key].items()
                                              if k not in ("note",) and not isinstance(v, (list, dict)))[:240])
        st.markdown("#### Evidence exchange log")
        st.caption("Every message written to the shared investigation record, in the order it happened.")
        log_df = pd.DataFrame(result["exchange_log"])
        if not log_df.empty:
            st.dataframe(log_df, width="stretch", hide_index=True)

# ------------------------------------------------------------------ verdict
with tab_verdict:
    if result is None:
        st.info("Launch the investigation to see the verdict.")
    else:
        verdict = result["classification_map"]
        valid = result["valid"]
        pct_genuine = 100.0 * np.sum(verdict[valid] == 1) / max(valid.sum(), 1)
        st.markdown(
            f'<div class="verdict"><div class="label">Case verdict</div>'
            f'<div class="figure">{pct_genuine:.1f}%</div>'
            f'<div class="sentence">of the valid pixels are classified by the agents as '
            f"<b>genuine change</b>. Each candidate was explained by its evidence, "
            f"not by a single threshold.</div></div>",
            unsafe_allow_html=True,
        )
        cols = st.columns(4)
        for col, code in zip(cols, [1, 2, 3, 0]):
            label, colour = VERDICT_STYLE[code]
            col.markdown(
                f'<div class="tally" style="border-top-color:{colour}">'
                f'<div class="name">{label}</div>'
                f'<div class="count">{int(np.sum(verdict == code)):,}</div></div>',
                unsafe_allow_html=True,
            )
        fig = viz.plot_classification(result, gt if has_truth else None)
        st.pyplot(fig)
        plt.close(fig)

        if has_truth:
            pred = predicted_change(result, count_uncertain)
            multi = evaluate(pred, gt.astype(bool), valid)
            base = evaluate(st.session_state["baseline"]["change_map"], gt.astype(bool), valid)
            table = pd.DataFrame([
                {"method": "Baseline (SAM+CVA threshold)", **{k: base[k] for k in ("precision", "recall", "f1", "false_positive_rate")}},
                {"method": "Multi-agent investigation", **{k: multi[k] for k in ("precision", "recall", "f1", "false_positive_rate")}},
            ])
            st.markdown("#### Scored against the reference map")
            st.dataframe(table.style.format({c: "{:.3f}" for c in table.columns if c != "method"}),
                         width="stretch", hide_index=True)
        else:
            st.info("No reference labels for this scene, so no accuracy scores are shown.")

# ------------------------------------------------------------------ spatial method comparison
CANDIDATE_CMAP = ListedColormap(["#17130A", "#CF9802"])

PAINTER_PRESETS = {
    "Two touching pixels": [(2, 5), (2, 6)],
    "Gap of one": [(2, 5), (2, 7)],
    "Diagonal pair": [(2, 5), (3, 6)],
    "3×3 block + lone pixel": [(r, c) for r in range(2, 5) for c in range(3, 6)] + [(7, 7)],
    "Scattered noise": [(0, 1), (1, 7), (3, 4), (5, 9), (7, 2), (8, 6), (9, 0)],
    "Blank (draw your own)": [],
}


@st.cache_data(show_spinner="Measuring change ...")
def cached_cva(_t1, _t2, source_key: str, seed: int):
    """CVA magnitude for the loaded scene. The arrays are not hashed; the key is (source, seed)."""
    return calculate_cva(_t1, _t2)


@st.cache_data(show_spinner="Comparing the methods ...")
def cached_compare(change, valid, k, scale, connectivity, match_local):
    comparison = compare_spatial_methods(
        change, k=k, component_scale=scale, valid=valid, connectivity=connectivity,
        repeats=5, local_connectivity=connectivity if match_local else 8,
    )
    comparison["summary"] = summarize_comparison(comparison)
    return comparison


def paint_grid(preset_name: str) -> np.ndarray:
    """Let the person edit a 10×10 grid of candidate pixels (one editor per preset)."""
    base = np.zeros((10, 10), dtype=bool)
    for rr, cc in PAINTER_PRESETS[preset_name]:
        base[rr, cc] = True
    frame = pd.DataFrame(base, columns=[str(i) for i in range(10)])
    edited = st.data_editor(
        frame, key=f"spatial_paint_{preset_name}", hide_index=False, width="stretch",
        column_config={str(i): st.column_config.CheckboxColumn(str(i), width="small") for i in range(10)},
    )
    return edited.to_numpy(dtype=bool)


def draw_score_panel(ax, data, title, cmap, vmin, vmax, annotate, mask=None):
    """One heat-map panel. Numbers are printed on small grids only."""
    image = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=11, loc="left", pad=8)
    ax.set_xticks([]); ax.set_yticks([])
    if annotate and mask is not None:
        for rr, cc in zip(*np.nonzero(mask)):
            value = float(data[rr, cc])
            ax.text(cc, rr, f"{value:.2f}", ha="center", va="center", fontsize=7,
                    color="#0F0C04" if value > 0.6 else "#F4F0E6")
    return image


def draw_visit_order(ax, candidates, order, title):
    """Zoom on one region and show the order in which a traversal reached each pixel."""
    width = candidates.shape[1]
    rows, cols = zip(*[divmod(n, width) for n in order])
    r0, r1 = max(min(rows) - 1, 0), min(max(rows) + 2, candidates.shape[0])
    c0, c1 = max(min(cols) - 1, 0), min(max(cols) + 2, width)
    crop = np.zeros((r1 - r0, c1 - c0), dtype=float)
    for rank, node in enumerate(order):
        rr, cc = divmod(node, width)
        crop[rr - r0, cc - c0] = (rank + 1) / len(order)
    shown = np.ma.masked_equal(crop, 0)
    ax.imshow(np.ones_like(crop), cmap=ListedColormap(["#17130A"]), vmin=0, vmax=1)
    ax.imshow(shown, cmap=EVIDENCE_CMAP, vmin=0, vmax=1.15, interpolation="nearest")
    if len(order) <= 60:
        for rank, node in enumerate(order):
            rr, cc = divmod(node, width)
            value = (rank + 1) / len(order)
            ax.text(cc - c0, rr - r0, str(rank + 1), ha="center", va="center", fontsize=8,
                    fontweight="bold", color="#0F0C04" if value > 0.6 else "#F4F0E6")
    ax.set_title(title, fontsize=11, loc="left", pad=8)
    ax.set_xticks([]); ax.set_yticks([])


with tab_spatial:
    st.subheader("Spatial method comparison")
    st.write(
        "Are the changed pixels clumped into a region, or scattered like noise? "
        "Two ways to score that are compared below, using the same candidate pixels."
    )
    guide = st.columns(2)
    guide[0].markdown("**Local score**  \nLooks one step around each pixel: what share of its neighbours changed?")
    guide[1].markdown("**Component score**  \nFollows the whole chain of touching pixels and scores the region by its size.")

    # ---- 1. controls
    st.markdown("#### 1 · Choose what to compare")
    with st.container(border=True):
        top = st.columns([1.2, 1, 1])
        comparison_source = top[0].radio("Input", ["Loaded scene", "10×10 painter"],
                                         horizontal=True, key="spatial_compare_source")
        connectivity = top[1].radio("Neighbour rule", [4, 8], horizontal=True,
                                    format_func=lambda x: f"{x}-way", key="spatial_compare_connectivity",
                                    help="4-way: up/down/left/right. 8-way: also diagonals.")
        scale_value = top[2].slider("Component scale", 1.0, 30.0, 8.0, 1.0, key="spatial_compare_scale",
                                    help="Larger = a region must be bigger to earn full support.")
        painter = comparison_source == "10×10 painter"
        if painter:
            preset_name = st.selectbox("Start from a preset (then click cells to edit)",
                                       list(PAINTER_PRESETS), key="spatial_compare_preset")
            painted = paint_grid(preset_name)
            k_value = 0.0  # painted cells are candidates by definition
        else:
            k_value = st.slider("Candidate sensitivity k (candidate = mean + k·std)", 0.0, 3.0, 1.0, 0.1,
                                key="spatial_compare_k", help="Lower k marks more pixels as candidates.")
        match_local = st.checkbox(
            "Use the same neighbour rule for the local score", value=True, key="spatial_match_local",
            help="On: only the scoring idea differs. Off: local scoring always uses the 3×3 window (8 neighbours).",
        )

    if painter:
        comparison_change = painted.astype(np.float32)
        comparison_valid = np.ones((10, 10), dtype=bool)
    else:
        comparison_change = cached_cva(t1, t2, source_key, int(seed))
        comparison_valid = result["valid"] if result is not None else np.isfinite(comparison_change)

    comparison = cached_compare(comparison_change, comparison_valid, float(k_value), float(scale_value),
                                int(connectivity), bool(match_local))
    candidates = comparison["candidates"]
    summary = comparison["summary"]
    small = max(candidates.shape) <= 20

    # ---- 2. result
    st.markdown("#### 2 · What each method sees")
    stats = st.columns(4)
    stats[0].metric("Candidate pixels", f"{summary['candidates']:,}")
    stats[1].metric("Connected regions", f"{summary['regions']:,}")
    stats[2].metric("Isolated pixels", f"{summary['isolated']:,}")
    stats[3].metric("Largest region", f"{summary['largest']:,} px")

    if summary["candidates"] == 0:
        st.info("No candidate pixels at these settings." +
                ("" if painter else " Lower k to mark more pixels as candidates."))
    else:
        st.info(
            f"Component scoring gives **{summary['component_higher']:,}** candidate pixels more support than "
            f"local scoring, **{summary['local_higher']:,}** less, and **{summary['same']:,}** the same. "
            f"Average support: local {summary['local_mean']:.2f}, component {summary['component_mean']:.2f}."
        )

        fig, axes = plt.subplots(1, 3, figsize=(12, 4.2) if small else (14, 4.4), constrained_layout=True)
        draw_score_panel(axes[0], candidates.astype(float), "A · Candidate pixels", CANDIDATE_CMAP, 0, 1, False)
        draw_score_panel(axes[1], comparison["local_score"], "B · Local score", EVIDENCE_CMAP, 0, 1, small, candidates)
        image = draw_score_panel(axes[2], comparison["bfs_score"], "C · Component score", EVIDENCE_CMAP, 0, 1,
                                 small, candidates)
        colorbar = fig.colorbar(image, ax=axes[1:], fraction=0.025, pad=0.02)
        colorbar.set_label("Spatial support (0 = none, 1 = full)", fontsize=9)
        viz._style(fig)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "Brighter means more spatial support. Panel C is the BFS result; DFS is identical (see section 3). "
            "Local scores can saturate at 1 quickly, while component scores rise gradually with region size, "
            "so differences in detection metrics may partly reflect score scale."
        )

        if small:
            rows = []
            for component_id, component in enumerate(comparison["bfs_components"], start=1):
                for node in component:
                    rr, cc = divmod(node, candidates.shape[1])
                    rows.append({"Region": component_id, "Pixel (row, col)": f"({rr}, {cc})",
                                 "Region size": len(component),
                                 "Local": float(comparison["local_score"][rr, cc]),
                                 "Component": float(comparison["bfs_score"][rr, cc])})
            with st.expander("Per-pixel scores"):
                st.dataframe(pd.DataFrame(rows).style.format({"Local": "{:.3f}", "Component": "{:.3f}"}),
                             width="stretch", hide_index=True)

    # ---- 3. BFS vs DFS
    st.markdown("#### 3 · BFS versus DFS")
    st.write("Both are ways of walking the same candidate pixels to find the same regions. "
             "The scores are identical; only the walk (order, memory, time) differs.")
    if comparison["same_grouping"]:
        st.success("Both methods found exactly the same regions, so their scores and detection metrics match.")
    else:
        st.error("The two methods grouped pixels differently. This should not happen; please report it.")

    traversal_rows = []
    for algo in ("bfs", "dfs"):
        t = comparison["traversal"][algo]
        traversal_rows.append({"Method": algo.upper(), "Pixels visited": t["pixels_visited"],
                               "Neighbour checks": t["edge_checks"], "Peak waiting list": t["peak_frontier"],
                               "Median time (ms)": t["median_seconds"] * 1000})
    st.dataframe(pd.DataFrame(traversal_rows).style.format({"Median time (ms)": "{:.3f}"}),
                 width="stretch", hide_index=True)
    st.caption("Visited pixels and neighbour checks match by design. Peak waiting list is the queue (BFS) or stack (DFS) "
               "high-water mark. Time is the median of five runs; small gaps do not show one method is faster.")

    components = comparison["bfs_components"]
    if components:
        with st.expander("See the order each method walks a region"):
            ranked = sorted(range(len(components)), key=lambda i: -len(components[i]))[:25]
            pick = st.selectbox("Region", ranked, key="spatial_component_pick",
                                format_func=lambda i: f"Region {i + 1} · {len(components[i])} pixels")
            start_node = components[pick][0]
            orders = {name: component_visit_order(candidates, comparison_valid, start_node, int(connectivity), name)
                      for name in ("BFS", "DFS")}
            visit_cols = st.columns(2)
            for col, name in zip(visit_cols, ("BFS", "DFS")):
                with col:
                    fig, ax = plt.subplots(figsize=(4, 3.4))
                    draw_visit_order(ax, candidates, orders[name], f"{name} visit order")
                    viz._style(fig)
                    st.pyplot(fig)
                    plt.close(fig)
            st.caption("Numbers (or brightness, for large regions) show the order in which each pixel was reached. "
                       "BFS spreads outward ring by ring; DFS runs down one branch before backing up.")

    # ---- 4. spatial score
    st.markdown("#### 4 · Does it change the final detection?")
    st.write("This is the spatial support score each method hands to the Decision Agent. "
             "Local is the fraction of candidate neighbours; Component is "
             "1 − exp(−(region size − 1) / scale).")
    local_values = comparison["local_score"][candidates]
    score_rows = []
    for label, key in (("Local", "local_score"), ("Component · BFS", "bfs_score"),
                       ("Component · DFS", "dfs_score")):
        values = comparison[key][candidates]
        score_rows.append({
            "Spatial method": label,
            "Mean spatial score": float(values.mean()) if values.size else 0.0,
            "Pixels differing vs Local": int(np.sum(np.abs(values - local_values) > 1e-6)),
        })
    st.dataframe(
        pd.DataFrame(score_rows).style.format({"Mean spatial score": "{:.4f}"}),
        width="stretch", hide_index=True,
    )
    st.caption("Scores are measured on the shared candidate pixels above. BFS and DFS are identical "
               "by design; Local and Component use different formulas, so their scores differ.")

# ------------------------------------------------------------------ experiment lab
with tab_lab:
    st.markdown("#### Controlled experiments")
    st.write("Add known disturbances to the scene and check whether the agents resist being fooled. "
             "The demo scene is fully synthetic, so every result here demonstrates the pipeline rather than real-world accuracy.")
    if st.button("Run the experiment suite on the demo scene"):
        demo_dir = ensure_demo_dataset(ROOT / "dataset" / "demo", resolve_config({"random_seed": int(seed)}))
        d1, d2, dgt = load_dataset(demo_dir)
        with st.spinner("Running 5 scenarios × 5 methods ..."):
            st.session_state["suite"] = run_suite(d1, d2, dgt, resolve_config({"random_seed": int(seed)}),
                                                  meta=load_metadata(demo_dir))
    suite = st.session_state.get("suite")
    if suite is None:
        st.info("Press the button to run the experiments (takes a few seconds).")
    else:
        mdf = suite["metrics"]
        scenario_labels = {
            "A_original": "A · Original", "B_gaussian_noise": "B · Gaussian noise",
            "C_impulse_noise": "C · Impulse noise", "D_localized_modification": "D · Planted change",
            "E_noise_plus_modification": "E · Noise + planted",
        }
        show = mdf.copy()
        show["scenario"] = show["scenario"].map(scenario_labels).fillna(show["scenario"])
        c1, c2 = st.columns(2)
        with c1:
            fig = viz.plot_scenario_f1(mdf)
            st.pyplot(fig); plt.close(fig)
        with c2:
            fig = viz.plot_false_positive_rate(mdf)
            st.pyplot(fig); plt.close(fig)
        c3, c4 = st.columns(2)
        with c3:
            fig = viz.plot_ablation(suite["ablation"])
            st.pyplot(fig); plt.close(fig)
        with c4:
            fig = viz.plot_evidence_separation(suite["evidence"])
            st.pyplot(fig); plt.close(fig)
        st.markdown("#### Full results table")
        st.dataframe(show.round(3), width="stretch", hide_index=True)
        st.caption("Evidence separation = average evidence on truly changed pixels minus average on unchanged pixels. "
                   "The noise channel is negative by design: its formula partly reflects weak spectral support, "
                   "which is common on unchanged background. It only decides verdicts for candidate pixels.")

# ------------------------------------------------------------------ explain
with tab_explain:
    st.markdown("### How a satellite change becomes a verdict")
    steps = [
        ("Two photographs of the same place", "A satellite took a hyperspectral image on two dates. Each pixel holds a long list of colour measurements (here 60 to 242), far more detail than ordinary RGB."),
        ("Measure the change", "SAM asks whether the pixel's colour direction changed. CVA asks how far its colours moved. Together they separate 'a different material' from 'the same material, brighter'."),
        ("Six agents investigate", "Four investigators examine spectral, wavelet (broad vs. sharp), temporal and spatial evidence. The Spatial Agent uses graph connected components (BFS by default) to group candidate pixels. A noise investigator then asks whether the change could be a disturbance."),
        ("Share the evidence", "Every agent writes its findings to one shared record. Nobody sees the answer key. The record is the audit trail."),
        ("Decide, and admit doubt", "The Decision Agent combines the evidence into one support score. It answers genuine change, noise-suspected, uncertain (when agents disagree), or no change. It never forces a guess."),
        ("Prove it", "Scores are checked against reference labels, and controlled experiments add known noise to see whether the agents hold up."),
    ]
    for number, (title, text) in enumerate(steps, start=1):
        st.markdown(
            f'<div class="step"><div class="num">{number}</div>'
            f'<div><div class="title">{title}</div><div class="text">{text}</div></div></div>',
            unsafe_allow_html=True,
        )
    st.markdown("### Settings that change the verdict")
    st.write("These sidebar controls move the decision boundaries. The values are proposed starting points, "
             "not tuned parameters, so the direction of each effect matters more than the exact number.")

    st.markdown("#### Genuine-change threshold (G)")
    st.write("The Decision Agent combines the evidence into a support score G for every candidate. A candidate "
             "is called genuine change when G reaches this value and the agents do not strongly disagree.")
    st.markdown(
        "- **High (for example 0.8):** only very strong, agreed evidence counts as change. Fewer false "
        "alarms, but more real changes fall into *uncertain* or *no change* (lower recall).\n"
        "- **Low (for example 0.1):** weak evidence is enough. More changes are reported, but more "
        "unchanged pixels are flagged too (lower precision).\n"
        "- **0:** every candidate that is not noise-suspected and not in conflict becomes genuine change; "
        "the middle *uncertain* band stops protecting weak candidates.\n"
        "- **Agents involved:** only the Decision Agent applies the threshold, but G is built from Spectral "
        "(0.30), Wavelet (0.20), Temporal (0.20), Spatial (0.20) and Noise (0.10), renormalised over "
        "whichever agents are enabled."
    )

    st.markdown("#### Noise-suspicion threshold (N)")
    st.write("The Noise Agent scores how much a candidate resembles a disturbance (0 = clean, 1 = very "
             "suspicious). The Decision Agent marks it noise-suspected when N reaches this value **and** "
             "spatial support is weak (below the strong-spatial guard, 0.50).")
    st.markdown(
        "- **High (for example 0.9):** only very suspicious pixels are rejected as noise. More changes are "
        "kept, including some disturbances (more false alarms).\n"
        "- **Low (for example 0.1):** many candidates are rejected as noise. Fewer false alarms, but some "
        "real changes are suppressed (lower recall).\n"
        "- **0:** every candidate with weak spatial support is noise-suspected, because N is always at "
        "least 0; most candidates then leave the genuine-change class.\n"
        "- **Agents involved:** the Noise Agent computes N from isolation (Spatial), fine-scale share "
        "(Wavelet), local inconsistency (CVA), and weak spectral support (Spectral). The Decision Agent "
        "applies the threshold and the Spatial Agent's strong-spatial guard."
    )

    st.markdown("#### Candidate sensitivity (k sigma)")
    st.write("Only candidates can receive a non-zero verdict. The Spectral Agent marks a pixel as a candidate "
             "when its CVA change is at least the scene mean plus k standard deviations. Every other pixel "
             "stays *no change*.")
    st.markdown(
        "- **High (for example 3.0):** only extreme changes become candidates. Precision rises, but subtle "
        "changes are missed (lower recall, more false negatives).\n"
        "- **Low (for example 0.2):** almost everything becomes a candidate. Recall rises, but false alarms "
        "and runtime rise with it.\n"
        "- **0:** the threshold is the scene mean, so roughly the brighter half of the change distribution "
        "is admitted. That is a deliberately loose setting and usually produces many false alarms.\n"
        "- **Agents involved:** the Spectral Agent builds the candidate mask; the Decision Agent uses it to "
        "restrict every verdict. Spatial components use a separate `spatial.change_k` (default 1.0), so this "
        "slider does not change them. If the Spectral Agent is disabled, the Decision Agent falls back to "
        "treating every valid pixel as a candidate."
    )

    st.markdown("#### Count 'uncertain' as change")
    st.write("This is an evaluation switch, not an agent setting: it includes verdict 3 in the binary change "
             "map used for precision, recall and F1. It does not alter the verdict map itself. The evaluation "
             "module applies it, so no agent's behaviour changes.")

    st.markdown("### Words you will hear")
    glossary = pd.DataFrame([
        ("Hyperspectral image", "A picture with many narrow colour bands, not just red, green and blue."),
        ("SAM", "Spectral Angle Mapper: the angle between two colour signatures. Ignores brightness."),
        ("CVA", "Change Vector Analysis: how far the colours moved. Responds to brightness."),
        ("Wavelet", "A way to split a change into smooth (broad) and sharp (fine) parts."),
        ("BFS connected component", "A group of candidate pixels linked through up/down/left/right neighbours."),
        ("DFS", "A traversal that explores one branch deeply before backtracking; it finds the same components as BFS."),
        ("Mesa", "A Python framework for simulating agents that act and interact."),
        ("F1-score", "One number that balances precision (no false alarms) and recall (no missed changes)."),
    ], columns=["Term", "Plain meaning"])
    st.dataframe(glossary, width="stretch", hide_index=True)