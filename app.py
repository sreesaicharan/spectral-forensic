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
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from config import ROOT, load_config, resolve_config  # noqa: E402
from data_engine.dataset_loader import export_processed, is_processed, load_dataset, load_metadata  # noqa: E402
from data_engine.spectral_analysis import calculate_cva  # noqa: E402
from data_engine.graph_algorithms import component_visit_order, search_grid  # noqa: E402
from data_engine.spatial_analysis import compare_spatial_methods  # noqa: E402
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
    ("spatial", "Spatial Agent", "Uses BFS graph connectivity to find coherent change clusters."),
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

tab_scene, tab_board, tab_verdict, tab_spatial, tab_graph, tab_lab, tab_explain = st.tabs(
    ["The scene", "Agent board", "Verdict", "Spatial comparison", "Graph explorer", "Experiment lab", "Explain it simply"]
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
with tab_spatial:
    st.subheader("Spatial Method Comparison")
    st.write(
        "The Spatial Agent asks whether changed pixels are clumped, which can support a coherent change interpretation, or scattered, which can look noise-like. "
        "Local scoring looks only one step around each candidate. Component scoring follows the full chain of touching candidates and scores the whole region by its size."
    )
    st.caption(
        "The local score is the fraction of the eight surrounding cells that are candidates. "
        "The component score uses the size of the full connected region."
    )
    comparison_source = st.radio(
        "Input", ["Loaded scene", "Custom 10×10 pixel painter"], horizontal=True,
        key="spatial_compare_source",
    )
    k_value = st.slider("Candidate threshold k (mean + k·std)", 0.0, 3.0, 1.0, 0.1,
                        key="spatial_compare_k")
    scale_value = st.slider("Component scale", 1.0, 30.0, 8.0, 1.0,
                            key="spatial_compare_scale")
    connectivity = st.radio("Component connectivity", [4, 8], horizontal=True,
                            format_func=lambda x: f"{x}-connected", key="spatial_compare_connectivity")

    selected_preset = "Loaded scene"
    if comparison_source == "Custom 10×10 pixel painter":
        selected_preset = st.selectbox(
            "Preset",
            ["Two touching pixels (2,5),(2,6)", "Gap of one", "Diagonal pair",
             "3x3 block + lone pixel", "Noise scatter", "Custom"],
            key="spatial_compare_preset",
        )
        preset = np.zeros((10, 10), dtype=bool)
        presets = {
            "Two touching pixels (2,5),(2,6)": [(2, 5), (2, 6)],
            "Gap of one": [(2, 5), (2, 7)],
            "Diagonal pair": [(2, 5), (3, 6)],
            "3x3 block + lone pixel": [(r, c) for r in range(2, 5) for c in range(3, 6)] + [(7, 7)],
            "Noise scatter": [(0, 1), (1, 7), (3, 4), (5, 9), (7, 2), (8, 6), (9, 0)],
        }
        for rr, cc in presets.get(selected_preset, []):
            preset[rr, cc] = True
        if selected_preset == "Custom":
            st.caption("Toggle cells to mark candidate-change pixels.")
            painter_cols = st.columns(10)
            for rr in range(10):
                for cc in range(10):
                    preset[rr, cc] = painter_cols[cc].checkbox(
                        f"{rr},{cc}", value=bool(preset[rr, cc]), key=f"spatial_paint_{rr}_{cc}"
                    )
        comparison_change = preset.astype(np.float32)
        comparison_valid = np.ones((10, 10), dtype=bool)
    else:
        comparison_change = calculate_cva(t1, t2)
        comparison_valid = (result["valid"] if result is not None else np.isfinite(comparison_change))

    comparison = compare_spatial_methods(
        comparison_change, k=k_value, component_scale=scale_value,
        valid=comparison_valid, connectivity=connectivity, repeats=5,
    )
    candidates = comparison["candidates"]
    st.info(
        "BFS and DFS produce identical component scores when they use the same candidate mask and connectivity. "
        "They differ in visit order, frontier size, and measured runtime."
    )

    heatmaps = [
        ("CVA change map (candidates outlined)", comparison_change.astype(np.float32), 0, None),
        ("Local neighbourhood", comparison["local_score"], 0, 1),
        ("Connected components — BFS", comparison["bfs_score"], 0, 1),
        ("Connected components — DFS", comparison["dfs_score"], 0, 1),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    small = max(candidates.shape) <= 20
    for ax, (title, data, vmin, vmax) in zip(axes, heatmaps):
        shown = data
        if title.startswith("CVA"):
            top = float(np.max(data[comparison_valid])) if comparison_valid.any() else 0.0
            shown = data / top if top > 0 else data
            vmax = 1
        ax.imshow(shown, cmap=EVIDENCE_CMAP, vmin=vmin, vmax=vmax, interpolation="nearest")
        if candidates.any():
            ax.contour(candidates.astype(float), levels=[0.5], colors=["#7FB6C9"], linewidths=0.7)
        if small:
            for rr, cc in zip(*np.nonzero(candidates)):
                ax.text(cc, rr, f"{data[rr, cc]:.2f}", ha="center", va="center",
                        fontsize=6, color="#FFFFFF")
        ax.set_title(title, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    viz._style(fig)
    st.pyplot(fig)
    plt.close(fig)

    difference = comparison["bfs_score"] - comparison["local_score"]
    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(difference, cmap="coolwarm", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_title("BFS component score − local score")
    ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    viz._style(fig)
    st.pyplot(fig)
    plt.close(fig)

    if small:
        rows = []
        for component_id, component in enumerate(comparison["bfs_components"], start=1):
            for node in component:
                rr, cc = divmod(node, candidates.shape[1])
                rows.append({"Component": component_id, "Pixel (row, col)": f"({rr}, {cc})",
                             "Local score": float(comparison["local_score"][rr, cc]),
                             "BFS / DFS score": float(comparison["bfs_score"][rr, cc])})
        if rows:
            st.markdown("#### Scores for the selected preset")
            st.dataframe(pd.DataFrame(rows).style.format({"Local score": "{:.4f}",
                                                        "BFS / DFS score": "{:.4f}"}),
                         width="stretch", hide_index=True)
            st.caption("The scores differ because local scoring counts immediate neighbours, while component scoring uses the size of the entire connected group.")

    st.markdown("#### Why compare these methods?")
    st.write(
        "Local scoring cannot distinguish the centre of a large region from the centre of a tiny blob if both are fully surrounded. "
        "Component scoring measures the whole region size. Their scales differ: local scores can reach 1 quickly, while component scores rise gradually, "
        "so downstream metric differences may reflect score scaling as well as the spatial method."
    )

    st.markdown("#### BFS versus DFS traversal")
    same = comparison["same_grouping"]
    st.success(f"Grouping identical: {same}" if same else f"Grouping identical: {same}")
    components = comparison["bfs_components"]
    if components:
        component_pick = st.selectbox("Component to inspect", range(len(components)),
                                      format_func=lambda i: f"Component {i + 1} ({len(components[i])} pixels)",
                                      key="spatial_component_pick")
        start_node = components[component_pick][0]
        bfs_order = component_visit_order(candidates, comparison_valid, start_node, connectivity, "BFS")
        dfs_order = component_visit_order(candidates, comparison_valid, start_node, connectivity, "DFS")
        st.write({"BFS visit order (row, col)": [divmod(i, candidates.shape[1]) for i in bfs_order[:30]],
                  "DFS visit order (row, col)": [divmod(i, candidates.shape[1]) for i in dfs_order[:30]]})
        visit_cols = st.columns(2)
        for col, algorithm_name, visit_order in zip(visit_cols, ("BFS", "DFS"), (bfs_order, dfs_order)):
            with col:
                fig, ax = plt.subplots(figsize=(4, 3))
                ax.imshow(candidates, cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
                for rank, node in enumerate(visit_order):
                    rr, cc = divmod(node, candidates.shape[1])
                    ax.text(cc, rr, str(rank + 1), ha="center", va="center", fontsize=7,
                            color="#CF9802", fontweight="bold")
                ax.set_title(f"{algorithm_name} visit order (rank)")
                ax.set_xticks([]); ax.set_yticks([])
                viz._style(fig)
                st.pyplot(fig)
                plt.close(fig)
    traversal_rows = []
    for algo in ("bfs", "dfs"):
        stats = comparison["traversal"][algo]
        traversal_rows.append({"Algorithm": algo.upper(), "Pixels visited": stats["pixels_visited"],
                               "Neighbour checks": stats["edge_checks"],
                               "Peak queue/stack": stats["peak_frontier"],
                               "Components": stats["components"],
                               "Median time (ms)": stats["median_seconds"] * 1000})
    st.dataframe(pd.DataFrame(traversal_rows).style.format({"Median time (ms)": "{:.3f}"}),
                 width="stretch", hide_index=True)
    st.caption("BFS and DFS are both O(V + E). Runtime is measured over five repeats; small differences are not evidence that one is universally faster.")

    st.markdown("#### Downstream detection metrics")
    if has_truth:
        if st.button("Compare Decision Agent metrics", key="spatial_downstream_compare"):
            from copy import deepcopy
            metric_rows = []
            for method in ("neighborhood", "bfs", "dfs"):
                method_cfg = deepcopy(live_cfg)
                method_cfg.setdefault("spatial", {})["method"] = method
                method_result = run_full_investigation(t1, t2, method_cfg)
                scores = evaluate(predicted_change(method_result, count_uncertain),
                                  gt.astype(bool), method_result["valid"])
                metric_rows.append({"Spatial method": method, **{key: scores[key] for key in
                                    ("precision", "recall", "f1", "false_positive_rate")}})
            st.session_state["spatial_method_metrics"] = pd.DataFrame(metric_rows)
        metrics_df = st.session_state.get("spatial_method_metrics")
        if metrics_df is not None:
            st.dataframe(metrics_df.style.format({c: "{:.3f}" for c in metrics_df.columns if c != "Spatial method"}),
                         width="stretch", hide_index=True)
    else:
        st.info("No reference labels are available for this scene, so detection metrics are skipped.")

# ------------------------------------------------------------------ graph explorer
with tab_graph:
    st.subheader("Graph algorithms on the image grid")
    st.write(
        "Each valid pixel is a node connected to its four up/down/left/right neighbours. "
        "The Spatial Agent uses BFS connected components to score coherent candidate regions. "
        "The route tools compare classic searches over the final evidence map; these routes "
        "are diagnostics and do not change the Decision Agent's verdicts."
    )
    if result is None:
        st.info("Launch an investigation first to explore its evidence graph.")
    else:
        spatial_components = result.get("spatial_components", [])
        if "spatial" in result["available"]:
            st.markdown("#### BFS spatial clusters")
            st.caption("Four-connected candidate-change regions found by the Spatial Agent.")
            if spatial_components:
                labels = np.zeros(result["valid"].shape, dtype=np.int32)
                for component_id, component in enumerate(spatial_components, start=1):
                    labels.ravel()[component] = component_id
                fig, ax = plt.subplots(figsize=(7, 5))
                ax.imshow(np.ma.masked_equal(labels, 0), cmap="tab20", interpolation="nearest")
                ax.set_title(f"{len(spatial_components)} connected candidate regions")
                ax.axis("off")
                viz._style(fig)
                st.pyplot(fig)
                plt.close(fig)
                sizes = sorted((len(c) for c in spatial_components), reverse=True)
                st.write({"regions": len(sizes), "largest_region_pixels": sizes[0],
                          "isolated_candidates": sum(size == 1 for size in sizes)})
            else:
                st.info("No above-threshold candidate regions were found by the Spatial Agent.")
        else:
            st.info("Enable the Spatial Agent in the sidebar to see its BFS clusters.")

        st.markdown("#### Compare a path search")
        h, w = result["valid"].shape
        controls = st.columns(5)
        start_row = controls[0].number_input("Start row", 0, h - 1, 0, key="graph_start_row")
        start_col = controls[1].number_input("Start column", 0, w - 1, 0, key="graph_start_col")
        goal_row = controls[2].number_input("Goal row", 0, h - 1, h - 1, key="graph_goal_row")
        goal_col = controls[3].number_input("Goal column", 0, w - 1, w - 1, key="graph_goal_col")
        algorithm = controls[4].selectbox(
            "Algorithm", ["BFS", "DFS", "Dijkstra", "UCS", "A*"], key="graph_algorithm"
        )
        if st.button("Find route", key="graph_find_route"):
            start = int(start_row) * w + int(start_col)
            goal = int(goal_row) * w + int(goal_col)
            try:
                st.session_state["graph_search"] = search_grid(
                    result["final_score"], result["valid"], start, goal, algorithm
                )
            except ValueError as exc:
                st.session_state.pop("graph_search", None)
                st.error(str(exc))

        route = st.session_state.get("graph_search")
        if route is not None:
            if route.path:
                st.write({"algorithm": route.algorithm, "path_pixels": len(route.path),
                          "path_cost": round(route.cost, 4), "nodes_expanded": route.expanded})
                coords = np.asarray([divmod(node, w) for node in route.path])
                fig, ax = plt.subplots(figsize=(7, 5))
                ax.imshow(result["final_score"], cmap=EVIDENCE_CMAP, vmin=0, vmax=1)
                # The route is drawn in a cool tone so it stays visible on the warm evidence map.
                ax.plot(coords[:, 1], coords[:, 0], color="#7FB6C9", linewidth=1.6)
                ax.scatter([coords[0, 1], coords[-1, 1]], [coords[0, 0], coords[-1, 0]],
                           c=["#F4F0E6", "#CF9802"], s=44, edgecolors="#0F0C04")
                ax.set_title(f"{route.algorithm} route over final evidence support")
                ax.set_xlim(-0.5, w - 0.5)
                ax.set_ylim(h - 0.5, -0.5)
                viz._style(fig)
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.warning("No route exists between those valid pixels.")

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
        ("Six agents investigate", "Four investigators examine spectral, wavelet (broad vs. sharp), temporal and spatial evidence. The Spatial Agent uses BFS to group connected candidate pixels. A noise investigator then asks whether the change could be a disturbance."),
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
    st.markdown("### Words you will hear")
    glossary = pd.DataFrame([
        ("Hyperspectral image", "A picture with many narrow colour bands, not just red, green and blue."),
        ("SAM", "Spectral Angle Mapper: the angle between two colour signatures. Ignores brightness."),
        ("CVA", "Change Vector Analysis: how far the colours moved. Responds to brightness."),
        ("Wavelet", "A way to split a change into smooth (broad) and sharp (fine) parts."),
        ("BFS connected component", "A group of candidate pixels linked through up/down/left/right neighbours."),
        ("Dijkstra / UCS", "Weighted graph searches that find a lowest-cost route through the evidence map."),
        ("A*", "A weighted route search guided by grid distance toward the goal."),
        ("DFS", "A graph traversal that explores one branch deeply before backtracking."),
        ("Mesa", "A Python framework for simulating agents that act and interact."),
        ("F1-score", "One number that balances precision (no false alarms) and recall (no missed changes)."),
    ], columns=["Term", "Plain meaning"])
    st.dataframe(glossary, width="stretch", hide_index=True)
