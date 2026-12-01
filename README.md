# 🛰️ Spectral Forensics

**A multi-agent framework that investigates *why* a satellite scene changed, not just *whether* it changed.**

Two satellite images of the same place, taken on different dates, are compared pixel by pixel. A conventional change detector says "something changed here". This project asks six software agents to investigate: is it a real change in the material, a broad structural change, a sharp disturbance, or just noise? The agents write their findings to a shared record, and a Decision Agent gives a verdict. When the evidence conflicts, the system says **uncertain** rather than guessing.

---

## 1. Run the demo (3 commands, no download needed)

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python tests/test_pipeline.py          # 14 tests should pass
streamlit run app.py                   # opens the mission-control app in your browser
```

The app uses a **synthetic demo scene** with a known answer key, so you can explore it before the real data is ready.

To regenerate the full results on the demo scene, including the experiment suite:

```bash
python main.py --synthetic --experiments
```

Outputs go to `results/`: maps (`.png` and `.npy`), `metrics.csv`, `experiment_metrics.csv`, and Markdown reports.

---

## 2. Use the real Hermiston dataset

The Hermiston dataset is published by CITIUS (Universidade de Santiago de Compostela) under CC BY 4.0: **https://citius.usc.es/t/17**. Download the Hermiston scene from that page. It contains two Hyperion images (2004 and 2007) of 390 × 200 pixels with 242 bands, plus a reference change map with five change classes. Its readme lists the variable names inside the file.

### Option A: Prepare the data in Google Colab (recommended, as planned)

1. Open `colab/prepare_hermiston_colab.py` in Colab (File → Upload notebook, or paste the cells).
2. Run the cells in order. Upload the Hermiston `.mat` file when asked (Cell 2).
3. Check the printed shapes and class counts (Cell 3 and Cell 5). They should match 390 × 200 × 242.
4. Cell 8 downloads `hermiston_processed.zip`. Unzip it into `dataset/processed/` in this project.

### Option B: Prepare the data locally

```bash
# put the downloaded .mat file in dataset/raw/hermiston/
python prepare_dataset.py
```

This writes `hermiston_t1.npy`, `hermiston_t2.npy`, `ground_truth.npy` and `metadata.json` to `dataset/processed/`. It also prints an inspection report.

### If the variable names are not detected

Open the readme that comes with the dataset, find the variable names, and set them in `config.json`:

```json
"mat_keys": { "t1": "NAME_OF_2004_CUBE", "t2": "NAME_OF_2007_CUBE", "ground_truth": "NAME_OF_MAP" }
```

### Run the investigation on Hermiston

```bash
python main.py --experiments           # uses dataset/processed automatically
streamlit run app.py                   # choose "Hermiston dataset" in the sidebar
```

---

## 3. What the agents do

| Agent | Question it answers | Mathematics |
|---|---|---|
| 🌈 **Spectral** | Did the material's colour signature change? | SAM (angle) and CVA (magnitude), fused |
| 🌊 **Wavelet** | Is the change broad or sharp? | Discrete wavelet transform (PyWavelets, Haar, 2 levels) |
| ⏳ **Temporal** | Is the difference between the two dates substantial? | Logistic score on standardised change |
| 🧩 **Spatial** | Are candidate pixels part of a coherent region? | BFS connected components on a four-connected pixel grid |
| 📡 **Noise** | Could this be a disturbance? | Average of four clues: isolation, sharp detail, local inconsistency, weak spectral support |
| ⚖️ **Decision** | What is the verdict? | Weighted support score G, then rules with an explicit "uncertain" class |

### Decision rule

```
G = 0.30·S + 0.20·W + 0.20·T + 0.20·P + 0.10·(1 − N)
```

Verdicts for candidate pixels:

| Verdict | When |
|---|---|
| 1 Genuine change | G ≥ 0.45 and the agents agree |
| 2 Noise-suspected | N ≥ 0.60 and spatial support < 0.50 |
| 3 Uncertain / conflicting | the agents disagree, or G is between 0.30 and 0.45 |
| 0 No change | weak evidence, no disagreement |

Important: G is an **evidence support score**, not a probability. Do not present it as "82% likely" unless it has been calibrated and validated.

---

## 4. The experiments (what you show the faculty)

| Scenario | What changes | Ground truth |
|---|---|---|
| A · Original | nothing added | the reference map |
| B · Gaussian noise | sensor-like noise added to date 2 | unchanged (every flag is a false alarm) |
| C · Impulse noise | random extreme pixels added | unchanged |
| D · Planted change | a known spectral modification in an unchanged area | reference map + the planted patch |
| E · Noise + planted | noise on top of D | as in D |

Each scenario is run with the **baseline** (SAM+CVA threshold, no agents) and with **ablation levels A to D**, which remove agents one at a time. This shows whether each agent earns its place.

Metrics: precision, recall, F1, accuracy, false-positive rate, plus evidence separation per channel.

Run them with `python main.py --experiments`, or press the button in the app's **Experiment lab** tab.

---

## 5. Graph algorithms

Pixels are nodes in an implicit four-connected grid graph. Neighbours are
generated during search, so the program does not store a large adjacency list.

- **BFS** groups adjacent candidate pixels into connected components. This
  contributes to the Spatial Agent's evidence: larger candidate regions
  receive stronger support, while isolated candidates receive zero support.
- **DFS** explores a route by following one branch deeply before backtracking.
- **Dijkstra** and **UCS** find a minimum-cost route using edge costs derived
  from the final evidence-support map. High-support areas have lower traversal
  cost. UCS is included to compare with Dijkstra.
- **A\*** uses the same weighted route cost and a grid-distance heuristic to
  guide its search toward the destination.

The app's **Graph explorer** tab lets you select two pixels and compare these
searches. Apart from BFS component support used by the Spatial Agent, route
searches are diagnostic visualizations and do not change the Decision Agent's
classification. A shortest route is not treated as proof that a real-world
change propagated along it.

## 6. Project structure

```
spectral-forensics/
├── app.py                    Streamlit mission-control app
├── main.py                   full pipeline from the command line
├── prepare_dataset.py        raw .mat -> processed .npy (the "Colab step" locally)
├── config.py / config.json   every threshold in one place
├── data_engine/              Module 1: dataset + mathematics (Person 1)
│   ├── dataset_loader.py     load .mat / .npy, export processed data
│   ├── preprocessing.py      validation, NaN handling, normalisation
│   ├── spectral_analysis.py  SAM, CVA
│   ├── wavelet_analysis.py   DWT evidence
│   ├── temporal_analysis.py  temporal evidence
│   ├── spatial_analysis.py   graph connected-component support
│   └── graph_algorithms.py   BFS/DFS/Dijkstra/UCS/A* on implicit pixel grids
├── mesa_system/              Module 2: Mesa agents (Person 2)
│   ├── investigation_model.py  create_model / run_investigation / get_investigation_results
│   ├── evidence_manager.py   the shared investigation record
│   └── agents/               six agents, one file each
├── research_module/          Module 3: experiments (Person 3)
│   ├── synthetic_generator.py  demo scene + controlled perturbations
│   ├── baseline.py           conventional comparison
│   ├── evaluation.py         precision, recall, F1, FPR
│   ├── ablation.py           agent removal study
│   ├── visualization.py      all figures
│   ├── report_generator.py   Markdown reports
│   └── run_experiments.py    the full experiment suite
├── tests/test_pipeline.py    14 tests, no dataset required
├── colab/prepare_hermiston_colab.py   Colab notebook (cell by cell)
├── dataset/                  raw/ and processed/ go here
└── results/                  generated outputs
```

---

## 7. How the three modules fit together (team plan)

| Person | Owns | Works from |
|---|---|---|
| Person 1 · Mathematical engineer | `data_engine/` and the Colab preparation | the function contract below |
| Person 2 · Multi-agent engineer | `mesa_system/` and integration of `main.py` | mock functions until Person 1 merges |
| Person 3 · Research engineer | `research_module/` and the report | `get_investigation_results()` output |

**Shared contract (agreed before coding):**

- Cubes are NumPy `float32` arrays shaped `(height, width, bands)`.
- Evidence maps are shaped `(height, width)` and normalised to `[0, 1]`.
- Ground truth is a separate array and is **never** passed to the agents.
- Every module is tested alone with `python tests/test_pipeline.py`.

**Merge order:** Person 1 first, then Person 2, then Person 3. The integration owner runs `python main.py --experiments` on day 2 evening, not day 3.

---

## 8. Parameters (proposed starting values)

Every threshold is in `config.json`. None of them were tuned on the ground-truth labels, so the evaluation stays independent. To change them honestly: decide on a rule, record it in the report, and report the result on data you did not tune on.

---

## 9. Limitations (say these before the faculty asks)

- Two acquisition dates show that a difference exists. They cannot show how long the change lasted or what caused it.
- High-frequency energy is not automatically noise. Field boundaries are sharp too.
- Without extra sensor metadata or reference observations, some disturbance causes cannot be told apart.
- Hermiston's five change classes are merged into binary change / no change for the primary evaluation.
- The synthetic demo is designed by us, so its results show that the pipeline works, not how it performs on real scenes.
- The evidence support score is not a calibrated probability.

---

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| `No .mat file found` | put the Hermiston `.mat` in `dataset/raw/hermiston/` |
| `Expected two 3-D hyperspectral cubes` | set `dataset.mat_keys` in `config.json` (see section 2) |
| `Install h5py` | the file is MATLAB v7.3: `pip install h5py` |
| Shapes differ between T1 and T2 | check that both dates are the same footprint; do not resize to force a match |
| App says Hermiston is not prepared | run `python prepare_dataset.py` first |

---

## Dataset citation

Heras, D. B., Ordóñez Iglesias, Á., Suárez Garea, J. A., Argüello Pedreira, F., López Fandiño, J., & Quesada Barriuso, P. (2016). *Hyperspectral Change Detection Dataset.* CITIUS, Universidade de Santiago de Compostela. https://citius.usc.es/t/17 (licence CC BY 4.0). Dataset paper: López-Fandiño, J., Heras, D. B., Argüello, F., & Dalla Mura, M. (2019). GPU framework for change detection in multitemporal hyperspectral images. *International Journal of Parallel Programming*, 47(2), 272–292.

Mesa: Kazil, J., Masad, D., & Crooks, A. (2020). Utilizing Python for agent-based modeling: The Mesa framework. *Social, Cultural, and Behavioral Modeling (SBP-BRiMS)*. https://doi.org/10.21105/joss.07668
