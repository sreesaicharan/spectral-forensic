# Spectral Forensics

Spectral Forensics compares two hyperspectral images of the same location and produces an evidence-based change map. Five specialist Mesa agents analyze different signals; a sixth agent combines their evidence into a verdict. When evidence is mixed, the system can label a candidate as uncertain instead of forcing a confident classification.

The project uses classical signal-processing methods and explicit decision rules. It does not train a machine-learning classifier. Its evidence support score is not a calibrated probability.

## Features

- A Streamlit interface for exploring the scene, agent evidence, verdicts, and experiments.
- A built-in synthetic scene with reference labels, so the project can run without downloading a real dataset.
- Loading and preprocessing for compatible NumPy and MATLAB hyperspectral datasets.
- Six Mesa agent roles: Spectral, Wavelet, Temporal, Spatial, Noise, and Decision.
- Evidence baselines, agent ablations, controlled noise experiments, metrics, plots, and reports.
- Graph algorithms for connected change regions and BFS/DFS component comparison.
- An opt-in Spatial Method Comparison for local-neighbourhood versus BFS/DFS component scoring, including score, grouping, and traversal comparisons.
- A Keywords tab that explains the verdict, the detective settings, and the main terms.

## Quick start

Use Python 3.12 or another version supported by the packages in `requirements.txt`.

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS or Linux:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Start the app from the project directory:

```bash
python -m streamlit run app.py
```

The app starts with the included synthetic demo. No Hermiston download is needed for the demo. To run the command-line pipeline and the experiment suite:

```bash
python main.py --synthetic --experiments
```

The tests use small synthetic inputs and do not require the Hermiston dataset:

```bash
python tests/test_pipeline.py
```

Generated maps, metrics, and reports are written under `results/`. They are excluded from Git and can be regenerated with the command above.

## Using the Hermiston dataset

The Hermiston hyperspectral change-detection dataset is published by CITIUS at [the dataset page](https://citius.usc.es/t/17) under CC BY 4.0. It contains Hyperion observations from 2004 and 2007 and a reference change map. The loader expects two image cubes and a matching reference map.

### Prepare the dataset locally

1. Extract the downloaded archive under `dataset/raw/hermiston/`. The loader searches nested folders for the separate `hermiston2004.mat`, `hermiston2007.mat`, and `rdChangesHermiston_5classes.mat` files. It does not read the ZIP directly.
2. The loader recognizes the variable names in these files automatically. If you use a different MAT release, set its variable names in `config.json`:

   ```json
   "mat_keys": {
     "t1": "NAME_OF_2004_CUBE",
     "t2": "NAME_OF_2007_CUBE",
     "ground_truth": "NAME_OF_MAP"
   }
   ```

3. Prepare the NumPy files:

   ```bash
   python prepare_dataset.py
   ```

The prepared cubes and reference map are saved under `dataset/processed/`, which is excluded from Git because real datasets can be large. For the split Hermiston files, the loader records the selected source filenames and array keys in `metadata.json`. MATLAB v7.3 files may require the optional `h5py` dependency.

To use the prepared data, run `python main.py --experiments` or select the Hermiston dataset in the app.

## The six agents

| Agent | Responsibility | Main methods |
|---|---|---|
| Spectral | Measures spectral direction and magnitude differences. | Spectral Angle Mapper (SAM), Change Vector Analysis (CVA) |
| Wavelet | Describes broad and fine-scale change patterns. | Discrete Wavelet Transform (DWT) |
| Temporal | Scores the size of the difference between the two dates. | Standardized temporal difference |
| Spatial | Measures whether candidate pixels form connected regions, or scores local neighbourhood support. | BFS or DFS connected components (BFS by default); optional 3×3 neighbourhood fraction; 4- or 8-connectivity |
| Noise | Estimates whether a candidate looks like a disturbance. | Isolation, high-frequency share, local inconsistency, and weak spectral support |
| Decision | Combines evidence, checks disagreement, and assigns a verdict. | Weighted evidence support and explicit decision rules |

The agents write named evidence maps to a shared `EvidenceManager`. Ground-truth labels are kept outside the Mesa model and used only for evaluation.

### Decision outputs

For candidate pixels, the Decision Agent computes an evidence support score:

```text
G = 0.30 S + 0.20 W + 0.20 T + 0.20 P + 0.10 (1 - N)
```

Here, `S`, `W`, `T`, and `P` are spectral, wavelet, temporal, and spatial evidence; `N` is noise suspicion. The weights and thresholds are configurable. They are proposed starting values, not learned parameters.

The classification map uses four labels:

| Code | Verdict |
|---:|---|
| 0 | No change |
| 1 | Genuine-change evidence |
| 2 | Noise-suspected |
| 3 | Uncertain or conflicting evidence |

`G` is an evidence score, not a probability. It should not be described as a likelihood percentage unless it has been calibrated and validated for that interpretation.

## Graph algorithms

Pixels are represented as nodes in an implicit grid (four- or eight-connected). Neighbours are generated as needed rather than stored as a large adjacency list.

- **BFS** groups adjacent candidate pixels into connected components. Component size contributes to the Spatial Agent's support score; isolated candidates receive zero support.
- **DFS** finds the same connected components by following one branch before backtracking. It is used to verify the BFS grouping and to compare traversal behaviour.

BFS and DFS always return identical components, so they produce identical spatial scores. They differ only in visit order, peak frontier size, and measured runtime.

The **Spatial Method Comparison** tab compares the local neighbourhood fraction with connected-component support on one shared candidate mask. Both methods use the chosen four- or eight-connectivity, and local scoring can optionally be forced to the same neighbour rule so that only the scoring formula differs. The tab reports average support, how many candidates each method scores higher, whether BFS and DFS group pixels identically, and traversal counts and median runtime. Its final section lists the mean spatial score each method produces and how many candidate pixels differ from local scoring; it does not report detection metrics. BFS remains the default Spatial Agent method. Set `spatial.method` to `bfs`, `dfs`, or `neighborhood` in `config.json` to change it.

Local and component scores use different scales. Local scores can saturate quickly, while component scores rise gradually with region size, so a large score difference may still change only a few thresholded verdicts.

## Experiments and evaluation

The experiment suite compares the multi-agent system with a conventional SAM/CVA baseline. It includes the original scene and controlled perturbations such as Gaussian noise, impulse noise, and planted spectral changes. Ablation runs disable agents to examine how each evidence channel affects results.

Reported metrics include precision, recall, F1 score, accuracy, and false-positive rate. The project also reports evidence separation between reference change and unchanged pixels. Ground truth is used only for scoring, never as an input to the agents.

Run the suite with `python main.py --experiments` or from the app's Experiment Lab tab. Synthetic results demonstrate behavior on the generated scene; they do not establish performance on real satellite imagery.

## Project structure

```text
spectral-forensics/
├── app.py                    Streamlit interface
├── main.py                   command-line pipeline
├── config.py / config.json   defaults and experiment settings
├── data_engine/              data loading, preprocessing, and evidence calculations
├── mesa_system/              Mesa model, evidence manager, and six agents
├── research_module/          baselines, evaluation, experiments, and plots
├── tests/                    tests using synthetic arrays
├── colab/                    optional Hermiston preparation workflow
├── dataset/demo/             small included synthetic dataset
├── dataset/raw/              local real dataset files (not tracked by Git)
├── dataset/processed/        prepared real dataset files (not tracked by Git)
└── results/                  generated outputs (not tracked by Git)
```

## Configuration and reproducibility

Set evidence thresholds, enabled agents, random seeds, and experiment parameters in `config.json`. The `config.py` defaults are used when a setting is omitted. Evaluation labels are not used to tune the pipeline automatically; document any manual parameter changes when reporting results.

### Detective settings

Three sidebar controls move the decision boundary:

- **Genuine-change threshold (G)** — applied by the Decision Agent. High: stricter, fewer false alarms, lower recall. Low: looser, more detections and false alarms. At 0, every non-noise, non-conflicted candidate becomes genuine change. G is built from the enabled Spectral, Wavelet, Temporal, Spatial, and Noise evidence.
- **Noise-suspicion threshold (N)** — the Noise Agent computes N; the Decision Agent applies it together with the Spatial Agent's strong-spatial guard. High: fewer pixels rejected as noise. Low: more real changes suppressed. At 0, every candidate with weak spatial support is noise-suspected.
- **Candidate sensitivity (k sigma)** — the Spectral Agent marks candidates where CVA is at least the scene mean plus k standard deviations; the Decision Agent can only label candidates. High: fewer candidates and lower recall. Low: more candidates, false alarms, and runtime. At 0, the threshold is the scene mean. Spatial components use a separate `spatial.change_k` (default 1.0).

`count_uncertain_as_change` is an evaluation switch, not an agent setting: it includes uncertain verdicts in the binary metrics without changing the verdict map.

## Limitations

- Two dates show that the observations differ; they do not reveal how long a change lasted or establish its cause.
- High-frequency detail can come from real boundaries as well as noise.
- Some sensor or atmospheric disturbances cannot be distinguished from real changes without additional metadata or observations.
- The primary evaluation reduces Hermiston's multi-class reference labels to changed versus unchanged.
- The synthetic demo is controlled by the project, so its scores do not predict real-world performance.
- The evidence support score is not a calibrated probability.

## Troubleshooting

| Issue | Resolution |
|---|---|
| PyWavelets import error (`No module named 'pywt'`) | Install the project dependencies with `python -m pip install -r requirements.txt` in the same environment used to launch Streamlit. |
| No `.mat` file found | Place the downloaded file under `dataset/raw/hermiston/`. |
| The loader cannot identify the image cubes | Set `dataset.mat_keys` in `config.json` using the variable names from the dataset file. |
| MATLAB v7.3 file requires `h5py` | Install it with `python -m pip install h5py`. |
| T1 and T2 shapes do not match | Confirm that both images cover the same spatial footprint; the loader will report incompatible dimensions rather than silently resampling them. |
| Hermiston is unavailable in the app | Run `python prepare_dataset.py` after placing the raw file in the expected folder. |

## References

Heras, D. B., Ordóñez Iglesias, Á., Suárez Garea, J. A., Argüello Pedreira, F., López Fandiño, J., & Quesada Barriuso, P. (2016). *Hyperspectral Change Detection Dataset.* CITIUS, Universidade de Santiago de Compostela. [Dataset page](https://citius.usc.es/t/17), CC BY 4.0.

López-Fandiño, J., Heras, D. B., Argüello, F., & Dalla Mura, M. (2019). GPU framework for change detection in multitemporal hyperspectral images. *International Journal of Parallel Programming*, 47(2), 272–292.

Kazil, J., Masad, D., & Crooks, A. (2020). Utilizing Python for Agent-Based Modeling: The Mesa Framework. In *Social, Cultural, and Behavioral Modeling*. Springer. [https://doi.org/10.1007/978-3-030-61255-9_30](https://doi.org/10.1007/978-3-030-61255-9_30).

ter Hoeven, E., Kwakkel, J., Hess, V., Pike, T., Wang, B., rht, & Kazil, J. (2025). Mesa 3: Agent-based modeling with Python in 2025. *Journal of Open Source Software*, 10(107), 7668. [https://doi.org/10.21105/joss.07668](https://doi.org/10.21105/joss.07668).
