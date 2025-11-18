# ml_dev – Model Engineering Toolkit

End-to-end toolkit for building, tuning, and productising binary trading models. The project bundles configurable feature engineering, target construction, staged training pipelines, and production post-processing so a single repository can carry a strategy from research notebook to repeatable deployment.

## What’s Included
- **Config-driven feature & target generation** – `featureEngineer.py`, `targetEngineer.py`, and `data_pipeline.py` produce aligned datasets from raw history files using the settings defined in `ML_setup.py`.
- **Staged CatBoost training workflow** – `HPT_production.py` orchestrates Optuna-powered hyper-parameter searches, reuses cached artefacts, and saves trained bundles.
- **Production post-processing** – `production_postprocess.py` translates model probabilities into price-level forecasts ready for downstream analytics.
- **Shared utilities** – `ML_general_tools.py`, `utils.py`, `const.py`, and `logging_config.py` provide helpers that keep experiments, logging, and path resolution consistent.
- **Research notebooks** – exploratory analysis, feature audits, and benchmarking notebooks documenting how the pipeline performs over time.

The heavy data caches, model binaries, and ad-hoc outputs are excluded from version control so the repository stays light and reviewable.

---

## Quick Start
1. **Clone and create an environment**
    ```bash
    git clone https://github.com/east69420/ml_dev.git
    cd ml_dev
    python -m venv .venv
    source .venv/bin/activate
    ```
2. **Install dependencies**
    ```bash
    pip install -r requirements.txt
    ```
3. **Configure data paths**
    - Drop your raw history file (or symlink) alongside the project root, or
    - Update `CONFIG["data"]["path"]` in `ML_setup.py` to point at the desired source.
4. **Generate features & targets**
    ```bash
    python targetEngineer.py --config ML_setup.py
    python featureEngineer.py --config ML_setup.py
    ```
5. **Run staged training**
    ```bash
    python HPT_production.py --config ML_setup.py --output-dir outputs/
    ```

Use the notebooks under the root directory to inspect feature importance, validate derived probabilities, and compare model pricing to baseline curves.

---

## Repository Guide
| Path | Purpose |
| --- | --- |
| `ML_setup.py` | Single source of truth for targets, feature windows, Optuna search spaces, and output layout. |
| `featureEngineer.py` & `targetEngineer.py` | CLI-friendly modules that materialise feature/target tables with caching and validation. |
| `HPT_production.py` | Entry point for multi-stage CatBoost training with Optuna tuning and derived probability fan-out. |
| `production_postprocess.py` | Utilities that append model predictions to engineered features and translate them into price projections. |
| `model_training.py` | Lower-level helpers used by the training workflow to construct datasets, callbacks, and evaluation metrics. |
| `ML_general_tools.py`, `utils.py`, `const.py` | Shared helpers covering cross-validation splits, logging aids, and constants. |
| `notebooks/*.ipynb` | Research narratives illustrating feature discovery, RFECV experiments, and production validation runs. |
| `.github/` *(optional)* | Add workflow files here if you introduce CI later. |

Archived caches (`cache/`, `improved_versions*/`, `catboost_info/`, etc.) are ignored so local experimentation stays fast without bloating Git history.

---

## Typical Workflow
1. **Feature discovery** – experiment in notebooks such as `feature_discovery_auto.ipynb` and export shortlisted signals.
2. **Target calibration** – refine percentile or horizon definitions through `targetEngineer.py`.
3. **Hyper-parameter tuning** – launch `HPT_production.py` to search CatBoost configurations and persist winning bundles.
4. **Post-processing** – run `production_postprocess.py` to convert inference-ready predictions into absolute price space for reporting.
5. **Review & iterate** – update experiments and document findings in the notebooks or an accompanying `docs/` folder.

---

## Coding Standards
- **Formatting** – follow PEP 8; use `black` and `isort` for consistent formatting.
- **Linting** – `flake8` and `mypy` are recommended for static checks on new modules.
- **Notebook hygiene** – clear heavy outputs before committing; checkpoint files are ignored automatically.
- **Secrets & data** – never commit raw brokerage data or API credentials. Point `ML_setup.py` to local copies instead.

---

## Roadmap
- Package shared utilities under a `src/` namespace for easier reuse.
- Add automated tests covering feature generation edge cases.
- Publish example Optuna studies and trained model summaries under `docs/`.
- Introduce lightweight CI (lint + smoke tests) via GitHub Actions.

Contributions, issue reports, and ideas are welcome. Please open a discussion or issue before making large structural changes.

---

## License
Specify the license (e.g., MIT or Apache-2.0). Until finalised, treat the repository as “all rights reserved”.
