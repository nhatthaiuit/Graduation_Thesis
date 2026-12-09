# HanoiVal

HanoiVal estimates residential asking prices in Hanoi. The dashboard has an XGBoost prediction path, a KAN–PhoBERT prediction path for listing descriptions, and TreeSHAP explanations for XGBoost on the log-price scale.

## Local setup

Use Python 3.12. Install the dependencies listed in `thesis_pipeline/requirements-text.txt` in a virtual environment, using a PyTorch build compatible with your machine. Frozen OpenVINO inference also requires OpenVINO and a compatible device. VnCoreNLP requires a Java runtime.

Provision the authorized demo artifacts separately, retaining their original paths under this directory. The predictor uses the selected XGBoost and KAN–PhoBERT checkpoints, configuration and metric files under `thesis_pipeline/results/`, plus PhoBERT and VnCoreNLP assets under `thesis_pipeline/assets/`. The dashboard reads the approved `Hanoi_Clean_Tabular (1).csv`, the random split manifest and research summaries. Setup also requires `kan_hanoi/example_input.csv` and `output/defense/DASHBOARD_DEMO_INPUTS.json`. The dashboard source and demo resources are distributed separately.

From this directory, run:

```text
python -B thesis_pipeline/hanoival.py --port 8766
```

Open http://127.0.0.1:8766. The service binds to loopback.
