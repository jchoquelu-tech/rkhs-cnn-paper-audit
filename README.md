# RKHS-Based Geometric Prediction and Convolutional Correction for Radio Map Reconstruction from Few Measurements

Carlos Valentino Choquenaira Taipe, Jhonny Choque Luna, and Alberth Tamo

Universidad Nacional de San Agustín de Arequipa, Arequipa, Peru

This edition reproduces the numerical checks supported by the manuscript evidence for urban radio map reconstruction from few measurements.

## View the tables and figures

[Browse the results notebook](notebooks/02_paper_results_and_figures.ipynb) to see the saved result tables and the five manuscript figures directly on GitHub. [Open the results notebook in Colab](https://colab.research.google.com/github/jchoquelu-tech/rkhs-cnn-paper-audit/blob/main/notebooks/02_paper_results_and_figures.ipynb) to reload the release evidence and regenerate the figures in a CPU session.

## Run the audit

[Open the CPU audit in Google Colab](https://colab.research.google.com/github/jchoquelu-tech/rkhs-cnn-paper-audit/blob/v0.1.0/notebooks/01_verify_results_cpu.ipynb), select a CPU runtime, and run all cells. The notebook obtains its source from the tagged repository and the evidence from the public Release. It writes an ordered stage report, a verification log, and a CSV for the four-method comparison at 20 measurements. [Evidence Release](https://github.com/jchoquelu-tech/rkhs-cnn-paper-audit/releases/tag/v0.1.0)

From a local checkout with Python 3.12 and NumPy 2.3.5, place the evidence ZIP at the repository root and run:

```bash
python -m pip install -r requirements.txt
python reproduce.py --evidence Suplemento_Reproducibilidad_RKHS_CNN.zip --stage-report paper_stages.json
```

The portable edition already includes that archive. If the pinned NumPy version is installed, the audit can run offline.

## Evidence coverage

The verifier checks the evidence archive and its member hashes. It recalculates 3,024 RMSE and MAE pairs from the archived four-system benchmark predictions and 756 RMSE values from the selected Geo2SigMap DIR predictions. It reproduces the other comparisons from per-task and per-map tables and checks them against the archived audits. Latency and memory values come from the recorded benchmarking run.

The evidence uses simulated radio maps under the Dominant Path Model. The four-system benchmark uses one initialization and 42 held-out RadioMapSeer maps. PCE results use the registered external scenes.

- [Result tables and evidence index](results/README.md)
- [Figure PDFs, source, and regeneration commands](figures/README.md)
- [Verification code](reproduce.py)

The complete original prediction sets for the earlier retrospective, Ridge, PCE, and pilot audits, and the selected training checkpoints, are separate research artifacts. The release includes the reports from those audits. The verifier's prediction-level checks apply to the original benchmark and the selected DIR extension.

## Dataset and software attribution

The archived benchmark targets and the two Figure 3 panels use simulated DPM gains derived from RadioMapSeer. The external comparisons use RadioMap-PCE v1.0.0. The registered benchmark bundle retains the upstream RadioUNet MIT license. [Dataset and software notices](THIRD_PARTY_NOTICES.md)

The evidence ZIP has SHA-256 6b6385b3755f5e4ef3b0400e9163bb9084a619a33f63b924d805bc8870dd6846.
