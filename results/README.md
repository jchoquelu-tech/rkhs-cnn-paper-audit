# Results and evidence index

The [evidence archive](https://github.com/jchoquelu-tech/rkhs-cnn-paper-audit/releases/tag/v0.1.0) contains the per-task results, audited predictions, protocols, and training histories used by the article. [Verify results on CPU](../notebooks/01_verify_results_cpu.ipynb) recomputes the aggregates and writes a verification receipt and CSV.

[Browse the saved tables and five figures in the results notebook](../notebooks/02_paper_results_and_figures.ipynb).

## Four-system benchmark at 20 readings

Mean RMSE in dB over 42 held-out RadioMapSeer scenes. The models use the same supports and queries. The benchmark uses one initialization per system, and the Geo2SigMap result uses the selected extended-training checkpoint.

| Method | Mean RMSE (dB) |
| --- | ---: |
| RKHS–MSE + CNN | 3.362580 |
| Geo2SigMap–DPM, selected DIR extension | 5.491744 |
| RadioUNet_S | 6.663205 |
| FRADE–DPM | 7.832963 |

## Prior-role ablation on RadioMap-PCE

RMSE and normalized AULC in dB, with equal weight for the means of Hamburg, Luxembourg, and Taipei. The AULC integrates the RMSE curve at 20, 50, 100, and 200 readings.

| Prior roles | RMSE at 20 | AULC, 20–200 |
| --- | ---: | ---: |
| 000 · No prior | 8.789467 | 4.062861 |
| 100 · Input channel | 2.826248 | 2.283898 |
| 110 · Input channel and output baseline | 2.799079 | 2.331579 |
| 111 · Input channel, output baseline, and measurement residuals | 2.663412 | 2.208434 |

## Locate the supporting records

| Article result | Directory within the evidence archive |
| --- | --- |
| Original benchmark predictions, computation and memory | `datos/benchmark_dpm/` |
| Selected Geo2SigMap DIR accuracy and training history | `datos/geo_dir_42/` |
| Prior-role ablation | `datos/psr_validacion/`, `datos/psr_pce/` |
| Estimator/loss factorial | `datos/factorial_rms/`, `datos/factorial_pce/` |
| Ridge control | `datos/ridge_42/` |
| RadioUNet pilot | `datos/radiounet/` |

[CPU verification log](verification.log)
