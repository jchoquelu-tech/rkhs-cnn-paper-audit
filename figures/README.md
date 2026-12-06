# Manuscript figures

The five PDFs in this directory are the exact files used by the IEEE Access manuscript.

[View the figures alongside the result tables](../notebooks/02_paper_results_and_figures.ipynb).

| Figure | What it shows | Rendering input |
| --- | --- | --- |
| 1 | RKHS–CNN inference at configuration `111` | Schematic defined in `draw_01_02.py` |
| 2 | Geometric descriptors for two equidistant receivers | Synthetic scene defined in `draw_01_02.py` |
| 3 | RadioMapSeer reconstruction at 20 measurements | `fig03_inputs.npz` and `fig03_sources.json` |
| 4 | DPM network benchmark after the Geo2SigMap–DPM DIR extension | Original benchmark and Geo DIR archives inside the release supplement |
| 5 | Prior-role ablation on RadioMap-PCE | City and budget tables and the summary inside the release supplement |

## Render on CPU

Use Python 3.12. Place the intact `Suplemento_Reproducibilidad_RKHS_CNN.zip` beside `reproduce.py` and run these commands from the repository root.

```bash
python -m pip install -r figures/requirements.txt
python figures/rebuild.py
```

Use `--evidence /path/to/Suplemento_Reproducibilidad_RKHS_CNN.zip` for a different location and `--output /path/to/output` to change the destination. The script writes PDF and PNG to `figures/output/` by default. Python 3.12.14, NumPy 2.5.4 and Matplotlib 3.11.2 reproduced all five manuscript PDFs byte for byte. PDF internals can vary with the rendering environment.

The `--figure` flag accepts `schematics` (Figures 1–2), `scenes` (Figure 3), `benchmark` (Figure 4), and `ablation` (Figure 5). The first two selections use only the files in this directory. The second two verify the supplement SHA-256, then check the plotted values against the archived protocols and aggregates.

## Data attribution

Figure 3 uses the building masks and simulated DPM gains for scenes 442/TX 75 and 485/TX 69 from RadioMapSeer, with archived RKHS–CNN predictions, measurement and query coordinates, and display clipping for the manuscript. The compact NPZ contains the exact arrays needed to render these two examples. The source hashes, seeds and measurement budget are recorded in `fig03_sources.json`. [RadioMapSeer dataset](https://radiomapseer.github.io/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Figure 4 uses RadioMapSeer DPM metrics. Figure 5 uses metrics calculated from RadioMap-PCE v1.0.0. The RadioMap-PCE distribution identifies CC BY 4.0 contributions and OpenStreetMap building data under ODbL 1.0. [RadioMap-PCE v1.0.0](https://doi.org/10.5281/zenodo.23043998)
