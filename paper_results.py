"""Display tables from the immutable manuscript evidence; standard library only.

Notebook use::

    from paper_results import load_paper_tables
    paper = load_paper_tables("Suplemento_Reproducibilidad_RKHS_CNN.zip")
    table = paper["tables"]["benchmark_rmse"]
    # table["rows"] is a list of dictionaries, in table["columns"] order.
    # Display table["title"], the rows, and table["notes"] / table["sources"].

The return value is JSON-serializable. Each table provides a title, columns,
rows, source member names, and interpretation notes. Format numerical values
when displaying them. The reader verifies the evidence-file SHA-256 and reads
archived summaries or aggregates map and task tables as described in each
result's notes. Use reproduce.py for the prediction-level audit.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import fmean, median
from zipfile import ZipFile


EVIDENCE_SHA256 = "6b6385b3755f5e4ef3b0400e9163bb9084a619a33f63b924d805bc8870dd6846"
BUDGETS = (20, 50, 100, 200, 350, 500)
METHODS = ("rkhs_mse_cnn", "geo2sigmap_dpm", "radiounet_s", "frade_dpm")
METHOD_LABELS = {
    "rkhs_mse_cnn": "RKHS–MSE + CNN",
    "geo2sigmap_dpm": "Geo2SigMap–DPM",
    "radiounet_s": "RadioUNet_S",
    "frade_dpm": "FRADE–DPM",
}
FACTORIAL_MODELS = ("rkhs_mse", "rkhs_huber", "mlp_mse", "mlp_huber")
ROLE_LABELS = {
    "000": "No prior",
    "100": "Prior input channel",
    "110": "Prior input channel and output baseline",
    "111": "Prior input channel, output baseline, and measurement residuals",
}


def _number(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("A display table contains a non-finite numeric value.")
    return result


def _means(rows, keys, value):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(_number(row[value]))
    return {key: fmean(values) for key, values in groups.items()}


def _table(title, rows, sources, *notes):
    rows = list(rows)
    if not rows:
        raise ValueError("An expected manuscript display table is empty.")
    columns = list(rows[0])
    if any(list(row) != columns for row in rows):
        raise ValueError("Display table rows have inconsistent columns.")
    return {"title": title, "columns": columns, "rows": rows,
            "sources": list(sources), "notes": list(notes)}


def load_paper_tables(evidence_path):
    """Return paper display tables from the exact public evidence ZIP.

    ``tables`` keys are stable identifiers; ``source_sha256`` maps every used
    CSV/JSON member to its hash. ``scientific_audit_performed`` is always False:
    the notebook should show the successful reproduce.py receipt separately.
    Costs describe the original benchmark; Geo DIR extension values describe
    accuracy only. All AULC values use the normalized 20–200 measurement window.
    """
    path = Path(evidence_path)
    with path.open("rb") as stream:
        actual_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual_hash != EVIDENCE_SHA256:
        raise ValueError("Expected the intact public Suplemento_Reproducibilidad_RKHS_CNN.zip; SHA-256 differs.")

    tables, hashes = {}, {}
    with ZipFile(path) as archive:
        def read(name):
            data = archive.read(name)
            hashes[name] = hashlib.sha256(data).hexdigest()
            return data

        def rows(name):
            return list(csv.DictReader(io.StringIO(read(name).decode("utf-8-sig"))))

        def document(name):
            return json.loads(read(name))

        costs_source = "datos/benchmark_dpm/computo_por_presupuesto.csv"
        geo_curve_source = "datos/geo_dir_42/comparacion_por_presupuesto.csv"
        benchmark_aulc_source = "datos/benchmark_dpm/aulc_por_mapa.csv"
        geo_summary_source = "datos/geo_dir_42/resumen.json"
        benchmark_summary_source = "datos/benchmark_dpm/resumen.json"
        costs = rows(costs_source)
        costs_by_task = {(r["model"], int(r["budget"])): r for r in costs}
        geo_curve = {int(r["budget"]): r for r in rows(geo_curve_source)}
        benchmark_maps = rows(benchmark_aulc_source)
        geo_summary = document(geo_summary_source)
        benchmark_summary = document(benchmark_summary_source)

        tables["benchmark_rmse"] = _table(
            "Four-system benchmark: RMSE by measurement budget (dB)",
            ({"measurements": b,
              "rkhs_cnn_rmse_db": _number(costs_by_task["rkhs_mse_cnn", b]["mean_rmse_db"]),
              "geo_extended_rmse_db": _number(geo_curve[b]["geo_extension"]),
              "radiounet_rmse_db": _number(costs_by_task["radiounet_s", b]["mean_rmse_db"]),
              "frade_rmse_db": _number(costs_by_task["frade_dpm", b]["mean_rmse_db"])} for b in BUDGETS),
            [costs_source, geo_curve_source],
            "42 held-out RadioMapSeer maps, three measurement masks, one training initialization (314159).",
            "Geo2SigMap uses the selected additional DIR epoch 7; the other three curves are unchanged.")
        tables["benchmark_aulc"] = _table(
            "Four-system benchmark: normalized AULC, 20–200 measurements (dB)",
            ({"method": METHOD_LABELS[model] + (" (extended DIR)" if model == "geo2sigmap_dpm" else ""),
              "aulc_rmse_db": (_number(geo_summary["aulc_20_200"]["medias_db"]["geo_extension"])
                               if model == "geo2sigmap_dpm" else fmean(_number(r[model]) for r in benchmark_maps)),
              "maps": len(benchmark_maps)} for model in METHODS),
            [benchmark_aulc_source, geo_summary_source],
            "Equal map weighting; arithmetic means of archived map AULC values, with the archived DIR extension mean.")

        cost_rows = []
        for model in METHODS:
            for budget in BUDGETS:
                row = costs_by_task[model, budget]
                cost_rows.append({"method": METHOD_LABELS[model], "measurements": budget,
                                  "first_map_p50_ms": _number(row["cold_ms_p50"]),
                                  "first_map_p95_ms": _number(row["cold_ms_p95"]),
                                  "updated_map_p50_ms": _number(row["end_to_end_ms_p50"]),
                                  "updated_map_p95_ms": _number(row["end_to_end_ms_p95"]),
                                  "peak_cuda_allocated_mib": int(row["cuda_peak_allocated_bytes"]) / 2**20,
                                  "parameters": int(row["parameters"]),
                                  "numeric_state_mib": int(row["artifact_bytes"]) / 2**20})
        tables["benchmark_costs_original"] = _table(
            "Measured costs of the original benchmark configuration", cost_rows, [costs_source, benchmark_summary_source],
            "Recorded Tesla T4, FP32, batch 1, one resident model; no timings or memory are measured by this reader.",
            "Geo2SigMap cost measurements belong to the original checkpoint, not the extended DIR accuracy result.",
            "First map includes scene initialization; updated map reuses scene-dependent information. Disk I/O and weight loading are excluded.",
            "Numeric state is network plus prior array bytes; it is not peak CUDA memory or serialized checkpoint size.")
        geo_rows = []
        for label, key in (("RMSE at 20 measurements", "lecturas_20"), ("AULC, 20–200 measurements", "aulc_20_200")):
            summary = geo_summary[key]
            contrast = summary["ventaja_rkhs"]
            geo_rows.append({"metric": label, "geo_original_db": _number(summary["medias_db"]["geo_original"]),
                             "geo_extended_db": _number(summary["medias_db"]["geo_extension"]),
                             "rkhs_cnn_db": _number(summary["medias_db"]["rkhs_archivado"]),
                             "geo_extended_minus_rkhs_db": _number(contrast["media_db"]),
                             "descriptive_ci95_low_db": _number(contrast["ic95_descriptivo_db"][0]),
                             "descriptive_ci95_high_db": _number(contrast["ic95_descriptivo_db"][1]),
                             "maps_favoring_rkhs": int(contrast["mapas_favorables"])})
        tables["geo_extension_comparison"] = _table(
            "Original and extended Geo2SigMap accuracy", geo_rows, [geo_summary_source],
            "Intervals are copied from the archived paired-map descriptive bootstrap; no bootstrap is rerun.")

        psr_validation_source = "datos/psr_validacion/aulc_por_mapa_archivado.csv"
        psr_validation_contrasts_source = "datos/psr_validacion/contrastes_archivados.csv"
        validation_models = {"rkhs_mse_p000": "000", "rkhs_mse_p100": "100",
                             "rkhs_mse_p110": "110", "rkhs_mse": "111"}
        validation_aulc = rows(psr_validation_source)
        validation_means = _means(validation_aulc, ["model"], "aulc_rmse_db")
        validation_contrasts = rows(psr_validation_contrasts_source)
        contrasts_by_pair = {(validation_models[r["baseline"]], validation_models[r["method"]]): r
                             for r in validation_contrasts}
        validation_rows = []
        previous = None
        for model, code in validation_models.items():
            contrast = contrasts_by_pair.get((previous, code))
            validation_rows.append({
                "configuration": code, "prior_roles": ROLE_LABELS[code],
                "aulc_rmse_db": validation_means[model,],
                "transition": f"{previous} to {code}" if contrast else "Reference",
                "aulc_reduction_db": _number(contrast["gain_db"]) if contrast else None,
                "descriptive_ci95_low_db": _number(contrast["ci95_low_db"]) if contrast else None,
                "descriptive_ci95_high_db": _number(contrast["ci95_high_db"]) if contrast else None,
                "maps_with_reduction": int(contrast["favorable"]) if contrast else None,
            })
            previous = code
        tables["prior_roles_validation"] = _table(
            "Prior-role ablation on development validation: AULC and sequential contrasts",
            validation_rows, [psr_validation_source, psr_validation_contrasts_source],
            "Eight development-validation maps, three training initializations; equal map weighting; window 20–200.",
            "AULC is the mean of the archived map values. Reductions and descriptive 95% intervals are copied from the archived paired-map contrasts.",
            "Configuration 111 is the historical reference recorded for this ablation. Null entries for 000 denote the reference, not zero uncertainty.")
        tables["prior_roles_validation_contrasts"] = _table(
            "All archived development prior-role contrasts, including the total reduction",
            ({"transition": f"{validation_models[r['baseline']]} to {validation_models[r['method']]}",
              "aulc_reduction_db": _number(r["gain_db"]),
              "descriptive_ci95_low_db": _number(r["ci95_low_db"]),
              "descriptive_ci95_high_db": _number(r["ci95_high_db"]),
              "maps_with_reduction": int(r["favorable"]), "maps": int(r["n_maps"]),
              "training_initializations": int(r["cnn_seeds"])} for r in validation_contrasts),
            [psr_validation_contrasts_source],
            "Development-descriptive contrasts; positive reductions favor the configuration after the transition. No bootstrap is rerun.")

        psr_summary_source = "datos/psr_pce/resumen.json"
        psr_curve_source = "datos/psr_pce/rmse_por_presupuesto.csv"
        psr_summary = document(psr_summary_source)
        tables["prior_roles_pce_aulc"] = _table(
            "Prior-role ablation on RadioMap-PCE: AULC (dB)",
            ({"configuration": code, "prior_roles": role,
              "aulc_rmse_db": _number(psr_summary["aulc_rmse_db"][code])} for code, role in ROLE_LABELS.items()),
            [psr_summary_source], "33 maps; three cities with equal weight; three training initializations; window 20–200.")
        tables["prior_roles_pce_rmse"] = _table(
            "Prior-role ablation on RadioMap-PCE: RMSE by measurement budget (dB)",
            ({"measurements": int(r["budget"]), **{code: _number(r[code]) for code in ROLE_LABELS}}
             for r in sorted(rows(psr_curve_source), key=lambda r: int(r["budget"]))),
            [psr_curve_source], "Equal weight for the city means of Hamburg, Luxembourg, and Taipei.")
        tables["prior_roles_pce_contrasts"] = _table(
            "Prior-role AULC reductions on RadioMap-PCE",
            ({"transition": code, "aulc_reduction_db": _number(r["gain_db"]),
              "maps_with_reduction": int(r["maps_favorable"]), "cities_with_reduction": int(r["cities_favorable"])}
             for code, r in psr_summary["transitions"].items()), [psr_summary_source],
            "Positive reductions favor the configuration after the transition; maps are not independent training replicates.")

        validation_source = "datos/factorial_rms/validacion_aulc_por_mapa.csv"
        retrospective_source = "datos/factorial_rms/retrospectiva_aulc_por_mapa.csv"
        pce_prior_source = "datos/factorial_pce/prior_y_cnn_global.csv"
        factorial_rows = []
        for cohort, source in (("RadioMapSeer development validation", validation_source),
                               ("RadioMapSeer retrospective", retrospective_source)):
            cohort_rows = rows(source)
            for model in FACTORIAL_MODELS:
                selected = [r for r in cohort_rows if r["model"] == model and r["stage"] == "cnn" and r["stratum"] == "all"]
                factorial_rows.append({"cohort": cohort, "model": model,
                                       "aulc_rmse_db": fmean(_number(r["aulc_rmse"]) for r in selected),
                                       "maps": len(selected), "weighting": "equal map"})
        pce_prior = {r["model"]: r for r in rows(pce_prior_source)}
        factorial_rows.extend({"cohort": "RadioMap-PCE external", "model": model,
                               "aulc_rmse_db": _number(pce_prior[model]["cnn_aulc_rmse_db"]),
                               "maps": 33, "weighting": "equal city"} for model in FACTORIAL_MODELS)
        tables["factorial_aulc"] = _table(
            "Estimator/loss factorial: CNN AULC across cohorts (dB)", factorial_rows,
            [validation_source, retrospective_source, pce_prior_source],
            "All rows use normalized AULC over 20–200 measurements and three training initializations.",
            "The eight development-validation maps, 24 retrospective maps, and 33 external maps are distinct analysis scopes.")
        tables["factorial_prior_pce"] = _table(
            "RadioMap-PCE factorial: geometric prior and convolutional correction",
            ({"model": model, "prior_only_rmse_db": _number(pce_prior[model]["prior_rmse_db"]),
              "cnn_aulc_rmse_db": _number(pce_prior[model]["cnn_aulc_rmse_db"]),
              "cnn_reduction_db": _number(pce_prior[model]["cnn_reduction_db"])} for model in FACTORIAL_MODELS),
            [pce_prior_source],
            "Equal city weighting. The prior is independent of the measurement budget; CNN error is normalized AULC.",
            "Prior-only summaries for the two RadioMapSeer factorial cohorts are not supplied by these presentation tables.")
        sensitivity_source = "datos/factorial_rms/sensibilidad_539_610.json"
        sensitivity = document(sensitivity_source)
        tables["factorial_retrospective_sensitivity"] = _table(
            "Exploratory retrospective sensitivity, excluding maps 539 and 610",
            [{"maps": int(sensitivity["n_maps"]), "rkhs_mse_aulc_db": _number(sensitivity["rkhs_aulc_rmse_db"]),
              "mlp_mse_aulc_db": _number(sensitivity["mlp_aulc_rmse_db"]), "mlp_minus_rkhs_db": _number(sensitivity["gain_db"]),
              "maps_favoring_rkhs": int(sensitivity["n_favorable"]),
              "descriptive_ci95_low_db": _number(sensitivity["ci_95_db"][0]),
              "descriptive_ci95_high_db": _number(sensitivity["ci_95_db"][1])}], [sensitivity_source],
            "An archived exploratory subset; the primary 24-map comparison remains the primary result.")

        ridge_curve_source = "datos/ridge_42/rmse_por_presupuesto.csv"
        ridge_summary_source = "datos/ridge_42/auditoria.json"
        ridge_task_source = "datos/ridge_42/rmse_cnn_npz.csv"
        ridge_savings_source = "datos/ridge_42/eficiencia_frente_a_ridge_b200.csv"
        ridge_curve = rows(ridge_curve_source)
        ridge_summary = document(ridge_summary_source)
        ridge_tasks = [r for r in rows(ridge_task_source) if int(r["budget"]) == 20]
        tables["ridge_rmse"] = _table(
            "Ridge and RKHS with CNN: RMSE by measurement budget",
            ({"measurements": int(r["budget"]), "ridge_cnn_rmse_db": _number(r["ridge_mse_rmse_db"]),
              "rkhs_cnn_rmse_db": _number(r["rkhs_mse_rmse_db"]), "ridge_minus_rkhs_db": _number(r["gain_db"]),
              "maps_favoring_rkhs": int(r["n_maps_favorable"])}
             for r in sorted(ridge_curve, key=lambda r: int(r["budget"]))), [ridge_curve_source],
            "42 held-out maps, three training initializations and three measurement masks; equal map weighting.")
        ridge_aulc = []
        for stage, key in (("CNN", "primary"), ("Prior alone", "prior_only")):
            r = ridge_summary[key]
            ridge_aulc.append({"stage": stage, "ridge_aulc_db": _number(r["ridge_mean_db"]),
                               "rkhs_aulc_db": _number(r["rkhs_mean_db"]), "ridge_minus_rkhs_db": _number(r["gain_db"]),
                               "maps_favoring_rkhs": int(r["n_favorable"]),
                               "descriptive_ci95_low_db": _number(r["ci95_db"][0]),
                               "descriptive_ci95_high_db": _number(r["ci95_db"][1])})
        tables["ridge_aulc"] = _table(
            "Ridge and RKHS: CNN AULC and prior-only error", ridge_aulc, [ridge_summary_source],
            "Window 20–200; the prior is budget-independent, so its normalized AULC equals its RMSE.",
            "Descriptive paired-map intervals are taken from the archived audit, not recomputed here.")

        def ridge_subsets(key, label):
            output = []
            groups = [("All", ridge_tasks)] + [(str(value), [r for r in ridge_tasks if int(r[key]) == value])
                                               for value in sorted({int(r[key]) for r in ridge_tasks})]
            for value, selected in groups:
                by_map = _means(selected, ["radio_map_id", "model"], "rmse")
                ids = sorted({r["radio_map_id"] for r in selected})
                ridge_mean = fmean(by_map[identity, "ridge_mse"] for identity in ids)
                rkhs_mean = fmean(by_map[identity, "rkhs_mse"] for identity in ids)
                output.append({label: value, "ridge_cnn_rmse_db": ridge_mean, "rkhs_cnn_rmse_db": rkhs_mean,
                               "ridge_minus_rkhs_db": ridge_mean - rkhs_mean,
                               "maps_favoring_rkhs": sum(by_map[i, "ridge_mse"] > by_map[i, "rkhs_mse"] for i in ids),
                               "maps": len(ids)})
            return output

        tables["ridge_b20_by_initialization"] = _table(
            "Ridge comparison at 20 measurements, by training initialization",
            ridge_subsets("model_seed", "training_seed"), [ridge_task_source],
            "Means of archived RMSE: measurement masks within map, then equally weighted maps.",
            "All includes three training initializations. Initialization 314159 is the one used in the four-system benchmark.")
        tables["ridge_b20_by_measurement_mask"] = _table(
            "Ridge comparison at 20 measurements, by measurement-mask seed",
            ridge_subsets("seed", "measurement_mask_seed"), [ridge_task_source],
            "Descriptive subgroups of the same 42 maps; each mask averages the three training initializations.")
        savings = rows(ridge_savings_source)
        tables["ridge_measurement_savings_by_map"] = _table(
            "Measurements needed by RKHS to match Ridge at 200, by map",
            ({"map_id": int(r["map_id"]), "tx_id": int(r["tx_id"]),
              "ridge_200_rmse_db": _number(r["ridge_b200_target_rmse_db"]),
              "minimum_rkhs_measurements": int(r["min_rkhs_budget"]),
              "measurements_saved": int(r["savings_observations"])} for r in savings), [ridge_savings_source],
            "Archived discrete crossing on the tested budget grid; positive savings mean fewer RKHS measurements.")
        counts = Counter((int(r["savings_observations"]) > 0) - (int(r["savings_observations"]) < 0) for r in savings)
        tables["ridge_measurement_savings_summary"] = _table(
            "Discrete measurement savings against Ridge at 200",
            [{"maps_needing_fewer": counts[1], "maps_needing_the_same": counts[0],
              "maps_needing_more": counts[-1], "median_measurements_saved": median(int(r["savings_observations"]) for r in savings)}],
            [ridge_savings_source], "Summarizes the archived per-map crossings; it does not interpolate between budgets.")
        alpha_source = "datos/ridge_42/sensibilidad_alpha.json"
        alpha = document(alpha_source)
        tables["ridge_prior_alpha_sensitivity"] = _table(
            "Ridge regularization sensitivity on development-validation maps",
            ({"ridge_alpha": _number(r["alpha"]), "ridge_prior_rmse_db": _number(r["ridge_rmse_db"]),
              "rkhs_prior_rmse_db": _number(r["rkhs_rmse_db"]), "ridge_minus_rkhs_db": _number(r["ridge_minus_rkhs_db"]),
              "maps_favoring_rkhs": int(r["maps_favorable_to_rkhs"])} for r in alpha["results_by_alpha"]),
            [alpha_source], "Eight development-validation maps; prior alone, with the same registered fitting sample.")

        pilot_curve_source = "datos/radiounet/rmse_por_presupuesto.csv"
        pilot_summary_source = "datos/radiounet/auditoria.json"
        pilot = document(pilot_summary_source)
        tables["radiounet_pilot_rmse"] = _table(
            "RadioUNet development pilot: RMSE by measurement budget",
            ({"measurements": int(r["budget"]), "radiounet_rmse_db": _number(r["rmse_radiounet_db"]),
              "rkhs_cnn_rmse_db": _number(r["rmse_rkhs_db"]), "radiounet_minus_rkhs_db": _number(r["radiounet_minus_rkhs_db"])}
             for r in sorted(rows(pilot_curve_source), key=lambda r: int(r["budget"]))),
            [pilot_curve_source], "Eight development-validation maps, three masks, initialization 314159; this is not the 42-map test benchmark.")
        tables["radiounet_pilot_aulc"] = _table(
            "RadioUNet development pilot: normalized AULC (dB)",
            [{"radiounet_aulc_db": _number(pilot["aulc_radiounet_db"]),
              "rkhs_cnn_aulc_db": _number(pilot["aulc_rkhs_db"]),
              "radiounet_minus_rkhs_db": _number(pilot["aulc_delta_db"]), "maps": 8, "training_seed": int(pilot["seed"])}],
            [pilot_summary_source], "Development-only comparison, window 20–200; values copied from the archived audit.")

    return {"format": "rkhs-paper-display-tables-v1", "evidence_sha256": actual_hash,
            "evidence_identity_verified": True, "scientific_audit_performed": False,
            "source_sha256": hashes, "benchmark_hardware_original": benchmark_summary["hardware"],
            "tables": tables}
