"""Verify the RKHS-CNN manuscript evidence on CPU."""

import csv
import hashlib
import itertools
import json
import math
from argparse import ArgumentParser
from collections import Counter, defaultdict
from io import BytesIO, TextIOWrapper
from pathlib import Path
from statistics import mean, median
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile


BUDGETS = (20, 50, 100, 200, 350, 500)
WEIGHTS = (15, 40, 75, 50)
MASKS = {42, 100, 2026}
SEEDS = {314159, 271828, 161803}
CITIES = {"Hamburg": 14, "Luxembourg": 9, "Taipei": 10}
MODES = ("000", "100", "110", "111")
FAMILIES = ("rkhs_mse", "mlp_mse", "rkhs_huber", "mlp_huber")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, label):
    require(math.isclose(actual, expected, rel_tol=0, abs_tol=1e-10),
            f"{label}. Expected {expected}, got {actual}.")


def close_mapping(actual, expected, label):
    require(actual.keys() == expected.keys(), f"{label}. Result keys do not match.")
    for key, value in actual.items():
        close(value, expected[key], f"{label}/{key}")


class Evidence:
    """Read the frozen evidence archive without extracting or executing its contents."""

    def __init__(self, archive):
        self.file = archive
        self.hashes = {}

    def rows(self, path):
        with TextIOWrapper(self.file.open(f"datos/{path}"), encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file))

    def get_json(self, path):
        return json.loads(self.file.read(f"datos/{path}"))

    def archive(self, path):
        return ZipFile(BytesIO(self.file.read(f"datos/{path}")))

    def digest(self, name):
        return self.hashes[name]

    def verify(self):
        self.hashes = verify_manifest(self.file, "SHA256SUMS.txt")


SUPPLEMENT = "Suplemento_Reproducibilidad_RKHS_CNN.zip"
SUPPLEMENT_SHA256 = "6b6385b3755f5e4ef3b0400e9163bb9084a619a33f63b924d805bc8870dd6846"
EXPERIMENTS_SHA256 = "919c2b7fdbc56fc6496c08711db08c6eeb0858df393d8b9ea962c92e554d7ec1"


def sha256(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(archive, manifest):
    inventory = [entry.filename for entry in archive.infolist() if not entry.is_dir()]
    require(len(inventory) == len(set(inventory)), "Duplicate ZIP members")
    hashes = {}
    for line in archive.read(manifest).decode("utf-8").splitlines():
        expected, name = line.split("  ", maxsplit=1)
        require(name not in hashes and name != manifest, f"Duplicate manifest entry: {name}")
        with archive.open(name) as stream:
            observed = sha256(stream)
        require(observed == expected, f"SHA-256 mismatch: {name}")
        hashes[name] = observed
    require(hashes and set(hashes) | {manifest} == set(inventory), "Incomplete ZIP manifest")
    return hashes


def valid_range(value):
    return math.isfinite(value) and value >= 0


def read_matrix(records, models, maps, seeds, map_col="radio_map_id", city=False):
    matrix = {}
    cities = {}
    for row in records:
        identity = row[map_col]
        if city:
            city_name = row["city"]
            require(cities.setdefault(identity, city_name) == city_name, f"Inconsistent city for {identity}")
        key = (row["model"], identity, int(row["model_seed"]), int(row["seed"]), int(row["budget"]))
        value = float(row["rmse"])
        require(key not in matrix and valid_range(value) and int(row["n_queries"]) == 2048,
                f"Duplicate or invalid task {key}")
        matrix[key] = value
    ids = {key[1] for key in matrix}
    require(len(ids) == maps, f"Expected {maps} maps, found {len(ids)}")
    require(set(matrix) == set(itertools.product(models, ids, seeds, MASKS, BUDGETS)),
            "Incomplete coverage of models, maps, seeds, masks, and budgets")
    if cities:
        require(Counter(cities.values()) == CITIES, "Unexpected map counts by city in RadioMap-PCE")
    return matrix, cities


def normalized_auc(curve):
    """Normalized trapezoidal AULC on B=20, 50, 100, 200, in dB."""
    return math.fsum(curve[b] * w for b, w in zip(BUDGETS[:len(WEIGHTS)], WEIGHTS, strict=True)) / 180


def aggregate(matrix):
    by_panel = defaultdict(dict)
    for (*key, budget), value in matrix.items():
        by_panel[tuple(key)][budget] = value

    all_auc = defaultdict(list)
    all_rmse = defaultdict(list)
    for (model, identity, _, _), curve in by_panel.items():
        all_auc[model, identity].append(normalized_auc(curve))
        for budget, value in curve.items():
            all_rmse[model, identity, budget].append(value)
    return ({key: mean(values) for key, values in all_auc.items()},
            {key: mean(values) for key, values in all_rmse.items()})


def means(per_map, cities=None):
    by_group = defaultdict(list)
    for (model, identity), value in per_map.items():
        by_group[model, cities[identity] if cities else "all"].append(value)
    by_model = defaultdict(list)
    for (model, group), values in by_group.items():
        by_model[model].append(mean(values))
    return {model: mean(values) for model, values in by_model.items()}


def by_budget(per_map, budget, cities=None):
    return means({(model, identity): value for (model, identity, b), value in per_map.items() if b == budget}, cities)


def gains(per_map, baseline, candidate):
    return {identity: value - per_map[candidate, identity]
            for (model, identity), value in per_map.items() if model == baseline}


def points(mapping):
    return "  ".join(f"{key}={value:.6f}" for key, value in mapping.items())


def archived_auc(evidence, field, n):
    result = {}
    for row in evidence.rows(field):
        require(row["stratum"] == "all" and row["stage"] == "cnn", f"Unexpected stratum or stage in {field}")
        key = (row["model"], row["radio_map_id"])
        require(key not in result and valid_range(float(row["aulc_rmse"])), f"Duplicate or invalid AULC for {key}")
        result[key] = float(row["aulc_rmse"])
    ids = {key[1] for key in result}
    require(len(ids) == n and set(result) == set(itertools.product(FAMILIES, ids)), f"Incomplete coverage in {field}")
    return result


def budget_contrast(per_budget, baseline, baseline_budget, candidate, candidate_budget=20):
    return {identity: value - per_budget[candidate, identity, candidate_budget]
            for (model, identity, budget), value in per_budget.items()
            if model == baseline and budget == baseline_budget}


def describe_budget_contrast(label, paired, intervals):
    values = [paired[identity] for identity in sorted(paired)]
    message = (f"{label}, mean difference {mean(values):.6f} dB, "
               f"{sum(value > 0 for value in values)}/{len(values)} maps favor the candidate")
    if intervals:
        import numpy as np

        differences = np.array(values)
        samples = np.random.default_rng(20261126).integers(len(values), size=(5000, len(values)))
        low, high = np.percentile(differences[samples].mean(axis=1), [2.5, 97.5])
        message += f", descriptive 95% interval [{low:.6f}, {high:.6f}] dB"
    print(message)


def check_psr(evidence):
    dev = evidence.rows("psr_validacion/metricas_globales.csv")
    matrix, _ = read_matrix(dev, MODES, 8, SEEDS)
    val_map, _ = aggregate(matrix)
    val_means = means(val_map)
    comparisons = {"rkhs_mse_p000": "000", "rkhs_mse_p100": "100", "rkhs_mse_p110": "110", "rkhs_mse": "111"}
    for row in evidence.rows("psr_validacion/contrastes_archivados.csv"):
        baseline, candidate = comparisons[row["baseline"]], comparisons[row["method"]]
        diffs = gains(val_map, baseline, candidate)
        close(mean(diffs.values()), float(row["gain_db"]), f"Validation ablation {baseline} to {candidate}")
        require(sum(v > 0 for v in diffs.values()) == int(row["favorable"]), "Validation ablation win count")
    print("P/S/R validation (dB)", points(val_means))

    matrix, cities = read_matrix(evidence.rows("psr_pce/metricas_globales.csv"), MODES, 33, SEEDS, "map_id", city=True)
    pce_map, budgets = aggregate(matrix)
    pce_means = means(pce_map, cities)
    reported = evidence.get_json("psr_pce/resumen.json")
    close_mapping(pce_means, reported["aulc_rmse_db"], "P/S/R AULC on RadioMap-PCE")
    for transition, summary in reported["transitions"].items():
        baseline, candidate = transition.split("_to_")
        diffs = gains(pce_map, baseline, candidate)
        close(pce_means[baseline] - pce_means[candidate], summary["gain_db"], transition)
        require(sum(v > 0 for v in diffs.values()) == summary["maps_favorable"], transition)
    for row in evidence.rows("psr_pce/aulc_por_ciudad.csv"):
        city = row["city"]
        aggregate_city = means({key: value for key, value in pce_map.items() if cities[key[1]] == city})
        close_mapping(aggregate_city, {mode: float(row[mode]) for mode in MODES}, city)
    for row in evidence.rows("psr_pce/rmse_por_presupuesto.csv"):
        b = int(row["budget"])
        close_mapping(by_budget(budgets, b, cities), {mode: float(row[mode]) for mode in MODES}, f"PCE B={b}")
    channel_share = (pce_means["000"] - pce_means["100"]) / (pce_means["000"] - pce_means["111"])
    print("P/S/R RadioMap-PCE (dB)", points(pce_means), f"| input-channel share {100 * channel_share:.2f}%")
    print("RadioMap-PCE maps with lower AULC for 111 than 100", sum(v > 0 for v in gains(pce_map, "100", "111").values()))
    for budget in (20, 200):
        curve = by_budget(budgets, budget, cities)
        paired = budget_contrast(budgets, "000", budget, "100", budget)
        print(f"P/S/R RadioMap-PCE B={budget} (equal city weight) {points(curve)} | "
              f"input-channel reduction {curve['000'] - curve['100']:.6f} dB | "
              f"{sum(value > 0 for value in paired.values())}/{len(paired)} maps favor the input channel")
    return {key[1:]: value for key, value in matrix.items() if key[0] == "111"}, val_map


def check_factorial(evidence, psr_reference, psr_validation):
    development = archived_auc(evidence, "factorial_rms/validacion_aulc_por_mapa.csv", 8)
    retrospective = archived_auc(evidence, "factorial_rms/retrospectiva_aulc_por_mapa.csv", 24)
    audited_retro = archived_auc(evidence, "factorial_rms/aulc_recalculada_npz.csv", 24)
    close_mapping(retrospective, audited_retro, "Retrospective AULC against the archived NPZ audit")
    max_development_diff = max(abs(val - psr_validation["111", identity])
                               for (model, identity), val in development.items() if model == "rkhs_mse")
    require(max_development_diff < 1e-5, "AULC for configuration 111 differs across validation exports")
    print("Factorial validation (dB)", points(means(development)))
    print("Retrospective factorial (dB)", points(means(retrospective)))
    m = gains(retrospective, "mlp_mse", "rkhs_mse")
    h = gains(retrospective, "mlp_huber", "rkhs_huber")
    for row in evidence.rows("factorial_rms/contrastes_retro.csv"):
        diff = {"family_at_mse": m, "family_at_huber": h}[row["contrast"]]
        close(mean(diff.values()), float(row["gain"]), row["contrast"])
        close(mean(v > 0 for v in diff.values()), float(row["map_win_rate"]), "Fraction of maps with lower error")
    subset = {key: val for key, val in m.items() if key not in {
        "RadioMapSeer::map=539::tx=0", "RadioMapSeer::map=610::tx=0"}}
    sensitivity = evidence.get_json("factorial_rms/sensibilidad_539_610.json")
    require(len(subset) == sensitivity["n_maps"] == 22
            and sum(v > 0 for v in subset.values()) == sensitivity["n_favorable"] == 17,
            "Retrospective sensitivity analysis coverage")
    close(mean(subset.values()), sensitivity["gain_db"], "Retrospective gain excluding maps 539 and 610")
    print(f"Retrospective factorial gain excluding maps 539 and 610 (dB) {mean(subset.values()):.6f}")

    matrix, cities = read_matrix(evidence.rows("factorial_pce/metricas_globales.csv"), FAMILIES, 33, SEEDS, "map_id", city=True)
    audited, audited_cities = read_matrix(evidence.rows("factorial_pce/rmse_npz.csv"), FAMILIES, 33, SEEDS, "map_id", city=True)
    require(matrix == audited and cities == audited_cities, "RadioMap-PCE factorial metrics differ from the archived audit")
    repeated = {key[1:]: value for key, value in matrix.items() if key[0] == "rkhs_mse"}
    require(len(repeated) == 1782 and repeated == psr_reference, "Configuration 111 does not match across the two PCE evaluations")
    per_map, budgets = aggregate(matrix)
    cnn = means(per_map, cities)
    prior_panel = defaultdict(list)
    panels = set()
    for row in evidence.rows("factorial_pce/prior_y_cnn_por_panel.csv"):
        model, identity = row["model"], row["map_id"]
        key = (model, identity, int(row["seed"]))
        require(key not in panels and int(row["n_queries"]) == 2048 and cities[identity] == row["city"],
                f"Duplicate or invalid prior panel {key}")
        panels.add(key)
        prior_panel[model, identity].append(float(row["prior_rmse_db"]))
    require(panels == set(itertools.product(FAMILIES, cities, MASKS)), "Incomplete prior panel coverage on RadioMap-PCE")
    prior = means({key: mean(vals) for key, vals in prior_panel.items()}, cities)
    audit = evidence.get_json("factorial_pce/auditoria.json")
    require(audit["npz_verified"] == 1188 and audit["panels_verified"] == 99
            and audit["pairing_verified"] and audit["prior_invariant_across_cnn_seeds_verified"], "Invalid RadioMap-PCE factorial audit report")
    close_mapping(cnn, {row["model"]: row["cnn_aulc_rmse_db"] for row in audit["overall"]}, "RadioMap-PCE factorial with CNN")
    close_mapping(prior, {row["model"]: row["prior_rmse_db"] for row in audit["overall"]}, "RadioMap-PCE factorial with prior alone")
    print("RadioMap-PCE factorial with CNN (dB)", points(cnn))
    print("RadioMap-PCE factorial with prior alone (dB)", points(prior))
    print("RadioMap-PCE factorial at 20 measurements (dB)", points(by_budget(budgets, 20, cities)))


def check_ridge(evidence, intervals=False):
    models = ("ridge_mse", "rkhs_mse")
    audit = evidence.get_json("ridge_42/auditoria.json")
    require(audit["npz_verified"] == 756 and audit["panels_verified"] == 126
            and audit["query_and_support_exact"] and audit["support_nested_and_disjoint"], "Invalid Ridge audit report")
    exclusion = evidence.get_json("ridge_42/exclusion_audit.json")
    eligible, excluded = set(exclusion["eligible_map_ids"]), set(exclusion["excluded_map_ids"])
    require(len(eligible) == 84 and len(excluded) == 616 and not eligible & excluded, "Invalid Ridge exclusion list")
    protocol = evidence.get_json("ridge_42/registered_plan.json")["protocol"]
    require(protocol["cohort_request"]["selection_seed"] == 20261110, "Unexpected Ridge cohort selection seed")
    selected = evidence.get_json("ridge_42/labels_access_started.json")["links"]
    require(len(selected) == 42 and len({m for m, _ in selected}) == 42
            and all(m in eligible and tx == 0 for m, tx in selected), "Invalid Ridge evaluation cohort")

    file_names = ("rmse_cnn_npz.csv", "rmse_prior_npz.csv")
    for filename, target in zip(file_names, ("primary", "prior_only")):
        records = evidence.rows(f"ridge_42/{filename}")
        require({row["radio_map_id"] for row in records} == {
            f"RadioMapSeer::map={m}::tx={tx}" for m, tx in selected}, "Ridge task IDs do not match the selected cohort")
        expected_seeds = {int(row["model_seed"]) for row in records} if target == "prior_only" else SEEDS
        if target == "prior_only":
            require(len(expected_seeds) == 1, "Expected each prior once per Ridge panel")
        matrix, _ = read_matrix(records, models, 42, expected_seeds)
        auc, budgets = aggregate(matrix)
        reported = audit[target]
        summary = means(auc)
        diffs = gains(auc, *models)
        for model in models:
            close(summary[model], reported[f"{model.split('_')[0]}_mean_db"], f"Ridge {target}/{model}")
        close(mean(diffs.values()), reported["gain_db"], target)
        require(sum(v > 0 for v in diffs.values()) == reported["n_favorable"], "Ridge comparison win count for RKHS")
        description = "with CNN" if target == "primary" else "prior alone"
        print(f"Ridge comparison, {description} (dB)", points(summary), f"| RKHS reduction {mean(diffs.values()):.6f}")
        if target == "primary":
            paired = budget_contrast(budgets, "ridge_mse", 20, "rkhs_mse")
            describe_budget_contrast("Ridge B=20, three initializations", paired, intervals)
            _, one_seed = aggregate({key: value for key, value in matrix.items() if key[2] == 314159})
            paired = budget_contrast(one_seed, "ridge_mse", 20, "rkhs_mse")
            describe_budget_contrast("Ridge B=20, initialization 314159", paired, False)
            savings = {}
            for identity in diffs:
                threshold = budgets["ridge_mse", identity, 200]
                hit = next(b for b in BUDGETS if budgets["rkhs_mse", identity, b] <= threshold)
                savings[identity] = 200 - hit
            for row in evidence.rows("ridge_42/eficiencia_frente_a_ridge_b200.csv"):
                require(savings[row["radio_map_id"]] == int(row["savings_observations"]), "Ridge measurement-savings mismatch")
            print("Measurement savings relative to Ridge at 200 (map counts by sign)",
                  dict(Counter((v > 0) - (v < 0) for v in savings.values())),
                  f"| median {median(savings.values()):g}")


def check_radio(evidence):
    audit = evidence.get_json("radiounet/auditoria.json")
    require(audit["tasks_verified"] == 144 and audit["radio_npz_verified"] == 144
            and audit["rkhs_npz_verified"] == 24 and audit["status"] == "aprobada", "Invalid RadioUNet audit report")
    records = evidence.rows("radiounet/auditoria_por_tarea.csv")
    flags = ("query_uids_iguales", "target_db_iguales", "observed_uids_iguales", "observed_db_iguales")
    require(len(records) == 144 and all(all(row[key].lower() == "true" for key in flags) for row in records),
            "RadioUNet pilot queries, supports, or targets differ")
    models = ("radiounet", "rkhs")
    metrics = [dict(row, model=model, model_seed=314159, rmse=row[f"rmse_{model}_db"])
               for row in records for model in models]
    matrix, _ = read_matrix(metrics, models, 8, {314159})
    auc, budgets = aggregate(matrix)
    summary = means(auc)
    for model in models:
        close(summary[model], audit[f"aulc_{model}_db"], f"AULC {model}")
    close(summary["radiounet"] - summary["rkhs"], audit["aulc_delta_db"], "RadioUNet pilot AULC difference")
    wins = sum(float(row["rmse_radiounet_db"]) > float(row["rmse_rkhs_db"]) for row in records)
    require(wins == 144, "Unexpected RKHS win count in the RadioUNet pilot")
    print("RadioUNet pilot (dB)", points(summary), f"| {wins} of 144 tasks favor RKHS")
    for b in (20, 500):
        averages = by_budget(budgets, b)
        print(f"RadioUNet pilot difference at {b} measurements (dB) {averages['radiounet'] - averages['rkhs']:.6f}")


def check_replays(evidence):
    retro = evidence.get_json("factorial_rms/auditoria_npz.json")
    require(retro["mode"] == "prediction_level" and retro["prediction_blocks_declared"] == 1152,
            "Invalid retrospective NPZ audit report")
    datasets = (("factorial_rms", "query_panels_declared", 72), ("ridge_42", "panels_compared", 126))
    for folder, key, panels in datasets:
        audit = evidence.get_json(f"{folder}/replay_dpm.json")
        require(audit[key] == panels and audit["png_domain_and_decode_verified"]
                and audit["geometry_sampling_replay_verified"], f"Invalid DPM raster replay report for {folder}")


def check_benchmark(evidence, intervals=False):
    folder = "benchmark_dpm/"
    candidate = "rkhs_mse_cnn"
    models = (candidate, "radiounet_s", "geo2sigmap_dpm", "frade_dpm")
    matrix, _ = read_matrix(evidence.rows(folder + "metricas_por_tarea.csv"), models, 42, {314159})
    per_map, per_budget = aggregate(matrix)
    scores = means(per_map)
    contrasts = evidence.rows(folder + "contrastes_aulc.csv")
    require({row["comparator"] for row in contrasts} == set(models[1:]), "Unexpected DPM benchmark comparators")
    for row in contrasts:
        model = row["comparator"]
        difference = gains(per_map, model, candidate)
        close(scores[model], float(row["comparator_aulc_db"]), model + " AULC")
        close(scores[candidate], float(row["rkhs_aulc_db"]), "RKHS AULC")
        close(mean(difference.values()), float(row["comparator_minus_rkhs_db"]), model + " AULC difference")
        require(len(difference) == int(row["n"]) == 42, "Unexpected paired DPM cohort size")
        require(sum(value > 0 for value in difference.values()) == int(row["maps_rkhs_lower"]),
                "DPM benchmark win count for RKHS")
    per_budget_scores = {(model, budget): value for budget in BUDGETS
                         for model, value in by_budget(per_budget, budget).items()}
    cost = {(row["model"], int(row["budget"])): row for row in evidence.rows(folder + "computo_por_presupuesto.csv")}
    close_mapping(per_budget_scores, {key: float(row["mean_rmse_db"]) for key, row in cost.items()},
                  "DPM benchmark RMSE by budget")
    for model in models:
        model_rows = [row for (name, _), row in cost.items() if name == model]
        updates = [float(row["end_to_end_ms_p50"]) for row in model_rows]
        first = [float(row["cold_ms_p50"]) for row in model_rows]
        peak = max(int(row["cuda_peak_allocated_bytes"]) for row in model_rows) / 2**20
        print(f"{model} | first map {min(first):.3f} to {max(first):.3f} ms | "
              f"updated map {min(updates):.3f} to {max(updates):.3f} ms | peak CUDA allocation {peak:.3f} MiB")
    print("DPM benchmark AULC (dB)", points(scores))
    print("DPM benchmark at 20 measurements (dB)", points(by_budget(per_budget, 20)))
    for model in models[1:]:
        paired = budget_contrast(per_budget, model, 20, candidate)
        describe_budget_contrast(f"DPM benchmark B=20, {model}", paired, intervals)
    paired = budget_contrast(per_budget, "geo2sigmap_dpm", 200, candidate)
    describe_budget_contrast("Exploratory comparison, original Geo2SigMap B=200 vs. RKHS B=20", paired, intervals)
    return matrix


def check_baseline_history(evidence):
    benchmark = evidence.get_json("benchmark_dpm/registro_evaluacion.json")["protocol"]
    for model in ("geo2sigmap_dpm", "frade_dpm"):
        folder = f"benchmark_dpm/historiales/{model}/"
        history = evidence.rows(folder + "training.csv")
        selection = evidence.get_json(folder + "selection.json")
        require(selection["weights_sha256"] == benchmark["selected_weights"][model], f"Original weight hash mismatch for {model}")
        best = {}
        for phase, chosen in selection["selected"].items():
            stage = [row for row in history if row["phase"] == phase]
            require([int(row["epoch"]) for row in stage] == list(range(1, (20 if model == "geo2sigmap_dpm" else 40) + 1)),
                    f"Incomplete archived epoch history for {model}/{phase}")
            minimum = min(stage, key=lambda row: float(row["aulc_db"]))
            require(int(minimum["epoch"]) == chosen["epoch"], f"Selected epoch mismatch for {model}/{phase}")
            close(float(minimum["aulc_db"]), chosen["aulc_db"], f"Validation AULC of {model}/{phase}")
            best[f"{phase}/epoch-{chosen['epoch']}"] = chosen["aulc_db"]
        print(f"Original {model} validation (dB)", points(best))


def check_geo_extension(evidence, original_matrix, intervals=False):
    folder = "geo_dir_42/"
    original_names = {"geo_original": "geo2sigmap_dpm", "rkhs_archivado": "rkhs_mse_cnn"}
    models = ("geo_original", "geo_extension", "rkhs_archivado")
    original_benchmark = evidence.get_json("benchmark_dpm/registro_evaluacion.json")["protocol"]
    plan_entry = evidence.get_json(folder + "registered_plan.json")
    plan = plan_entry["protocol"]
    training = evidence.get_json(folder + "extension/registered_plan.json")
    selection = evidence.get_json(folder + "extension/selection.json")
    summary = evidence.get_json(folder + "resumen.json")
    require(summary["binding"] == plan_entry["sha256"] and summary["mapas"] == 42,
            "Invalid Geo2SigMap DIR evaluation record")
    require(plan["links"] == original_benchmark["links"], "Geo2SigMap DIR cohort differs from the original benchmark")
    require(plan["seed"] == training["protocol"]["seed"] == selection["seed"] == 314159,
            "Unexpected Geo2SigMap DIR seed")
    require(plan["extension_binding"] == training["sha256"] == selection["binding"]
            and plan["weights_sha256"] == selection["weights_sha256"]
            and plan["original_weights_sha256"] == training["protocol"]["original_weights_sha256"]
            == original_benchmark["selected_weights"]["geo2sigmap_dpm"], "Geo2SigMap DIR weight or protocol hash mismatch")
    require(evidence.digest("datos/benchmark_dpm/benchmark_redes_dpm.zip") == plan["original_zip_sha256"],
            "Geo2SigMap DIR does not reference the original benchmark ZIP")

    history = evidence.rows(folder + "extension/training.csv")
    scores = {int(row["epoch_added"]): float(row["validation_aulc_db"]) for row in history}
    require(selection["complete"] and len(history) == len(scores) == 11
            and set(scores) == set(range(training["protocol"]["extra_epochs"] + 1)), "Incomplete Geo2SigMap DIR training history")
    require(min(scores, key=scores.get) == selection["epoch_added_selected"] == 7,
            "Unexpected selected epoch in the Geo2SigMap DIR extension")
    require(sum(value < scores[0] for value in scores.values()) == selection["epochs_below_original"] == 1,
            "Unexpected number of epochs improving on the original validation AULC")
    close(scores[0], selection["original_retested_aulc_db"], "Recomputed original validation AULC")
    close(scores[7], selection["selected_aulc_db"], "Validation AULC after 7 additional epochs")
    close(scores[0] - scores[7], selection["gain_db"], "Validation AULC reduction")
    print(f"Geo2SigMap DIR validation AULC, epoch 0 at {scores[0]:.6f} dB and additional epoch 7 at {scores[7]:.6f} dB")

    records = [dict(model=model, radio_map_id=f"RadioMapSeer::map={row['map_id']}::tx=0",
                    model_seed=314159, seed=row["mask"], budget=row["budget"], n_queries=2048, rmse=row[model])
               for row in evidence.rows(folder + "metricas_por_tarea.csv") for model in models]
    matrix, _ = read_matrix(records, models, 42, {314159})
    for (model, identity, seed, mask, budget), value in matrix.items():
        if model in original_names:
            close(value, original_matrix[original_names[model], identity, seed, mask, budget],
                  f"Original benchmark RMSE for {model}/{identity}")
    auc, rmse = aggregate(matrix)
    for row in evidence.rows(folder + "aulc_por_mapa.csv"):
        identity = f"RadioMapSeer::map={row['map_id']}::tx=0"
        close_mapping({model: auc[model, identity] for model in models},
                      {model: float(row[model]) for model in models}, f"DIR AULC for {identity}")
    for row in evidence.rows(folder + "comparacion_por_presupuesto.csv"):
        budget = int(row["budget"])
        values = by_budget(rmse, budget)
        close_mapping(values, {model: float(row[model]) for model in models}, f"DIR RMSE at {budget} measurements")
        close(values["geo_original"] - values["geo_extension"], float(row["mejora_geo_db"]), "Geo2SigMap DIR reduction")
        close(values["geo_extension"] - values["rkhs_archivado"], float(row["ventaja_rkhs_db"]), "RKHS advantage over extended Geo2SigMap")

    rmse20 = {(model, identity): value for (model, identity, budget), value in rmse.items() if budget == 20}
    contrasts = (("mejora_geo", "geo_original", "geo_extension", "Geo2SigMap DIR reduction"),
                 ("ventaja_rkhs", "geo_extension", "rkhs_archivado", "RKHS advantage over extended Geo2SigMap"))
    summaries = (("lecturas_20", rmse20, "RMSE at 20 measurements"), ("aulc_20_200", auc, "AULC 20–200"))
    for label, table, metric in summaries:
        values = means(table)
        close_mapping(values, summary[label]["medias_db"], metric)
        display_values = {"geo_original": values["geo_original"], "geo_extension": values["geo_extension"],
                          "rkhs_archived": values["rkhs_archivado"]}
        print(f"Geo2SigMap DIR {metric} (dB)", points(display_values))
        for contrast, baseline, candidate, description in contrasts:
            paired = gains(table, baseline, candidate)
            expected = summary[label][contrast]
            reduction = mean(paired.values())
            close(reduction, expected["media_db"], description)
            wins = sum(value > 0 for value in paired.values())
            require(wins == expected["mapas_favorables"], f"Map win count for {description}")
            print(f"  {description} {reduction:.6f} dB | {wins}/42 maps favor the candidate")
            if intervals:
                low, high = geo_interval(paired)
                for value, reference in zip((low, high), expected["ic95_descriptivo_db"]):
                    close(value, reference, f"Descriptive interval for {description}")
                print(f"  Descriptive 95% interval [{low:.6f}, {high:.6f}] dB")

    paired = budget_contrast(rmse, "geo_extension", 200, "rkhs_archivado")
    print(f"Exploratory comparison, extended Geo2SigMap B=200 vs. RKHS B=20 (dB) {mean(paired.values()):.6f}"
          f" | {sum(value > 0 for value in paired.values())}/42 maps favor RKHS")
    if intervals:
        low, high = geo_interval(paired)
        print(f"  Descriptive 95% interval [{low:.6f}, {high:.6f}] dB")
    return matrix, plan_entry["sha256"], plan["links"]


def geo_interval(paired):
    import numpy as np

    values = np.array([paired[identity] for identity in sorted(paired)])
    indices = np.random.default_rng(314159).integers(len(values), size=(5000, len(values)))
    return np.quantile(values[indices].mean(axis=1), [0.025, 0.975])


def audit_geo_predictions(evidence, matrix, binding, links):
    import numpy as np

    names = {"geo_original": "geo2sigmap_dpm", "rkhs_archivado": "rkhs_mse_cnn"}
    with (evidence.archive("benchmark_dpm/benchmark_redes_dpm.zip") as baseline,
          evidence.archive("geo_dir_42/geo2sigmap_dir_epoca7_evaluacion_42.zip") as replay):
        require({name for name in replay.namelist() if name.endswith(".npz")}
                == {f"mapas/{map_id}.npz" for map_id, _ in links}, "Incomplete Geo2SigMap DIR NPZ inventory")
        for map_id, tx in links:
            identity = f"RadioMapSeer::map={map_id}::tx={tx}"
            source = baseline.read(f"mapas/{map_id}/auditoria.npz")
            with np.load(BytesIO(source), allow_pickle=False) as old, np.load(
                    BytesIO(replay.read(f"mapas/{map_id}.npz")), allow_pickle=False) as new:
                require(new["binding"].item() == binding and new["source_sha256"].item() == hashlib.sha256(source).hexdigest(),
                        f"Geo2SigMap DIR does not link to the original query panel for {identity}")
                observed, queries = old["observed_uids"], old["query_uids"]
                truth, estimates = old["target_db"], new["prediction_db"]
                budgets, masks = old["budgets"], old["mask_seeds"]
                require(queries.shape == truth.shape == estimates.shape == (18, 2048), f"Unexpected panel dimensions for {identity}")
                require(np.isfinite(truth).all() and np.isfinite(estimates).all(), f"Nonfinite predictions or targets for {identity}")
                require(set(zip(masks, budgets)) == set(itertools.product(MASKS, BUDGETS)), f"Incomplete task coverage for {identity}")
                methods = list(old["method_names"])
                archived = old["prediction_db"]
                vectors = {method: archived[methods.index(name)] for method, name in names.items()}
                vectors["geo_extension"] = estimates
                for index, (mask, budget) in enumerate(zip(masks, budgets)):
                    support, query = observed[index, :budget], queries[index]
                    require(len(np.unique(query)) == 2048 and len(np.unique(support)) == budget
                            and not np.intersect1d(support, query).size, f"Invalid queries or support for {identity}/{mask}/{budget}")
                for model, predictions in vectors.items():
                    error = predictions.astype(np.float64) - truth.astype(np.float64)
                    for mask, budget, rmse in zip(masks, budgets, np.sqrt(np.mean(error ** 2, axis=1))):
                        close(float(rmse), matrix[model, identity, 314159, mask, budget], f"NPZ RMSE for {model}/{identity}")
    print("Geo2SigMap DIR, verified 42 NPZ files and 756 tasks per method against the archived targets.")


def audit_original_predictions(evidence, original_matrix):
    """Recalculate the four-system benchmark from its archived predictions and timings."""
    import numpy as np

    folder = "benchmark_dpm/"
    models = ("rkhs_mse_cnn", "radiounet_s", "geo2sigmap_dpm", "frade_dpm")
    metric_rows = evidence.rows(folder + "metricas_por_tarea.csv")
    archived_mae = {(row["model"], row["radio_map_id"], int(row["model_seed"]), int(row["seed"]), int(row["budget"])):
                    float(row["mae"]) for row in metric_rows}
    require(len(metric_rows) == len(archived_mae) == len(original_matrix) == 3024
            and archived_mae.keys() == original_matrix.keys(), "Original DPM metric coverage")
    maps = sorted({identity for _, identity, _, _, _ in original_matrix})
    require(len(maps) == 42, "Original DPM map coverage")
    gathered_times = {}
    expected_panel = [(mask, budget) for mask in sorted(MASKS) for budget in BUDGETS]
    phases = ("prepare", "forward", "end_to_end")
    with evidence.archive(folder + "benchmark_redes_dpm.zip") as archive:
        plan = json.loads(archive.read("registro_evaluacion.json"))
        require([f"RadioMapSeer::map={m}::tx={tx}" for m, tx in plan["protocol"]["links"]] == maps
                and plan["protocol"]["repeats"] == 5, "Original DPM registered maps and repetitions")
        expected_blocks = {f"mapas/{identity.split('=')[1].split('::')[0]}/auditoria.npz" for identity in maps}
        require({name for name in archive.namelist() if name.endswith(".npz")} == expected_blocks,
                "Original DPM NPZ inventory")
        for map_id, tx in plan["protocol"]["links"]:
            identity = f"RadioMapSeer::map={map_id}::tx={tx}"
            subfolder = f"mapas/{map_id}/"
            manifest = json.loads(archive.read(subfolder + "complete.json"))
            payload = archive.read(subfolder + "auditoria.npz")
            require(manifest["radio_map_id"] == identity and manifest["binding"] == plan["sha256"]
                    and hashlib.sha256(payload).hexdigest() == manifest["npz_sha256"], f"Original DPM signature for {identity}")
            with np.load(BytesIO(payload), allow_pickle=False) as arrays:
                queries, targets = arrays["query_uids"], arrays["target_db"]
                observed, readings = arrays["observed_uids"], arrays["observed_db"]
                predictions = arrays["prediction_db"]
                task_keys = list(zip(arrays["mask_seeds"].tolist(), arrays["budgets"].tolist()))
                require(task_keys == expected_panel and tuple(arrays["method_names"]) == models,
                        f"Original DPM task order for {identity}")
                require(queries.shape == targets.shape == (18, 2048) and observed.shape == readings.shape == (18, 500)
                        and predictions.shape == (4, 18, 2048), f"Original DPM panel shapes for {identity}")
                require(np.issubdtype(queries.dtype, np.integer) and np.issubdtype(observed.dtype, np.integer),
                        f"Integer UID arrays for {identity}")
                require(np.all((queries >= 0) & (queries < 256 ** 2)), f"Query UID range for {identity}")
                require(np.all((targets >= -127) & (targets <= -47))
                        and np.all((predictions >= -127) & (predictions <= -47)), f"DPM gain range for {identity}")
                for offset in range(0, len(task_keys), len(BUDGETS)):
                    stage = slice(offset, offset + len(BUDGETS))
                    require(np.array_equal(queries[stage], np.broadcast_to(queries[offset], queries[stage].shape))
                            and np.array_equal(targets[stage], np.broadcast_to(targets[offset], targets[stage].shape))
                            and len(set(arrays["plan_sha256"][stage])) == 1,
                            f"Original DPM fixed reference panel for {identity}/{task_keys[offset][0]}")
                    require(len(np.unique(queries[offset])) == 2048, f"Distinct queries for {identity}")
                    full = offset + len(BUDGETS) - 1
                    require(len(np.unique(observed[full])) == 500
                            and np.all((observed[full] >= 0) & (observed[full] < 256 ** 2))
                            and not np.intersect1d(queries[offset], observed[full]).size,
                            f"Original DPM nonoverlapping observations for {identity}")
                    require(np.all((readings[full] >= -127) & (readings[full] <= -47)), f"Reading gain range for {identity}")
                    for index, budget in enumerate(BUDGETS, offset):
                        require(np.array_equal(observed[index, :budget], observed[full, :budget])
                                and np.array_equal(readings[index, :budget], readings[full, :budget]),
                                f"Original DPM nested observations for {identity}/{budget}")

                error = predictions.astype(np.float64) - targets.astype(np.float64)
                rmse = np.sqrt(np.mean(error ** 2, axis=-1))
                mae = np.mean(np.abs(error), axis=-1)
                timing, initialization = arrays["latency_ms"], arrays["scene_init_ms"]
                require(tuple(arrays["latency_phases"]) == phases and timing.shape == (4, 18, 5, 3)
                        and initialization.shape == (4, 5), f"Original DPM latency arrays for {identity}")
                require(np.isfinite(timing).all() and np.isfinite(initialization).all()
                        and (timing >= 0).all() and (initialization >= 0).all()
                        and np.allclose(timing[..., :2].sum(axis=-1), timing[..., 2], rtol=0, atol=1e-10),
                        f"Original DPM latency values for {identity}")
                for m, model in enumerate(models):
                    for t, (mask, budget) in enumerate(task_keys):
                        key = (model, identity, 314159, mask, budget)
                        close(float(rmse[m, t]), original_matrix[key], f"Original RMSE {key}")
                        close(float(mae[m, t]), archived_mae[key], f"Original MAE {key}")
                        prep, forward, total = timing[m, t].T
                        repetitions = (prep, forward, total, total + initialization[m], initialization[m])
                        for name, values in zip((*phases, "cold", "scene_init"), repetitions):
                            gathered_times.setdefault((model, budget, name), []).extend(values)

    costs = evidence.rows(folder + "computo_por_presupuesto.csv")
    require(len(costs) == len({(row["model"], int(row["budget"])) for row in costs}) == 24,
            "Original DPM latency table coverage")
    for row in costs:
        model, budget = row["model"], int(row["budget"])
        for phase in (*phases, "cold", "scene_init"):
            values = gathered_times[model, budget, phase]
            require(len(values) == int(row["n_cases"]) * 5 == 630, f"Original latency repetitions {model}/{budget}")
            for percentile, value in zip((50, 95), np.percentile(values, [50, 95])):
                close(float(value), float(row[f"{phase}_ms_p{percentile}"]),
                      f"Original latency P{percentile} {model}/{budget}/{phase}")
    print("Original DPM benchmark: 42 NPZ, 3024 RMSE/MAE pairs, and latency percentiles verified.")


def write_stage_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(report, stream, indent=2)
        stream.write("\n")
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path(SUPPLEMENT),
                        help=f"Path to {SUPPLEMENT} (default: current directory).")
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument("--tables-only", action="store_true",
                           help="Verify archived tables with the standard library only.")
    execution.add_argument("--check-code", type=Path, metavar="ZIP",
                           help="Verify the archived Colab source inventory and exit.")
    parser.add_argument("--stage-report", type=Path, metavar="JSON",
                        help="Save an ordered audit status after each verification stage.")
    args = parser.parse_args()

    report = {
        "status": "running",
        "scope": "code" if args.check_code else "tables" if args.tables_only else "paper_evidence",
        "stages": [],
    }

    def save_report():
        if args.stage_report:
            write_stage_report(args.stage_report, report)

    def stage(name, operation, *parameters, **options):
        if not args.stage_report:
            return operation(*parameters, **options)
        item = {"stage": name, "status": "running"}
        report["stages"].append(item)
        save_report()
        print(f"Starting: {name}", flush=True)
        try:
            result = operation(*parameters, **options)
        except BaseException:
            item["status"] = "failed"
            report["status"] = "failed"
            save_report()
            raise
        item["status"] = "passed"
        save_report()
        print(f"Completed: {name}", flush=True)
        return result

    try:
        save_report()
        if args.check_code:
            with args.check_code.open("rb") as stream:
                require(sha256(stream) == EXPERIMENTS_SHA256, f"SHA-256 mismatch for experiment archive: {args.check_code}")
                stream.seek(0)
                with ZipFile(stream) as archive:
                    hashes = stage("Registered Colab source inventory", verify_manifest, archive, "SHA256SUMS.txt")
            print(f"Colab source: {len(hashes)} files verified.")
            report["status"] = "passed"
            save_report()
            return
        if not args.tables_only:
            try:
                import numpy  # noqa: F401
            except ImportError:
                report["status"] = "failed"
                save_report()
                parser.exit(1, "Install dependencies with python -m pip install -r requirements.txt.\n")
        with args.evidence.open("rb") as stream:
            require(sha256(stream) == SUPPLEMENT_SHA256,
                    f"SHA-256 mismatch for the manuscript evidence archive: {args.evidence}")
            stream.seek(0)
            with ZipFile(stream) as archive:
                evidence = Evidence(archive)
                stage("Evidence file inventory", evidence.verify)
                print(f"SHA-256 verified for evidence ZIP and {len(evidence.hashes)} files.")
                pce_reference, validation = stage("Validation and PCE prior-role ablation", check_psr, evidence)
                intervals = not args.tables_only
                stage("Ridge control", check_ridge, evidence, intervals)
                stage("Estimator and loss factorial", check_factorial, evidence, pce_reference, validation)
                stage("RadioUNet pilot", check_radio, evidence)
                stage("Sampling replay reports", check_replays, evidence)
                original = stage("Four-system benchmark tables and costs", check_benchmark, evidence, intervals)
                stage("Baseline checkpoint histories", check_baseline_history, evidence)
                geo = stage("Geo2SigMap DIR selection and tables", check_geo_extension, evidence, original, intervals)
                if not args.tables_only:
                    stage("Four-system benchmark predictions", audit_original_predictions, evidence, original)
                    stage("Geo2SigMap DIR predictions", audit_geo_predictions, evidence, *geo)
    except (OSError, BadZipFile, KeyError, ValueError) as error:
        report["status"] = "failed"
        save_report()
        parser.exit(1, f"Verification failed: {error}\n")
    report["status"] = "passed"
    save_report()
    print("Archived tables verified." if args.tables_only else "Archived tables and prediction-level benchmark checks passed.")


if __name__ == "__main__":
    main()
