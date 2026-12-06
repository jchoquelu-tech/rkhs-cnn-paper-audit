"""Recreate the five IEEE Access manuscript figures from archived inputs."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from draw_01_02 import render as draw_schematics
from draw_03 import render as draw_scenes
from draw_04_05 import (
    BENCHMARK_SHA256,
    BUDGETS,
    MODES,
    STYLE_PARAMS,
    draw_ablation,
    draw_benchmark,
    extended_benchmark,
)


HERE = Path(__file__).resolve().parent
SUPPLEMENT = "Suplemento_Reproducibilidad_RKHS_CNN.zip"
SUPPLEMENT_SHA256 = "6b6385b3755f5e4ef3b0400e9163bb9084a619a33f63b924d805bc8870dd6846"
BENCHMARK_METHODS = ("rkhs_mse_cnn", "radiounet_s", "geo2sigmap_dpm", "frade_dpm")


def read_csv(archive, name):
    text = archive.read(name).decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text)))


def check_aulc(values, expected):
    first_four = values[:4]
    area = math.fsum(
        (right - left) * (y_left + y_right) * 0.5
        for left, right, y_left, y_right in zip(
            BUDGETS[:3], BUDGETS[1:4], first_four[:-1], first_four[1:], strict=True
        )
    )
    if not math.isclose(area / (BUDGETS[3] - BUDGETS[0]), expected, abs_tol=1e-12, rel_tol=0):
        raise ValueError("The recomputed AULC differs from the archived value.")


def read_benchmark(evidence):
    data = evidence.read("datos/benchmark_dpm/benchmark_redes_dpm.zip")
    if hashlib.sha256(data).hexdigest() != BENCHMARK_SHA256:
        raise ValueError("The original benchmark ZIP differs from the audited benchmark.")
    with ZipFile(io.BytesIO(data)) as archive:
        summary = json.loads(archive.read("resumen.json"))
        evaluation = json.loads(archive.read("registro_evaluacion.json"))["protocol"]
        training = json.loads(archive.read("registro_entrenamiento.json"))["protocol"]
        table = read_csv(archive, "computo_por_presupuesto.csv")
        contrasts = read_csv(archive, "contrastes_aulc.csv")
    if (summary["map_count"] != 42 or summary["model_seed"] != 314159
            or summary["paired_rows"] != 3024 or len(evaluation["links"]) != 42
            or training["configuration"]["primary_window"] != [20, 200]):
        raise ValueError("The benchmark cohort differs from the audited protocol.")

    indexed = {(row["model"], int(row["budget"])): row for row in table}
    expected = {(method, budget) for method in BENCHMARK_METHODS for budget in BUDGETS}
    if len(table) != len(expected) or set(indexed) != expected:
        raise ValueError("Expected one row for each benchmark method and budget.")
    aulc = {row["comparator"]: float(row["comparator_aulc_db"]) for row in contrasts}
    aulc["rkhs_mse_cnn"] = float(contrasts[0]["rkhs_aulc_db"])
    curves = {}
    for method in BENCHMARK_METHODS:
        rows = [indexed[method, budget] for budget in BUDGETS]
        if any(int(row["n_cases"]) != 126 for row in rows):
            raise ValueError("Each curve point must cover 42 maps and three masks.")
        values = [float(row["mean_rmse_db"]) for row in rows]
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("Benchmark RMSE must be finite and nonnegative.")
        check_aulc(values, aulc[method])
        curves[method] = values
    geo_data = evidence.read("datos/geo_dir_42/geo2sigmap_dir_epoca7_evaluacion_42.zip")
    return extended_benchmark(curves, BUDGETS, geo_data, BENCHMARK_SHA256)


def read_ablation(evidence):
    summary = json.loads(evidence.read("datos/psr_pce/resumen.json"))
    cities = read_csv(evidence, "datos/psr_pce/aulc_por_ciudad.csv")
    rows = read_csv(evidence, "datos/psr_pce/rmse_por_presupuesto.csv")
    if (summary["maps"] != 33 or summary["cities"] != len(cities) or len(cities) != 3
            or summary["city_weighting"] != "equal" or summary["primary_window"] != [20, 200]):
        raise ValueError("The PCE ablation cohort differs from the audited protocol.")
    if {row["city"]: int(row["maps"]) for row in cities} != {
        "Hamburg": 14, "Luxembourg": 9, "Taipei": 10
    }:
        raise ValueError("Unexpected PCE map count by city.")
    if tuple(int(row["budget"]) for row in rows) != BUDGETS:
        raise ValueError("The PCE measurement budgets differ from the audited protocol.")

    curves = {mode: [float(row[mode]) for row in rows] for mode in MODES}
    aulc = summary["aulc_rmse_db"]
    for mode in MODES:
        from_cities = math.fsum(float(city[mode]) for city in cities) / len(cities)
        if not math.isclose(from_cities, aulc[mode], abs_tol=1e-12, rel_tol=0):
            raise ValueError("The city-weighted PCE AULC differs from the archived value.")
        check_aulc(curves[mode], aulc[mode])
    gain = aulc["000"] - aulc["100"]
    if not math.isclose(gain, summary["transitions"]["000_to_100"]["gain_db"], abs_tol=1e-12, rel_tol=0):
        raise ValueError("The PCE AULC reduction differs from the archived value.")
    return aulc, curves, gain


def open_evidence(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != SUPPLEMENT_SHA256:
        raise ValueError("The supplement ZIP differs from the registered SHA-256.")
    return ZipFile(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figure", choices=("all", "schematics", "scenes", "benchmark", "ablation"), default="all",
    )
    parser.add_argument("--evidence", type=Path, default=HERE.parent / SUPPLEMENT)
    parser.add_argument("--output", type=Path, default=HERE / "output")
    args = parser.parse_args()

    chosen = args.figure
    args.output.mkdir(parents=True, exist_ok=True)
    if chosen in ("all", "schematics"):
        draw_schematics(args.output)
    if chosen in ("all", "scenes"):
        draw_scenes(args.output)
    if chosen in ("all", "benchmark", "ablation"):
        with open_evidence(args.evidence) as evidence, plt.rc_context(STYLE_PARAMS):
            if chosen in ("all", "benchmark"):
                draw_benchmark(read_benchmark(evidence), BUDGETS, args.output)
            if chosen in ("all", "ablation"):
                aulc, curves, gain = read_ablation(evidence)
                draw_ablation(aulc, curves, gain, BUDGETS, args.output)
    print(f"Figures written to {args.output}")


if __name__ == "__main__":
    main()
