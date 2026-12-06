"""Render the network benchmark and the role-of-prior ablation."""

import csv
import hashlib
import io
import json
import math
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator


BENCHMARK_SHA256 = "ea9b3eb706715a962e7e8887513c9a5126707031e3e7578d6e78f76151f1769d"
BUDGETS = (20, 50, 100, 200, 350, 500)
MODES = ("000", "100", "110", "111")
GEO_EXTENSION_SHA256 = "4b0403e96bf42d42f7950d8291d56153579e05897c66f3624678bec348bcb2b0"

INK = "#18243A"
BLUE = "#17688C"
ORANGE = "#C96B33"
NEUTRAL = "#596577"
VIOLET = "#65559B"
GREEN = "#387561"
GRID = "#E3E8EE"
SHADE = "#EEF3F7"

BENCHMARK_STYLES = (
    ("rkhs_mse_cnn", "RKHS–MSE + CNN", BLUE, "D", "-", True),
    ("radiounet_s", "RadioUNet_S (adapted)", ORANGE, "s", (0, (4, 2)), False),
    ("geo2sigmap_dpm", "Geo2SigMap–DPM (extended)", VIOLET, "o", (0, (4, 1.6, 1, 1.6)), False),
    ("frade_dpm", "FRADE–DPM", NEUTRAL, "^", (0, (1, 1.45)), False),
)

ABLATION_STYLES = (
    ("000", NEUTRAL, "o", (0, (4, 2)), False),
    ("100", BLUE, "s", "-", True),
    ("110", ORANGE, "^", (0, (4, 1.6, 1, 1.6)), False),
    ("111", GREEN, "D", (0, (1, 1.45)), False),
)

STYLE_PARAMS = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "cm",
    "font.size": 8.7,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": NEUTRAL,
    "axes.linewidth": .6,
    "axes.labelpad": 3.8,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": .6,
    "ytick.major.width": .6,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "xtick.major.pad": 3,
    "ytick.major.pad": 2.5,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
}


def extended_benchmark(curves, budgets, data, original_sha256):
    """Replace only Geo's curve with the fixed DIR epoch-7 evaluation."""
    digest = hashlib.sha256(data).hexdigest()
    if digest != GEO_EXTENSION_SHA256:
        raise ValueError("The Geo2SigMap extension archive differs from the audited evaluation.")
    with ZipFile(io.BytesIO(data)) as archive:
        registered = json.loads(archive.read("registered_plan.json"))
        summary = json.loads(archive.read("resumen.json"))
        rows = list(csv.DictReader(io.StringIO(archive.read("metricas_por_tarea.csv").decode("utf-8-sig"))))
    plan = registered["protocol"]
    encoded = json.dumps(plan, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if (registered["sha256"] != hashlib.sha256(encoded).hexdigest()
            or summary["binding"] != registered["sha256"]
            or plan["original_zip_sha256"] != original_sha256
            or plan["seed"] != 314159 or summary["mapas"] != 42):
        raise ValueError("The extension is not bound to the original benchmark and selected seed.")
    maps = {int(number) for number, tx in plan["links"] if tx == 0}
    expected = {(number, mask, budget) for number in maps for mask in (42, 100, 2026) for budget in budgets}
    parsed = {(int(row["map_id"]), int(row["mask"]), int(row["budget"])): row for row in rows}
    if len(maps) != 42 or len(rows) != len(expected) or set(parsed) != expected:
        raise ValueError("The extension must cover exactly 42 maps, three masks and six budgets.")
    means = {}
    for field in ("geo_original", "geo_extension", "rkhs_archivado"):
        means[field] = []
        for budget in budgets:
            values = [float(parsed[number, mask, budget][field]) for number in sorted(maps) for mask in (42, 100, 2026)]
            if any(not math.isfinite(value) or value < 0 for value in values):
                raise ValueError("The extension contains invalid RMSE values.")
            means[field].append(math.fsum(values) / len(values))
    for field, method in (("geo_original", "geo2sigmap_dpm"), ("rkhs_archivado", "rkhs_mse_cnn")):
        if any(not math.isclose(old, value, abs_tol=1e-12, rel_tol=0)
               for old, value in zip(curves[method], means[field], strict=True)):
            raise ValueError("Archived comparison values differ from the original benchmark.")
    integrated = math.fsum((budgets[i + 1] - budgets[i]) *
                          (means["geo_extension"][i] + means["geo_extension"][i + 1]) / 2
                          for i in range(3)) / 180
    if not math.isclose(integrated, summary["aulc_20_200"]["medias_db"]["geo_extension"],
                        abs_tol=1e-12, rel_tol=0):
        raise ValueError("The updated curve does not reproduce the archived AULC.")
    return {**curves, "geo2sigmap_dpm": means["geo_extension"]}


def prepare_axis(axis):
    axis.set_axisbelow(True)
    axis.grid(axis="y", color=GRID, linewidth=.62)


def measurement_axis(axis, budgets, ylim, yticks, ylabel):
    axis.set(xscale="log", xlim=(18, 555), ylim=ylim, yticks=yticks,
             xlabel="Measurements, $B$ (log scale)", ylabel=ylabel)
    axis.set_xticks(budgets, [str(budget) for budget in budgets])
    axis.xaxis.set_minor_locator(NullLocator())
    axis.axvspan(20, 200, facecolor=SHADE, zorder=0)
    prepare_axis(axis)


def plot_curve(axis, budgets, values, label, color, marker, dash, emphasize, *, markersize=3.9, unfilled="white"):
    line, = axis.plot(
        budgets, values, label=label, color=color, marker=marker, linestyle=dash,
        linewidth=1.55 if emphasize else 1.3, markersize=markersize,
        markerfacecolor=color if emphasize else unfilled, markeredgewidth=.84,
        zorder=4 if emphasize else 3,
    )
    return line


def export_figure(figure, destination, stem, title):
    figure.savefig(destination / f"{stem}.pdf",
                   metadata={"Title": title, "CreationDate": None, "ModDate": None})
    figure.savefig(destination / f"{stem}.png", dpi=360)
    plt.close(figure)


def draw_benchmark(curves, budgets, destination):
    figure, axis = plt.subplots(figsize=(3.45, 2.52))
    figure.subplots_adjust(left=.15, right=.98, bottom=.184, top=.785)
    measurement_axis(axis, budgets, (2, 8.4), (2, 4, 6, 8), "Mean RMSE (dB)")
    handles = [
        plot_curve(axis, budgets, curves[method], label, color, marker, dash, emphasize)
        for method, label, color, marker, dash, emphasize in BENCHMARK_STYLES
    ]
    figure.legend(handles=[handles[0], handles[2], handles[1], handles[3]],
                  loc="upper center", bbox_to_anchor=(.5, .982), ncol=2, frameon=False,
                  fontsize=8.6, handlelength=2.05, handletextpad=.45,
                  columnspacing=1.15, borderaxespad=0)
    export_figure(figure, destination, "fig04_network_benchmark", "Network benchmark on RadioMapSeer")


def draw_ablation(aulc, curves, gain, budgets, destination):
    figure = plt.figure(figsize=(6.0, 2.58))
    summary = figure.add_axes((.102, .205, .351, .65))
    budget = figure.add_axes((.562, .205, .415, .65))
    summary.set_title("(a) Integrated error", loc="left", pad=7, fontsize=9.5, fontweight="bold")
    budget.set_title("(b) Error across budgets", loc="left", pad=7, fontsize=9.5, fontweight="bold")
    prepare_axis(summary)
    summary.set(ylabel="AULC (dB)", xlim=(-.38, 3.38), ylim=(1.86, 4.58),
                yticks=(2, 2.5, 3, 3.5, 4, 4.5))
    summary.set_xticks(range(4), ["000\nNo prior", "100\n+Input", "110\n+Base", "111\n+Residuals"])

    modes = [style[0] for style in ABLATION_STYLES]
    values = [aulc[mode] for mode in modes]
    for step, color in enumerate((BLUE, ORANGE, GREEN)):
        summary.plot([step, step + 1], values[step:step + 2], color=color,
                     linewidth=1.74 if step == 0 else 1.28, zorder=2)
    for index, (value, (_, color, marker, _, emphasize)) in enumerate(zip(values, ABLATION_STYLES, strict=True)):
        summary.scatter(index, value, edgecolors=color,
                        facecolor=color if emphasize else "white", marker=marker,
                        s=26, linewidth=.92, zorder=4)
        annotation_y = -9 if index == 1 else 7
        summary.annotate(f"{value:.4f}", xy=(index, value), xytext=(0, annotation_y),
                         textcoords="offset points", ha="center",
                         va="top" if annotation_y < 0 else "bottom", fontsize=8.2)
    summary.annotate(f"{gain:.4f} dB lower", xy=(.48, 3.21), xytext=(.76, 3.47),
                     color=BLUE, fontsize=8.7, ha="left", va="center",
                     arrowprops={"arrowstyle": "-", "color": BLUE, "lw": .67})

    measurement_axis(budget, budgets, (1.5, 9.5), (2, 4, 6, 8), "RMSE (dB)")
    by_mode = {}
    for mode, color, marker, dash, emphasize in ABLATION_STYLES:
        size = {"000": 3.9, "100": 3.1, "110": 4.8, "111": 4.8}[mode]
        by_mode[mode] = plot_curve(budget, budgets, curves[mode], mode, color, marker, dash,
                                   emphasize, markersize=size, unfilled="none")
    budget.legend(handles=[by_mode[mode] for mode in ("000", "110", "100", "111")],
                  loc="upper right", ncol=2, frameon=False, fontsize=8.7,
                  handlelength=1.8, handletextpad=.42, columnspacing=.85, borderaxespad=.35)
    export_figure(figure, destination, "fig05_prior_ablation", "Prior integration ablation on RadioMap-PCE")
