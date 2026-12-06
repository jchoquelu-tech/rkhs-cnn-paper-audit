"""Render the two archived RadioMapSeer validation scenes."""

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.lines import Line2D
import numpy as np


HERE = Path(__file__).resolve().parent
STEM = "fig03_radio_map_reconstruction"
BUDGET = 20
SCENE_IDS = [(442, 75), (485, 69)]

INK = "#18243A"
BLUE = "#17688C"
ORANGE = "#C96B33"
NEUTRAL = "#596577"
BUILDINGS = "#C2CCD9"
BORDER = "#8897A9"
LAND = "#FFFFFF"
GEOMETRY = ListedColormap([LAND, BUILDINGS])
GAIN = Normalize(vmin=-127, vmax=-47)
ERROR = Normalize(vmin=0, vmax=12)
GRID_SIDE = 256
EXTENT = (-0.5, 255.5, -0.5, 255.5)
QUERY_SIZE = 0.72
TITLES = (
    ("Scene", "20 measurements"),
    ("DPM gain", "full grid"),
    ("DPM gain", "at queries"),
    ("RKHS prior", "at queries"),
    ("RKHS + CNN", "at queries"),
    ("Absolute error", "at queries"),
)


def load_checked_scenes():
    manifest = json.loads((HERE / "fig03_sources.json").read_text(encoding="utf-8"))
    artifact = HERE / "fig03_inputs.npz"
    with artifact.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != manifest["sha256"]:
        raise ValueError("Figure 3 inputs do not match their SHA-256 manifest.")
    if [(scene["map_id"], scene["tx_id"]) for scene in manifest["scenes"]] != SCENE_IDS:
        raise ValueError("Figure 3 input scenes do not match the manuscript selection.")

    scenes = []
    with np.load(artifact, allow_pickle=False) as source:
        for map_id, tx_id in SCENE_IDS:
            prefix = f"{map_id}_{tx_id}_"
            scenes.append({
                "map_id": map_id,
                "tx_id": tx_id,
                "raw": {
                    key: source[prefix + key]
                    for key in ("buildings", "gain_uint8", "tx_row_col", "geometry_support_uids")
                },
                "strict": {
                    key: source[prefix + key]
                    for key in ("query_uids", "target_db", "prior_db", "observed_uids_20",
                                "observed_db_20", "prediction_db")
                },
            })
    return scenes


def gain_reference(raw, buildings):
    row, col = raw["tx_row_col"]
    yy, xx = np.ogrid[:GRID_SIDE, :GRID_SIDE]
    valid = (~buildings) & ((yy - row) ** 2 + (xx - col) ** 2 >= 4)
    dense = np.maximum(-127., -147. + 100. * raw["gain_uint8"].astype(float) / 255.)
    return np.ma.masked_where(~valid, dense)


def query_xy(uids):
    rows, columns = np.divmod(uids, GRID_SIDE)
    return columns, GRID_SIDE - 1 - rows


def raster(axis, values, cmap, norm=None):
    axis.imshow(
        values,
        extent=EXTENT,
        origin="upper",
        interpolation="nearest",
        cmap=cmap,
        norm=norm,
    )


def checked_values(scene):
    raw = scene["raw"]
    strict = scene["strict"]
    buildings = raw["buildings"] > 0
    queries = strict["query_uids"]
    support = strict[f"observed_uids_{BUDGET}"]
    assert len(queries) == np.unique(queries).size == 2048
    assert len(support) == np.unique(support).size == BUDGET
    assert np.intersect1d(queries, support).size == 0
    np.testing.assert_array_equal(support, raw["geometry_support_uids"])
    reference = gain_reference(raw, buildings)
    for uids, archived_db in (
        (queries, strict["target_db"]),
        (support, strict[f"observed_db_{BUDGET}"]),
    ):
        assert not np.ma.getmaskarray(reference).flat[uids].any()
        np.testing.assert_allclose(reference.data.flat[uids], archived_db, atol=1e-5, rtol=0)
    prior_display = np.clip(strict["prior_db"], GAIN.vmin, GAIN.vmax)
    prediction = strict["prediction_db"]
    target = strict["target_db"]
    assert prediction.shape == prior_display.shape == target.shape == queries.shape
    assert all(np.isfinite(values).all() for values in (prediction, prior_display, target))
    error = np.abs(prediction - target)
    return buildings, reference, support, queries, (target, prior_display, prediction, error)


def make_axis(fig, x, y, size):
    fig_width, fig_height = fig.get_size_inches()
    axis = fig.add_axes([x / fig_width, y / fig_height, size / fig_width, size / fig_height])
    axis.set(xlim=EXTENT[:2], ylim=EXTENT[2:], aspect="equal", xticks=[], yticks=[])
    for spine in axis.spines.values():
        spine.set_color(BORDER)
        spine.set_linewidth(0.55)
    return axis


def colorbar(fig, left, width, *, error):
    fig_width, fig_height = fig.get_size_inches()
    axis = fig.add_axes([left / fig_width, 0.53 / fig_height, width / fig_width, 0.086 / fig_height])
    mapping = plt.cm.ScalarMappable(norm=ERROR if error else GAIN, cmap="magma" if error else "viridis")
    scale = fig.colorbar(
        mapping,
        cax=axis,
        orientation="horizontal",
        ticks=(0, 4, 8, 12) if error else (-127, -107, -87, -67, -47),
        extend="max" if error else "neither",
    )
    scale.outline.set_linewidth(0.55)
    scale.outline.set_edgecolor(BORDER)
    scale.ax.tick_params(length=2.4, width=0.55, pad=2, labelsize=7.7)
    fig.text(
        (left + width / 2) / fig_width,
        0.65 / fig_height,
        "Error (dB)" if error else "Shared gain scale (dB)",
        ha="center",
        va="bottom",
        fontsize=8.1,
        fontweight="bold",
    )


def add_scale_bar(fig, scene_left, panel_size):
    width, height = fig.get_size_inches()
    line_width = panel_size * (100 / GRID_SIDE) / width
    middle = (scene_left + panel_size / 2) / width
    bottom = 0.59 / height
    left = middle - line_width / 2
    right = middle + line_width / 2
    fig.add_artist(Line2D([left, left, right, right], [bottom + 0.014, bottom, bottom, bottom + 0.014],
                          transform=fig.transFigure, lw=0.65, color=NEUTRAL))
    fig.text(middle, 0.49 / height, "100 m", ha="center", va="center", fontsize=7.7, color=NEUTRAL)


def render(out):
    scenes = load_checked_scenes()
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "cm",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "pdf.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(6.40, 3.08))
    width, height = fig.get_size_inches()
    left, right, gap = 0.66, 0.08, 0.075
    panel_size = (width - left - right - 5 * gap) / 6
    columns = [left + col * (panel_size + gap) for col in range(6)]
    for column, (title, detail) in zip(columns, TITLES, strict=True):
        anchor = (column + panel_size / 2) / width
        fig.text(anchor, 2.92 / height, title, ha="center", va="baseline",
                 fontsize=8.6, fontweight="bold")
        fig.text(anchor, 2.79 / height, detail, ha="center", va="baseline",
                 fontsize=7.7, color=NEUTRAL)

    for y, scene in zip((1.79, 0.81), scenes, strict=True):
        buildings, reference, support, queries, query_values = checked_values(scene)
        axes = [make_axis(fig, x, y, panel_size) for x in columns]
        for axis in axes:
            raster(axis, buildings, GEOMETRY)
        axes[0].scatter(
            *query_xy(support), s=13, marker="o", facecolors="white",
            edgecolor=ORANGE, linewidth=0.88, zorder=3, clip_on=False,
        )
        row, col = raw_tx = scene["raw"]["tx_row_col"]
        assert len(raw_tx) == 2
        axes[0].scatter(
            col, GRID_SIDE - 1 - row, s=48, marker="*", facecolor=BLUE,
            edgecolor="white", linewidth=0.55, zorder=4,
        )
        raster(axes[1], reference, cmap="viridis", norm=GAIN)
        qx, qy = query_xy(queries)
        for index, (axis, values) in enumerate(zip(axes[2:], query_values, strict=True)):
            is_error = index == 3
            axis.scatter(
                qx, qy, c=values, marker="s", s=QUERY_SIZE, linewidths=0,
                norm=ERROR if is_error else GAIN,
                cmap="magma" if is_error else "viridis", zorder=2,
            )
        center = y + panel_size / 2
        fig.text(0.055 / width, (center + 0.065) / height, f"Map {scene['map_id']}",
                 ha="left", va="center", fontsize=8.4, fontweight="bold")
        fig.text(0.055 / width, (center - 0.085) / height, f"TX {scene['tx_id']}",
                 ha="left", va="center", fontsize=7.8, color=NEUTRAL)
        print(
            f"Map {scene['map_id']}, TX {scene['tx_id']}: "
            f"{support.size} measurements, {queries.size} queries, "
            f"RMSE {np.sqrt(np.mean(np.square(query_values[-1]))):.6f} dB"
        )

    add_scale_bar(fig, columns[0], panel_size)
    colorbar(fig, columns[1], columns[4] + panel_size - columns[1] - 0.1, error=False)
    colorbar(fig, columns[5] + 0.075, panel_size - 0.09, error=True)
    legend_handles = [
        Line2D([], [], marker="s", markerfacecolor=BUILDINGS, markeredgecolor="none",
               linestyle="none", markersize=5.1, label="Building"),
        Line2D([], [], marker="*", markerfacecolor=BLUE, markeredgecolor="white",
               linestyle="none", markersize=8, label="Transmitter"),
        Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor=ORANGE,
               linestyle="none", markersize=4.7, label="Measurement"),
        Line2D([], [], marker="s", markerfacecolor=BLUE, markeredgecolor="none",
               linestyle="none", markersize=3.6, label="Color-coded query"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.053 / height),
        frameon=False,
        fontsize=8.0,
        ncols=4,
        handlelength=0.8,
        handletextpad=0.47,
        columnspacing=1.4,
    )
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{STEM}.pdf", dpi=600, metadata={
        "Title": "Radio-map reconstruction with 20 measurements",
        "Subject": "RadioMapSeer DPM validation, acquisition mask 42, CNN seed 314159",
        "CreationDate": None,
        "ModDate": None,
    })
    fig.savefig(out / f"{STEM}.png", dpi=300)
    plt.close(fig)
