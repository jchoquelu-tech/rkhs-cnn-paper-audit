"""Render the inference workflow and equidistant receiver diagrams."""

from heapq import heappop, heappush
from itertools import product
from math import atan2, cos, dist, exp, hypot, isclose, pi, sin, sqrt

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, Polygon, Rectangle


INK = "#18243A"
BLUE = "#17688C"
ORANGE = "#C96B33"
ORANGE_INK = "#9C4A21"
NEUTRAL = "#596577"
WHITE = "#FFFFFF"
PALE_BLUE = "#EFF6FA"
PALE_ORANGE = "#FCF4EF"
BUILDING = "#CBD4DE"
EDGE = "#A4B1BE"
GRID = "#E1E7ED"
PALE_GRID = "#ECF1F5"
FIGURES = ("fig01_rkhs_cnn_workflow", "fig02_equidistant_receivers")

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "cm",
    "pdf.fonttype": 42,
    "axes.unicode_minus": True,
    "figure.facecolor": WHITE,
    "savefig.facecolor": WHITE,
})


def figure(width, height):
    """Use points for both page dimensions and figure coordinates."""
    fig = plt.figure(figsize=(width / 72.0, height / 72.0))
    axis = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    axis.set_axis_off()
    return fig, axis


def text(axis, x, y, value, *, size=8.25, weight="normal", color=INK, align="left"):
    return axis.text(
        x, y, value, ha=align, va="center", fontsize=size,
        fontweight=weight, color=color,
    )


def trace(axis, points, *, color=INK, size=1, dash=None):
    line, = axis.plot(
        *zip(*points), color=color, linewidth=size,
        solid_capstyle="round", solid_joinstyle="round", zorder=3,
    )
    if dash:
        line.set_dashes(dash)
    return line


def arrow(axis, points, *, color=INK):
    trace(axis, points, color=color, size=1.02)
    (x0, y0), (x, y) = points[-2:]
    angle = atan2(y - y0, x - x0)
    head = [(x, y)]
    for side in (-1, 1):
        head.append((x - 5 * cos(angle + side * pi / 6),
                     y - 5 * sin(angle + side * pi / 6)))
    axis.add_patch(Polygon(head, color=color, linewidth=0, zorder=4))


def box(axis, x, y, width, height, title, *, color=INK, fill=WHITE, size=9):
    edge = color if fill != WHITE else EDGE
    axis.add_patch(Rectangle(
        (x, y), width, height, facecolor=fill, edgecolor=edge, linewidth=.78,
    ))
    text(axis, x + width / 2, y + 11, title, size=size,
         weight="bold", color=color, align="center")


GRID_COLS, GRID_ROWS = 12, 8
BUILDINGS_THUMBNAIL = {
    (x, y)
    for x0, y0, width, height in ((3, 1, 2, 3), (7, 0, 2, 2), (8, 4, 2, 3), (1, 5, 3, 2))
    for x in range(x0, x0 + width)
    for y in range(y0, y0 + height)
}
TRANSMITTER_THUMBNAIL = (2, 3)
OBSERVATIONS_THUMBNAIL = {(2, 1): 1, (5, 2): -1, (6, 5): 1, (10, 3): -1, (5, 7): 1}


def tint(base, color, value):
    return tuple(a + value * (b - a) for a, b in zip(to_rgb(base), to_rgb(color)))


def thumbnail(axis, left, top, size, mode):
    """Illustrate the support and dense maps with a shared synthetic grid."""
    assert not BUILDINGS_THUMBNAIL.intersection(OBSERVATIONS_THUMBNAIL)
    for column, row in product(range(GRID_COLS), range(GRID_ROWS)):
        fill = WHITE
        if (column, row) in BUILDINGS_THUMBNAIL:
            fill = BUILDING
        elif mode == "prior":
            reach = hypot(column - TRANSMITTER_THUMBNAIL[0], row - TRANSMITTER_THUMBNAIL[1])
            strength = .16 + .75 * exp(-reach / 6)
            if 4 < column < 8 and 1 <= row <= 3:
                strength *= .65
            fill = tint(PALE_BLUE, BLUE, strength)
        elif mode == "correction":
            local = sum(sign * exp(-((column - x) ** 2 + (row - y) ** 2) / 6.5)
                        for (x, y), sign in OBSERVATIONS_THUMBNAIL.items())
            fill = tint(WHITE, ORANGE if local < 0 else BLUE, min(.82, abs(local) * .68))
        x, y = left + column * size, top + (GRID_ROWS - row - 1) * size
        axis.add_patch(Rectangle((x, y), size, size, color=fill, linewidth=0))
    axis.add_patch(Rectangle(
        (left, top), GRID_COLS * size, GRID_ROWS * size,
        facecolor="none", edgecolor=EDGE, linewidth=.55,
    ))
    markers = {}
    if mode == "geometry":
        markers = {TRANSMITTER_THUMBNAIL: 1}
    elif mode in ("support", "residual"):
        markers = OBSERVATIONS_THUMBNAIL
    for (column, row), sign in markers.items():
        x = left + (column + .5) * size
        y = top + (GRID_ROWS - row - .5) * size
        if mode == "geometry":
            mark = Rectangle((x - 2.15, y - 2.15), 4.3, 4.3, facecolor=INK)
        else:
            mark = Circle(
                (x, y), 1.58, facecolor=ORANGE if mode == "residual" and sign < 0 else INK,
            )
        mark.set_edgecolor(WHITE)
        mark.set_linewidth(.53)
        axis.add_patch(mark)


def workflow():
    fig, axis = figure(507.6, 221)
    text(axis, 9, 14, "(a) Geometric estimation", size=10.8, weight="bold", color=BLUE)
    trace(axis, [(9, 23), (308, 23)], color=BLUE, size=.66)
    text(axis, 9, 108, "(b) Convolutional correction", size=10.8, weight="bold", color=ORANGE_INK)
    trace(axis, [(9, 117), (203, 117)], color=ORANGE, size=.66)

    box(axis, 9, 34, 95, 56, "Scene geometry")
    thumbnail(axis, 16, 54, 3.5, "geometry")
    text(axis, 65, 62, "Buildings", size=7.85)
    text(axis, 65, 74, "and TX", size=7.85)
    box(axis, 121, 34, 81, 56, "RKHS", color=BLUE, fill=PALE_BLUE, size=8.65)
    text(axis, 161.5, 64, "11 descriptors", size=7.9, align="center")
    text(axis, 161.5, 76, "Gaussian kernel", size=7.9, align="center")
    box(axis, 220, 34, 88, 56, "Initial map", color=BLUE, fill=PALE_BLUE)
    thumbnail(axis, 227, 54, 3.5, "prior")
    text(axis, 287, 67, r"$p_m$ (dB)", size=8.4, align="center")

    box(axis, 9, 131, 95, 63, "Sparse readings")
    thumbnail(axis, 16, 153, 3.5, "support")
    text(axis, 65, 162, "Sampled", size=7.85)
    text(axis, 65, 174, "sites", size=7.85)
    box(axis, 220, 131, 88, 63, "Residuals", color=ORANGE_INK,
        fill=PALE_ORANGE, size=8.65)
    thumbnail(axis, 227, 150, 3.4, "residual")
    text(axis, 286, 163, r"$L_1$", size=9, align="center")
    text(axis, 264, 185, r"$(y_m-p_m)/\sigma$", size=7.75, align="center")
    box(axis, 331, 131, 78, 63, "CNN", color=ORANGE_INK, fill=PALE_ORANGE)
    thumbnail(axis, 349, 150, 3.4, "correction")
    text(axis, 370, 185, "Normalized output", size=7.7, align="center")
    box(axis, 435, 131, 63.6, 63, "Add and clip", color=BLUE, fill=PALE_BLUE, size=8.45)
    text(axis, 467, 160, r"$p_m + \Delta y_{m,B}$", size=9, align="center")
    text(axis, 467, 177, r"$[-127,-47]$", size=7.7, align="center")
    text(axis, 467, 188, "Final map (dB)", size=7.45, align="center")

    arrow(axis, [(104, 62), (121, 62)], color=BLUE)
    arrow(axis, [(202, 62), (220, 62)], color=BLUE)
    arrow(axis, [(308, 62), (467, 62), (467, 131)], color=BLUE)
    arrow(axis, [(370, 62), (370, 131)], color=BLUE)
    axis.add_patch(Circle((370, 62), 1.65, facecolor=BLUE, linewidth=0, zorder=5))
    arrow(axis, [(255, 90), (255, 131)], color=BLUE)
    arrow(axis, [(104, 162), (220, 162)], color=ORANGE_INK)
    arrow(axis, [(308, 162), (331, 162)], color=ORANGE_INK)
    arrow(axis, [(409, 162), (435, 162)], color=ORANGE_INK)
    text(axis, 420, 53, "Output base (S)", size=8.1, color=BLUE, align="center")
    text(axis, 377, 99, "Input channel (P)", size=8, color=BLUE)
    text(axis, 261, 107, "Residual reference (R)", size=7.9, color=BLUE)
    text(axis, 162, 152, "Observed gains", size=8.1, color=ORANGE_INK, align="center")
    text(axis, 422, 151, r"$\times\sigma$", size=8.4, color=ORANGE_INK, align="center")

    trace(axis, [(9, 204), (498.6, 204)], color=EDGE, size=.53)
    text(axis, 9, 213, "CNN inputs", size=8.1, weight="bold")
    text(axis, 63, 213, "Buildings, TX, normalized prior and residuals, support mask, and valid-domain mask.",
         size=8.1, color=NEUTRAL)
    return fig


TX, RX1, RX2 = (20, 22), (38, 22), (20, 40)
BUILDINGS = ((26, 30, 19, 26), (42, 46, 18, 24), (36, 39, 32, 36), (13, 16, 32, 37))
OCCUPIED = {(x, y) for x0, x1, y0, y1 in BUILDINGS
            for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)}
NEIGHBORS = [(x, y, hypot(x, y)) for x, y in product((-1, 0, 1), repeat=2) if x or y]


def blocked_intervals(start, end):
    """Intersect the link with the occupied unit cells and merge intervals."""
    intervals = []
    for cell in OCCUPIED:
        low, high = 0.0, 1.0
        for origin, target, center in zip(start, end, cell):
            change = target - origin
            left, right = center - .5, center + .5
            if change:
                enter, exit = sorted(((left - origin) / change, (right - origin) / change))
                low, high = max(low, enter), min(high, exit)
            elif not left <= origin <= right:
                high = -1.0
        if high > low:
            intervals.append((low, high))
    merged = []
    for low, high in sorted(intervals):
        if merged and low <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(high, merged[-1][1])
        else:
            merged.append((low, high))
    return merged


def minimum_cost(start, end):
    """Solve the eight-neighbor path with mean endpoint weights."""
    costs, previous, queue = {start: 0.0}, {}, [(0.0, start)]
    while queue:
        cost, cell = heappop(queue)
        if cost > costs[cell]:
            continue
        if cell == end:
            path = [end]
            while path[-1] != start:
                path.append(previous[path[-1]])
            return cost, path[::-1]
        x, y = cell
        for dx, dy, length in NEIGHBORS:
            neighbor = x + dx, y + dy
            if not all(0 <= coordinate < 64 for coordinate in neighbor):
                continue
            weight_from = 8 if cell in OCCUPIED else 1
            weight_to = 8 if neighbor in OCCUPIED else 1
            candidate = cost + length * (weight_from + weight_to) / 2
            if candidate < costs.get(neighbor, float("inf")) - 1e-12:
                costs[neighbor] = candidate
                previous[neighbor] = cell
                heappush(queue, (candidate, neighbor))
    raise RuntimeError(f"No path from {start} to {end}")


def geometry_panel(axis, left, title, lower_left, *, local=False):
    x0, y0 = lower_left
    side = 31 if local else 35
    width, top = 113, 25
    scale = width / side

    def at(point):
        x, y = point
        return left + (x - x0) * scale, top + width - (y - y0) * scale

    text(axis, left, 13, title, size=8.95, weight="bold")
    axis.add_patch(Rectangle((left, top), width, width, facecolor=PALE_BLUE if local else WHITE, linewidth=0))
    steps = range(1 if local else 5, side, 1 if local else 5)
    for step in steps:
        x, y = x0 + step, y0 + step
        x_point, y_point = at((x, y))
        grid_color = PALE_GRID if local and step % 5 else GRID
        axis.plot((x_point, x_point), (top, top + width), color=grid_color, linewidth=.4, zorder=1)
        axis.plot((left, left + width), (y_point, y_point), color=grid_color, linewidth=.4, zorder=1)

    for xmin, xmax, ymin, ymax in BUILDINGS:
        xmin, ymin = max(x0, xmin - .5), max(y0, ymin - .5)
        xmax, ymax = min(x0 + side, xmax + .5), min(y0 + side, ymax + .5)
        if xmin >= xmax or ymin >= ymax:
            continue
        left_edge, top_edge = at((xmin, ymax))
        axis.add_patch(Rectangle(
            (left_edge, top_edge), (xmax - xmin) * scale, (ymax - ymin) * scale,
            facecolor=BUILDING, edgecolor=EDGE, linewidth=.53, zorder=2,
        ))
    axis.add_patch(Rectangle((left, top), width, width, facecolor="none",
                             edgecolor=BLUE if local else EDGE, linewidth=.7, zorder=2))
    return at, scale


def mark_point(axis, at, place, label):
    x, y = at(place)
    if label == "RX1":
        marker = Rectangle((x - 3.1, y - 3.1), 6.2, 6.2, facecolor=ORANGE)
    elif label == "RX2":
        marker = Circle((x, y), 3.35, facecolor=BLUE)
    else:
        marker = Polygon([(x, y - 4.3), (x - 3.9, y + 3.1), (x + 3.9, y + 3.1)], facecolor=INK)
    marker.set_edgecolor(WHITE)
    marker.set_linewidth(.87)
    marker.set_zorder(5)
    axis.add_patch(marker)
    return x, y


def mark_locations(axis, at):
    for place, label, dx, dy in ((TX, "TX", -18, -3), (RX1, "RX1", -7, -9), (RX2, "RX2", 7, 0)):
        x, y = mark_point(axis, at, place, label)
        text(axis, x + dx, y + dy, label, size=8.35, weight="bold")


def equidistant_receivers():
    fig, axis = figure(388.8, 177)
    distance = dist(TX, RX1)
    blocked_rx1, blocked_rx2 = blocked_intervals(TX, RX1), blocked_intervals(TX, RX2)
    length_inside = distance * sum(high - low for low, high in blocked_rx1)
    cost_rx1, path_rx1 = minimum_cost(TX, RX1)
    cost_rx2, path_rx2 = minimum_cost(TX, RX2)
    closest = min(OCCUPIED, key=lambda cell: (dist(RX1, cell), cell))
    window = set(product(range(RX1[0] - 15, RX1[0] + 16), range(RX1[1] - 15, RX1[1] + 16)))
    occupancy = len(OCCUPIED & window)
    assert distance == dist(TX, RX2) == 18
    assert isclose(length_inside, 5) and not blocked_rx2
    assert isclose(cost_rx1, 10 + 8 * sqrt(2)) and isclose(cost_rx2, 18)
    assert not (OCCUPIED & set(path_rx1 + path_rx2))
    assert closest == (42, 22) and dist(closest, RX1) == 4 and occupancy == 95

    base = (12.5, 12.5)
    left = 7
    at, _ = geometry_panel(axis, left, "(a) Direct links", base)
    trace(axis, [at(TX), at(RX1)], color=BLUE, size=1.45)
    trace(axis, [at(TX), at(RX2)], color=BLUE, size=1.45, dash=(3.1, 2.2))
    for low, high in blocked_rx1:
        start = (TX[0] + (RX1[0] - TX[0]) * low, TX[1])
        end = (TX[0] + (RX1[0] - TX[0]) * high, TX[1])
        trace(axis, [at(start), at(end)], color=ORANGE, size=3.15)
        x, y = at(((start[0] + end[0]) / 2, TX[1]))
        text(axis, x, y - 8, f"{length_inside:g} m", size=8.35, weight="bold",
             color=ORANGE_INK, align="center")
    mark_locations(axis, at)
    text(axis, left, 150, f"Both links: {distance:g} m")
    text(axis, left, 162, f"Blocked: RX1 {100 * length_inside / distance:.1f}%, RX2 0%",
         size=7.75, color=NEUTRAL)

    left = 138
    at, _ = geometry_panel(axis, left, "(b) Minimum-cost paths", base)
    trace(axis, [at(TX), at(RX1)], color=NEUTRAL, size=.83, dash=(2.1, 2.2))
    trace(axis, [at(place) for place in path_rx1], color=ORANGE, size=2.0)
    trace(axis, [at(place) for place in path_rx2], color=BLUE, size=1.55, dash=(3.1, 2.2))
    mark_locations(axis, at)
    text(axis, left, 150, f"Cost: RX1 {cost_rx1:.2f}, RX2 {cost_rx2:.2f}", size=7.9)
    text(axis, left, 162, "Weights: outdoor 1, building 8", size=7.75, color=NEUTRAL)

    left = 269
    at, scale = geometry_panel(
        axis, left, "(c) RX1 neighborhood", (RX1[0] - 15.5, RX1[1] - 15.5), local=True,
    )
    trace(axis, [at(RX1), at(closest)], color=ORANGE, size=1.7)
    x, y = mark_point(axis, at, RX1, "RX1")
    text(axis, x - 8, y + 11, "RX1", size=8.35, weight="bold")
    x, y = at(closest)
    axis.add_patch(Rectangle((x - scale / 2, y - scale / 2), scale, scale,
                             facecolor=BLUE, edgecolor=WHITE, linewidth=.5, zorder=5))
    x, y = at(((RX1[0] + closest[0]) / 2, RX1[1]))
    text(axis, x, y - 8, f"{dist(RX1, closest):g} m", size=8.35,
         weight="bold", color=ORANGE_INK, align="center")
    text(axis, left, 150, "Window: 31 × 31 cells")
    text(axis, left, 162, f"Occupied: {occupancy}/{len(window)} ({100*occupancy/len(window):.1f}%)",
         size=7.75, color=NEUTRAL)
    return fig


def render(output, dpi=360):
    output.mkdir(parents=True, exist_ok=True)
    for key, draw, title in zip(
        FIGURES, (workflow, equidistant_receivers),
        ("Full RKHS–CNN inference workflow", "Geometric descriptors for equidistant receivers"),
    ):
        fig = draw()
        fig.savefig(
            output / f"{key}.pdf",
            metadata={"Title": title, "CreationDate": None, "ModDate": None},
        )
        fig.savefig(output / f"{key}.png", dpi=dpi)
        plt.close(fig)
        print(f"Wrote {key}.pdf and {key}.png")
