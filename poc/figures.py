"""Charts of this proof of concept, drawn from results/*.json. No measured number is typed here."""

from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, NullFormatter

from .results import ResultReader

FigureBuilder = Callable[[ResultReader], Figure]

NAVY, ORANGE, TEAL, GOLD, GREY, PURPLE = (
    "#0F3F7D",
    "#E8743B",
    "#1B9E8A",
    "#D9A400",
    "#8A94A0",
    "#7B5EA7",
)
INK, MUTED, GRID, AXIS = "#191919", "#5F6B7A", "#E6E9ED", "#C2C8D0"
COLORS = {
    "Softmax MHA": NAVY,
    "GQA": PURPLE,
    "MLA": TEAL,
    "Linear attention": GOLD,
    "Gated DeltaNet": ORANGE,
    "3:1 Hybrid": "#C2417A",
    "linear": GOLD,
    "gated_linear": GREY,
    "delta": TEAL,
    "gated_delta": ORANGE,
}
RULE_LABEL = {
    "linear": "Linear",
    "gated_linear": "Gated linear",
    "delta": "Delta rule",
    "gated_delta": "Gated delta",
}
INSTALLED = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update(
    {
        "font.family": [
            f for f in ("Inter", "Arial", "Helvetica Neue", "DejaVu Sans") if f in INSTALLED
        ],
        "font.size": 11,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "lines.linewidth": 2.2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
    }
)


def draw_all(
    results: ResultReader, folder: Path, figures: Mapping[str, FigureBuilder] | None = None
) -> Iterator[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    for name, draw in (FIGURES if figures is None else figures).items():
        figure = draw(results)
        path = folder / f"{name}.png"
        figure.savefig(path, dpi=170, facecolor="white")
        plt.close(figure)
        yield path


def _titled(fig: Figure, title: str, note: str, top: float = 0.84) -> Figure:
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.text(0.015, 0.975, title, fontsize=14.5, weight="bold", va="top", color=INK)
    fig.text(0.015, 0.905, note, fontsize=10.5, color=MUTED, va="top")
    return fig


def _plain_log_axis(ax: "plt.Axes", ticks: list[int]) -> None:
    ax.set_xscale("log")
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())


def _fmt_bytes(value: float) -> str:
    for unit, size in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if value >= size:
            return f"{value / size:g} {unit}"
    return f"{value:g} B"


def by_hand_reads(results: ResultReader) -> Figure:
    """Six tokens: what each memory reads back when asked for A, B and C."""
    d = results.load("01_by_hand")
    final = d["final_reads"]
    names = list(final)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), gridspec_kw={"width_ratios": [1, 1.25]})

    steps = d["tokens"]
    ax = axes[0]
    xs = [s["step"] for s in steps]
    ax.step(xs, [s["cache_entries"] for s in steps], where="mid", color=NAVY,
            label="Softmax KV cache: stored writes")
    ax.plot(
        xs, [4] * len(xs), color=ORANGE, marker="o",
        label="Linear / delta state: 2 x 2 numbers",
            )
    ax.set_xticks(xs, [f"{s['step']}\n{s['token']}" for s in steps])
    ax.set_ylim(0, 5.6)
    ax.set_ylabel("Stored writes, or numbers in the state")
    ax.set_xlabel("Step and token")
    ax.set_title("Memory after each token", fontsize=12, loc="left")
    ax.legend(loc="upper left", fontsize=9.5)

    ax = axes[1]
    kinds = ("latest_value", "softmax_read", "linear_read", "delta_read")
    labels = ("Latest value", "Softmax read", "Linear read", "Delta-rule read")
    colors = (GREY, NAVY, GOLD, ORANGE)
    width = 0.2
    base = np.arange(len(names))
    for j, (kind, label, color) in enumerate(zip(kinds, labels, colors, strict=True)):
        vals = []
        for n in names:
            a = np.array(final[n][kind])
            b = np.array(final[n]["latest_value"])
            vals.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))))
        bars = ax.bar(base + (j - 1.5) * width, vals, width, color=color, label=label)
        for bar, v in zip(bars, vals, strict=True):
            ax.text(bar.get_x() + width / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8.5,
                    color=INK)
    ax.set_xticks(base, [f"Read {n}" for n in names])
    ax.set_ylim(0, 1.3)
    ax.set_ylabel("Cosine similarity to the latest value")
    ax.set_title("Reading each key after all six tokens", fontsize=12, loc="left")
    ax.legend(loc="upper right", fontsize=9, ncol=2)
    return _titled(
        fig,
        "Six tokens by hand: a growing cache against a fixed-size state",
        "A is written twice (A=3, then A=7). Softmax keeps both writes; "
        "the delta rule replaces the old value of A.",
    )


def kv_memory(results: ResultReader) -> Figure:
    d = results.load("02_kv_memory")
    rows = d["analytical"]
    lengths = [r["length"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    ax = axes[0]
    for m in ("Softmax MHA", "GQA", "MLA", "3:1 Hybrid", "Gated DeltaNet"):
        ax.plot(lengths, [r[m] for r in rows], marker="o", color=COLORS[m], label=m)
    _plain_log_axis(ax, lengths)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _fmt_bytes(v)))
    ax.set_xlabel("Context length (tokens)")
    ax.set_ylabel("Decode memory for one sequence (FP16)")
    ax.set_title("32-layer model, width 4096", fontsize=12, loc="left")
    ax.legend(fontsize=9.5, loc="upper left")

    ax = axes[1]
    measured = d["poc_measured"]
    formula = {r["length"]: r for r in d["poc_formula"]}
    models = ("Softmax MHA", "GQA", "MLA", "3:1 Hybrid", "Gated DeltaNet")
    width = 0.16
    base = np.arange(len(measured))
    for j, m in enumerate(models):
        vals = [r[m] for r in measured]
        ax.bar(base + (j - 2) * width, vals, width, color=COLORS[m], label=m)
        for r in measured:
            assert formula[r["length"]][m] == r[m], (m, r["length"])
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _fmt_bytes(v)))
    ax.set_xticks(base, [f"{r['length']:,}" for r in measured])
    ax.set_xlabel("Context length (tokens)")
    ax.set_ylabel("Measured cache bytes (FP32)")
    ax.set_title("Our small 4-layer models: measured = formula", fontsize=12, loc="left")
    ax.legend(fontsize=9, loc="upper left", ncol=2)
    return _titled(
        fig,
        "Decode memory: KV caches grow with length, recurrent states stay flat",
        "Left: memory formulas for a model shaped like a small open LLM. "
        "Right: real tensors allocated by our code.",
    )


def decode_latency(results: ResultReader) -> Figure:
    d = results.load("03_decode_latency")
    runs = d["runs"]
    lengths = sorted({r["length"] for r in runs})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    panels = (
        ("ms_per_token", "Milliseconds per generated token"),
        ("cache_bytes", "Decode cache bytes (FP32)"),
    )
    for ax, (key, ylabel) in zip(axes, panels, strict=True):
        for m in ("Softmax MHA", "GQA", "MLA", "3:1 Hybrid", "Gated DeltaNet"):
            ys = [
                next(r[key] for r in runs if r["model"] == m and r["length"] == n) for n in lengths
            ]
            ax.plot(lengths, ys, marker="o", color=COLORS[m], label=m)
        _plain_log_axis(ax, lengths)
        ax.set_xlabel("Context length (tokens)")
        ax.set_ylabel(ylabel)
    axes[1].set_yscale("log")
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: _fmt_bytes(v)))
    axes[0].set_ylim(bottom=0)
    axes[0].legend(fontsize=9.5, loc="upper left")
    dev = d["setup"]["device"]
    return _titled(
        fig,
        "Decode speed and cache size as the context grows",
        f"8-layer models, width 256, batch 1, on {dev}. "
        "Left: time per new token. Right: memory held while decoding.",
    )


def associative_recall(results: ResultReader) -> Figure:
    d = results.load("04_associative_recall")
    runs = d["runs"]
    pairs = d["setup"]["pairs"]
    fig, ax = plt.subplots(figsize=(10, 5.8))
    for m in ("Softmax MHA", "Linear attention", "Gated DeltaNet", "3:1 Hybrid"):
        ys = [
            float(np.mean([r["accuracy"] for r in runs if r["model"] == m and r["pairs"] == p]))
            for p in pairs
        ]
        style = "--" if m == "3:1 Hybrid" else "-"
        ax.plot(pairs, ys, marker="o", color=COLORS[m], label=m, linestyle=style)
    chance = d["setup"]["chance_accuracy"]
    ax.axhline(chance, color=GREY, linewidth=1, linestyle=":")
    ax.text(pairs[0], chance + 0.02, "guessing", color=MUTED, fontsize=9)
    state = d["setup"]["d_state"]
    ax.axvline(state, color=AXIS, linewidth=1)
    ax.text(state + 0.2, 0.5, f"pairs = state size ({state})", color=MUTED, fontsize=9,
            rotation=90, va="center")
    ax.set_xticks(pairs)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Key-value pairs to remember")
    ax.set_ylabel("Recall accuracy")
    ax.legend(fontsize=9.5, loc="center left")
    steps = d["setup"]["steps"]
    return _titled(
        fig,
        "Associative recall: exact lookup against a fixed-size memory",
        f"2-layer models, state size {state} per head, {steps} steps. "
        "With 2 layers the 3:1 hybrid holds only Gated DeltaNet layers.",
        top=0.86,
    )


def state_capacity(results: ResultReader) -> Figure:
    d = results.load("05_state_capacity")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    ax = axes[0]
    rows = [r for r in d["capacity"] if r["d_state"] == 16]
    loads = [r["pairs"] for r in rows]
    for rule in ("linear", "gated_linear", "delta", "gated_delta"):
        ax.plot(loads, [r[rule] for r in rows], marker="o", color=COLORS[rule],
                label=RULE_LABEL[rule], linestyle="--" if rule.startswith("gated") else "-")
    _plain_log_axis(ax, loads)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Pairs written into the state")
    ax.set_ylabel("Mean cosine similarity to the stored value")
    ax.set_title("State size 16: recall fades as more pairs are written", fontsize=12, loc="left")
    ax.legend(fontsize=9.5, loc="lower left")

    ax = axes[1]
    rules = ("linear", "gated_linear", "delta", "gated_delta")
    width = 0.36
    base = np.arange(len(rules))
    bars_spec = (
        ("cosine_to_latest", "Similarity to the newest value", NAVY),
        ("cosine_to_first", "Similarity to the first value", GREY),
    )
    for j, (key, label, color) in enumerate(bars_spec):
        vals = [d["overwrites"][r][key] for r in rules]
        bars = ax.bar(base + (j - 0.5) * width, vals, width, color=color, label=label)
        for bar, v in zip(bars, vals, strict=True):
            ax.text(bar.get_x() + width / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_xticks(base, [RULE_LABEL[r] for r in rules])
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Cosine similarity")
    ax.set_title("One key written 3 times: which value comes back?", fontsize=12, loc="left")
    ax.legend(fontsize=9.5, loc="upper left")
    return _titled(
        fig,
        "Inside a fixed state: capacity limits and overwriting",
        "Random unit keys and values written straight into the recurrence, with no training.",
    )


def collisions(results: ResultReader) -> Figure:
    d = results.load("05_state_capacity")
    rows = d["collisions"]
    fig, ax = plt.subplots(figsize=(9, 5.6))
    xs = [r["collision"] for r in rows]
    for rule in ("linear", "gated_linear", "delta", "gated_delta"):
        ax.plot(xs, [r[rule] for r in rows], marker="o", color=COLORS[rule], label=RULE_LABEL[rule],
                linestyle="--" if rule.startswith("gated") else "-")
    ax.set_xticks(xs, [f"{x:.2f}" for x in xs])
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("How much each key is mixed with one shared direction")
    ax.set_ylabel("Mean cosine similarity to the stored value")
    ax.legend(fontsize=9.5, loc="lower left")
    return _titled(
        fig,
        "Similar keys interfere inside a fixed state",
        "16 pairs in a state of size 16. As keys overlap more, "
        "every rule reads back a blurrier value.",
        top=0.86,
    )


def long_context_lm(results: ResultReader) -> Figure:
    d = results.load("06_long_context_lm")
    runs = d["runs"]
    models = [r["model"] for r in runs]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.6))
    panels: tuple[tuple[str, str, str | None], ...] = (
        ("accuracy", "Copy accuracy", "{:.3f}"),
        ("decode_ms_per_token_at_context", "Decode ms per token (4,096 context)", "{:.2f}"),
        ("memory_bytes_at_1m_fp16", "Decode memory at 1M tokens (FP16)", None),
    )
    for ax, (key, title, fmt) in zip(axes, panels, strict=True):
        vals = [r[key] for r in runs]
        bars = ax.bar(range(len(models)), vals, 0.62, color=[COLORS[m] for m in models])
        for bar, v in zip(bars, vals, strict=True):
            label = fmt.format(v) if fmt else _fmt_bytes(v)
            ax.text(bar.get_x() + bar.get_width() / 2, v, label, ha="center", va="bottom",
                    fontsize=9)
        ax.set_xticks(range(len(models)), [m.replace(" ", "\n", 1) for m in models], fontsize=9)
        ax.set_title(title, fontsize=11.5, loc="left")
        if key == "memory_bytes_at_1m_fp16":
            ax.set_yscale("log")
            ax.set_ylim(1e3, 1e10)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _fmt_bytes(v)))
        elif key == "accuracy":
            ax.set_ylim(0, 1.15)
        else:
            ax.set_ylim(0, max(vals) * 1.25)
    return _titled(
        fig,
        "Copy task: quality, decode speed and long-context memory side by side",
        "Each model repeats 32 random symbols after a separator. 4 layers, 600 steps.",
    )


FIGURES: dict[str, FigureBuilder] = {
    "by_hand_reads": by_hand_reads,
    "kv_memory": kv_memory,
    "decode_latency": decode_latency,
    "associative_recall": associative_recall,
    "state_capacity": state_capacity,
    "collisions": collisions,
    "long_context_lm": long_context_lm,
}
