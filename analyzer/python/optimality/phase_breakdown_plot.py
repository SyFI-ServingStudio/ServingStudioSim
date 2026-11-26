"""Render the `phase-breakdown` subject: windowed GPU·s by iteration class.

The Rust subject emits, per pool, `real = idle + Σ_class busy`, and per class
`busy = imbalance + Σ kernel groups` (balanced time attributed to leaves), plus
the same balanced time split by leaf phase (prefill / decode / shared). One
figure, five panels, one stacked bar per (deployment, pool):

1. the pool's window: idle | prefill-class busy | decode-class busy | mixed busy;
2.-4. the prefill / decode / mixed classes: imbalance | kernel groups;
5. mixed iterations by leaf phase: imbalance | prefill leaves | decode leaves |
   shared leaves (not pro-rated).

`draw_breakdown` takes several deployments, so the cross-deployment compare
script (`phase_compare.py`) draws the same figure from several payloads.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path

from common.layout import load_payload, plot_output_path, resolve_artifact
from common.style import plt, save_plot
from matplotlib.patches import Patch

from optimality.optimality_plot import KERNEL_PALETTE, LADDER_SPECIAL_COLOR

PAYLOAD = "phase_breakdown.json"
CLASSES = ("prefill", "decode", "mixed")
CLASS_COLOR = {"prefill": "#F2B880", "decode": "#9DB9D6", "mixed": "#C3B3D9", "empty": "#E3E6EA"}
LEAF_PHASE_COLOR = {"prefill": "#E09A5A", "decode": "#6F8FB3", "shared": "#78A083"}
#: Kernel groups drawn individually; the rest fold into `other`.
TOP_GROUPS = 14


def render(log_dir: Path) -> list[Callable[[], Path]]:
    if not resolve_artifact(log_dir, PAYLOAD).is_file():
        return []
    payload = load_payload(log_dir, PAYLOAD)
    if not payload.get("meta", {}).get("available", False) or not payload.get("pools"):
        print(f"[phase-breakdown] nothing to render: {payload.get('meta', {}).get('reason')}")
        return []
    deployments = [(log_dir.name or "run", payload)]
    return [
        partial(draw_breakdown, deployments, plot_output_path(log_dir, "phase_breakdown.png")),
        partial(
            draw_breakdown,
            deployments,
            plot_output_path(log_dir, "phase_breakdown_per_1m_output.png"),
            per_million_output=True,
        ),
    ]


def bars(deployments: list[tuple[str, dict]]) -> list[tuple[str, dict, float]]:
    """One `(label, pool_scope, scale)` per (deployment, pool); scale converts GPU·s
    to GPU·s per 1M output tokens of that deployment (or NaN when unknown)."""
    rows = []
    for label, payload in deployments:
        output_tokens = (payload.get("tokens") or {}).get("output_tokens") or 0.0
        scale = 1e6 / output_tokens if output_tokens > 0 else float("nan")
        pools = payload.get("pools", [])
        for pool in pools:
            name = label if len(pools) == 1 else f"{label}\n{pool['pool_tag']}"
            rows.append((name, pool, scale))
    return rows


def group_order(deployments: list[tuple[str, dict]]) -> list[str]:
    totals: dict[str, float] = {}
    for _, payload in deployments:
        for class_entry in payload.get("cluster", {}).get("classes", {}).values():
            for group, value in class_entry.get("kernel_groups_gpu_s", {}).items():
                totals[group] = totals.get(group, 0.0) + value
    ordered = sorted(totals, key=lambda group: -totals[group])
    return ordered[:TOP_GROUPS] + (["other"] if len(ordered) > TOP_GROUPS else [])


def _grouped(class_entry: dict, groups: list[str]) -> dict[str, float]:
    values = {group: 0.0 for group in groups}
    for group, value in class_entry.get("kernel_groups_gpu_s", {}).items():
        key = group if group in values else "other"
        values[key] = values.get(key, 0.0) + value
    return values


def _legend(ax, entries: list[tuple[str, str]]) -> None:
    handles = [Patch(facecolor=color) for _, color in entries]
    # Framed: the legend sits over the bars, and a patch on a bar of its own
    # color would vanish.
    ax.legend(
        handles,
        [name for name, _ in entries],
        loc="upper left",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=9,
    )


def draw_breakdown(
    deployments: list[tuple[str, dict]],
    out: Path,
    *,
    per_million_output: bool = False,
    title: str | None = None,
) -> Path:
    rows = bars(deployments)
    groups = group_order(deployments)
    group_color = {group: KERNEL_PALETTE[i % len(KERNEL_PALETTE)] for i, group in enumerate(groups)}
    group_color["other"] = "#C9CED6"
    width = max(14.0, 2.4 * 5 * max(1, len(rows)) / 3)
    fig, axes = plt.subplots(1, 5, figsize=(width, 8.5), sharey=False)
    x = list(range(len(rows)))
    labels = [row[0] for row in rows]
    unit = "GPU·s per 1M output tokens" if per_million_output else "GPU·s in window"

    def scaled(value: float, scale: float) -> float:
        return value * scale if per_million_output else value

    # Panel 1: the window by class.
    ax = axes[0]
    for index, (_, pool, scale) in enumerate(rows):
        bottom = 0.0
        stack = [("idle", pool["idle_gpu_s"], LADDER_SPECIAL_COLOR["idle"])]
        stack += [
            (name, pool["classes"][name]["busy_gpu_s"], CLASS_COLOR[name])
            for name in ("prefill", "decode", "mixed", "empty")
        ]
        for name, value, color in stack:
            height = scaled(value, scale)
            ax.bar(index, height, bottom=bottom, color=color, edgecolor="white", linewidth=0.5)
            bottom += height
    ax.set_title("window: idle + busy by class", fontsize=11)
    _legend(
        ax,
        [("idle", LADDER_SPECIAL_COLOR["idle"])]
        + [(n, CLASS_COLOR[n]) for n in ("prefill", "decode", "mixed", "empty")],
    )

    # Panels 2-4: one class each — imbalance + kernel groups.
    for ax, class_name in zip(axes[1:4], CLASSES):
        for index, (_, pool, scale) in enumerate(rows):
            class_entry = pool["classes"][class_name]
            bottom = 0.0
            stack = [
                ("imbalance", class_entry["imbalance_gpu_s"], LADDER_SPECIAL_COLOR["imbalance"])
            ]
            grouped = _grouped(class_entry, groups)
            stack += [(group, grouped.get(group, 0.0), group_color[group]) for group in groups]
            stack.append(("unfolded", class_entry.get("unfolded_gpu_s", 0.0), "#000000"))
            for name, value, color in stack:
                height = scaled(value, scale)
                if height <= 0:
                    continue
                ax.bar(index, height, bottom=bottom, color=color)
                bottom += height
        ax.set_title(f"{class_name} iterations", fontsize=11)

    # Panel 5: mixed iterations by leaf phase.
    ax = axes[4]
    for index, (_, pool, scale) in enumerate(rows):
        class_entry = pool["classes"]["mixed"]
        bottom = 0.0
        stack = [("imbalance", class_entry["imbalance_gpu_s"], LADDER_SPECIAL_COLOR["imbalance"])]
        stack += [
            (f"{phase} leaves", class_entry["leaf_phase_gpu_s"][phase], LEAF_PHASE_COLOR[phase])
            for phase in ("prefill", "decode", "shared")
        ]
        for name, value, color in stack:
            height = scaled(value, scale)
            ax.bar(index, height, bottom=bottom, color=color)
            bottom += height
    ax.set_title("mixed: by leaf phase", fontsize=11)
    _legend(
        ax,
        [("imbalance", LADDER_SPECIAL_COLOR["imbalance"])]
        + [(f"{p} leaves", LEAF_PHASE_COLOR[p]) for p in ("prefill", "decode", "shared")],
    )

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
        ax.grid(True, axis="y")
    axes[0].set_ylabel(unit)
    # One kernel-group legend for panels 2-4, below the figure.
    handles = [Patch(facecolor=LADDER_SPECIAL_COLOR["imbalance"])]
    names = ["imbalance"] + groups
    handles += [Patch(facecolor=group_color[group]) for group in groups]
    fig.legend(
        handles, names, loc="lower center", ncol=min(6, len(names)), frameon=False, fontsize=9
    )
    window = deployments[0][1].get("meta", {}).get("window_ms", [0, 0])
    fig.suptitle(
        title
        or f"Phase breakdown, window {window[0] / 60000:.0f}-{window[1] / 60000:.0f} min ({unit})",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.14, 1, 0.95))
    out.parent.mkdir(parents=True, exist_ok=True)
    save_plot(fig, out, tight=False)
    return out
