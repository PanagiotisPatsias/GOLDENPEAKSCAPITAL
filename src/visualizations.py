from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.optimizer import BaseloadResult

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "font.family": "sans-serif",
})

SOL = "#f59e0b"
WIND = "#3b82f6"
COMB = "#10b981"
CURT = "#ef4444"
DARK = "#1f2937"


def plot_sweep(
    results: list[BaseloadResult],
    best_idx: int,
    path: Path,
    *,
    given_idx: int | None = None,
    best_cv_idx: int | None = None,
    best_bl_idx: int | None = None,
) -> None:
    fig, ax1 = plt.subplots(figsize=(12, 6))

    fracs = [r.solar_fraction * 100 for r in results]
    bls = [r.baseload_mw for r in results]
    cvs = [r.cv_combined for r in results]
    drs = [r.delivery_ratio for r in results]

    ax1.plot(fracs, drs, color=COMB, linewidth=2.5, label="Delivery ratio")
    ax1.set_xlabel("Solar share of total capacity (%)")
    ax1.set_ylabel("Delivery ratio (1.0 = perfect baseload)", color=COMB)
    ax1.tick_params(axis="y", labelcolor=COMB)

    ax2 = ax1.twinx()
    ax2.plot(fracs, cvs, color=WIND, linewidth=1.5, linestyle=":", alpha=0.7, label="CV (lower = flatter)")
    ax2.set_ylabel("Coefficient of variation", color=WIND)
    ax2.tick_params(axis="y", labelcolor=WIND)

    # annotated key points
    points = [
        (best_idx, CURT, "Max DR", 15, -0.04),
        (best_cv_idx, WIND, "Min CV", 0, -0.06),
        (best_bl_idx, "#6b7280", "Max BL", -25, -0.04),
        (given_idx, SOL, "Given (17/83)", -30, 0.03),
    ]
    for idx, color, label, dx, dy in points:
        if idx is None:
            continue
        ax1.scatter([fracs[idx]], [drs[idx]], color=color, s=120, zorder=5, edgecolors=DARK, linewidths=0.5)
        ax1.annotate(
            f"{label}\n{fracs[idx]:.0f}%S, BL={bls[idx]:.1f} MW",
            xy=(fracs[idx], drs[idx]),
            xytext=(fracs[idx] + dx, drs[idx] + dy),
            fontsize=9,
            arrowprops=dict(arrowstyle="->", color=DARK),
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=color, alpha=0.8),
        )

    ax1.set_title("Baseload optimization: solar/wind capacity ratio", fontweight="bold")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left")

    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_profile(
    solar_mwh: np.ndarray,
    wind_mwh: np.ndarray,
    bl: float,
    path: Path,
    title_suffix: str = "",
    start_hour: int = 0,
    days: int = 14,
) -> None:
    end = min(start_hour + days * 24, len(solar_mwh), len(wind_mwh))
    sl = slice(start_hour, end)

    s = solar_mwh[sl]
    w = wind_mwh[sl]
    combined = s + w
    hours = np.arange(len(s))

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.fill_between(hours, 0, w, alpha=0.4, color=WIND, label="Wind")
    ax.fill_between(hours, w, combined, alpha=0.4, color=SOL, label="Solar")
    ax.axhline(bl, color=DARK, linewidth=2, linestyle="--", label=f"Baseload ({bl:.2f} MW)")

    ax.fill_between(
        hours, bl, np.maximum(combined, bl),
        where=combined > bl,
        alpha=0.3, color=CURT, label="Curtailed", hatch="//",
    )

    ax.set_xlabel("Hour")
    ax.set_ylabel("Production (MWh)")
    ax.set_title(f"Generation profile with baseload target{title_suffix}", fontweight="bold")
    ax.legend(loc="upper right")
    ax.set_xlim(0, len(hours))
    ax.set_ylim(0, None)

    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_seasonal(patterns: list, path: Path) -> None:
    seasons = [p.season for p in patterns]
    s_cf = [p.solar_cf * 100 for p in patterns]
    w_cf = [p.wind_cf * 100 for p in patterns]
    c_cf = [p.combined_cf * 100 for p in patterns]

    x = np.arange(len(seasons))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width, s_cf, width, label="Solar CF%", color=SOL, alpha=0.8)
    ax.bar(x, w_cf, width, label="Wind CF%", color=WIND, alpha=0.8)
    ax.bar(x + width, c_cf, width, label="Combined CF%", color=COMB, alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(seasons)
    ax.set_ylabel("Capacity factor (%)")
    ax.set_title("Seasonal capacity factors — solar/wind complementarity", fontweight="bold")
    ax.legend()

    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_sensitivity(data: list[dict], path: Path) -> None:
    pcts = [d["max_curtailment_pct"] for d in data]
    bls = [d["baseload_mw"] for d in data]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(pcts, bls, color=COMB, linewidth=2.5, marker="o", markersize=8)

    idx_10 = next(i for i, p in enumerate(pcts) if p == 10.0)
    ax.scatter([pcts[idx_10]], [bls[idx_10]], color=CURT, s=120, zorder=5)
    ax.annotate(
        f"{bls[idx_10]:.2f} MW @ 10%",
        xy=(pcts[idx_10], bls[idx_10]),
        xytext=(pcts[idx_10] + 2, bls[idx_10] * 1.05),
        fontsize=10,
        arrowprops=dict(arrowstyle="->", color=DARK),
    )

    ax.set_xlabel("Maximum allowed curtailment (%)")
    ax.set_ylabel("Baseload level (MW)")
    ax.set_title("Sensitivity: baseload vs curtailment tolerance", fontweight="bold")

    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_stability(yearly: list, ci_lo: float, ci_hi: float, path: Path) -> None:
    years = [r.year for r in yearly]
    bls = [r.baseload_mw for r in yearly]
    mean_bl = np.mean(bls)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(years, bls, color=COMB, alpha=0.8, width=0.6)
    ax.axhline(mean_bl, color=DARK, linestyle="--", linewidth=1.5,
               label=f"Mean: {mean_bl:.2f} MW")
    ax.axhspan(ci_lo, ci_hi, alpha=0.15, color=COMB,
               label=f"95% CI: [{ci_lo:.2f}, {ci_hi:.2f}]")

    ax.set_xlabel("Wind data year")
    ax.set_ylabel("Baseload level (MW)")
    ax.set_title("Year-over-year baseload stability", fontweight="bold")
    ax.legend()
    ax.set_xticks(years)

    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_duration_curve(combined: np.ndarray, bl: float, path: Path) -> None:
    sorted_gen = np.sort(combined)[::-1]
    pct = np.linspace(0, 100, len(sorted_gen))

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.fill_between(pct, sorted_gen, alpha=0.3, color=COMB)
    ax.plot(pct, sorted_gen, color=COMB, linewidth=2, label="Combined output")
    ax.axhline(bl, color=DARK, linewidth=2, linestyle="--",
               label=f"Baseload: {bl:.2f} MW")

    above_pct = np.sum(combined >= bl) / len(combined) * 100
    ax.axvline(above_pct, color=CURT, linestyle=":", alpha=0.5)
    ax.annotate(
        f"{above_pct:.1f}% of hours >= baseload",
        xy=(above_pct, bl), xytext=(above_pct + 5, bl * 1.3),
        fontsize=10, arrowprops=dict(arrowstyle="->", color=DARK),
    )

    ax.set_xlabel("% of hours (sorted descending)")
    ax.set_ylabel("Output (MWh/h)")
    ax.set_title("Generation duration curve", fontweight="bold")
    ax.legend()

    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_scatter(
    solar_per_mw: np.ndarray,
    wind_per_mw: np.ndarray,
    corr_r: float,
    corr_p: float,
    path: Path,
) -> None:
    """hourly solar vs wind capacity factor — visualizes complementarity."""
    n = min(len(solar_per_mw), len(wind_per_mw))
    # downsample for readability
    idx = np.random.default_rng(42).choice(n, size=min(3000, n), replace=False)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(
        solar_per_mw[idx] * 100, wind_per_mw[idx] * 100,
        alpha=0.15, s=8, color=COMB,
    )

    ax.set_xlabel("Solar capacity factor (%)")
    ax.set_ylabel("Wind capacity factor (%)")
    ax.set_title("Hourly solar vs wind output — complementarity", fontweight="bold")

    ax.text(
        0.95, 0.95,
        f"Pearson r = {corr_r:.3f}\np = {corr_p:.2e}",
        transform=ax.transAxes, ha="right", va="top",
        fontsize=11, bbox=dict(boxstyle="round", fc="white", ec=DARK, alpha=0.8),
    )

    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_monthly_heatmap(
    solar_per_mw: np.ndarray,
    wind_per_mw: np.ndarray,
    timestamps: pd.DatetimeIndex,
    solar_mw: float,
    wind_mw: float,
    bl: float,
    path: Path,
) -> None:
    """monthly x hour-of-day average production vs baseload."""
    n = min(len(solar_per_mw), len(wind_per_mw), len(timestamps))
    combined = solar_mw * solar_per_mw[:n] + wind_mw * wind_per_mw[:n]

    df = pd.DataFrame({
        "month": timestamps[:n].month,
        "hour": timestamps[:n].hour,
        "output": combined,
    })

    pivot = df.pivot_table(values="output", index="hour", columns="month", aggfunc="mean")

    fig, ax = plt.subplots(figsize=(12, 8))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlGnBu", origin="lower")

    ax.set_xticks(range(12))
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_yticks(range(0, 24, 3))
    ax.set_yticklabels([f"{h}:00" for h in range(0, 24, 3)])
    ax.set_xlabel("Month")
    ax.set_ylabel("Hour of day")
    ax.set_title(f"Average combined output (MW) — baseload target: {bl:.2f} MW", fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Mean output (MWh/h)")

    # overlay contour at baseload level
    ax.contour(pivot.values, levels=[bl], colors=[CURT], linewidths=2, linestyles="--")

    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
