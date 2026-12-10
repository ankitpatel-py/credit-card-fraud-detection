import pandas as pd
import numpy as np

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.colors import (
    BoundaryNorm,
    ListedColormap
)

from src.config import REPORT_DIR


SCENARIO_ORDER = [
    "stable_baseline",
    "natural_sampling",
    "amount_drift",
    "velocity_drift",
    "authentication_drift",
    "security_drift",
    "prediction_drift",
    "combined_drift"
]


def get_latest_run():

    base = REPORT_DIR / "monitoring"

    if not base.exists():

        raise FileNotFoundError(
            "Run monitoring simulations first"
        )

    runs = sorted(

        path

        for path in base.iterdir()

        if path.is_dir()

        and (
            path / "feature_drift_results.csv"
        ).is_file()

        and (
            path / "simulation_summary.csv"
        ).is_file()

        and (
            path / "simulation_reports.json"
        ).is_file()
    )

    if not runs:

        raise FileNotFoundError(
            "No completed simulation reports found"
        )

    return runs[-1]


# ==========================================
# FEATURE DRIFT HEATMAP
# ==========================================

def plot_feature_heatmap(df, output_dir):

    matrix = df.pivot(

        index="feature",

        columns="scenario",

        values="psi"
    )

    matrix = matrix.reindex(
        columns=SCENARIO_ORDER
    )

    matrix = matrix.reindex(

        matrix.max(axis=1)

        .sort_values(ascending=False)

        .index
    )

    cmap = ListedColormap([
        "#BBF7D0",
        "#FDE68A",
        "#FCA5A5"
    ])

    upper_bound = max(
        1,
        matrix.max().max() + 1
    )

    norm = BoundaryNorm(

        [0, 0.10, 0.25, upper_bound],

        cmap.N
    )

    fig, ax = plt.subplots(
        figsize=(16, 13)
    )

    image = ax.imshow(

        matrix.to_numpy(),

        aspect="auto",

        cmap=cmap,

        norm=norm
    )

    ax.set_xticks(
        range(len(matrix.columns))
    )

    ax.set_xticklabels(

        matrix.columns,

        rotation=40,

        ha="right"
    )

    ax.set_yticks(
        range(len(matrix.index))
    )

    ax.set_yticklabels(
        matrix.index
    )

    # Display actual PSI inside each cell.

    for i in range(len(matrix.index)):

        for j in range(len(matrix.columns)):

            value = matrix.iloc[i, j]

            ax.text(

                j,

                i,

                f"{value:.3f}",

                ha="center",

                va="center",

                fontsize=8,

                color="black"
            )

    colorbar = fig.colorbar(

        image,

        ax=ax,

        boundaries=[
            0,
            0.10,
            0.25,
            upper_bound
        ],

        ticks=[
            0.05,
            0.175,
            (0.25 + upper_bound) / 2
        ],

        spacing="uniform"
    )

    colorbar.set_ticklabels([
        "Stable",
        "Moderate",
        "Significant"
    ])

    ax.set_title(

        "Controlled Drift Simulation — Feature PSI",

        fontsize=16,

        pad=20
    )

    ax.set_xlabel("Simulation Scenario")

    ax.set_ylabel("Monitored Distribution")

    fig.tight_layout()

    output = (
        output_dir / "drift_simulation_heatmap.png"
    )

    fig.savefig(

        output,

        dpi=200,

        bbox_inches="tight"
    )

    plt.close(fig)

    print("PASS: Heatmap saved")
    print(output)


# ==========================================
# PREDICTION SCORE PSI
# ==========================================

def plot_score_drift(summary, output_dir):

    df = summary.sort_values(
        "score_psi",
        ascending=True
    )

    colors = [

        "#DC2626"

        if psi >= 0.25

        else "#EAB308"

        if psi >= 0.10

        else "#16A34A"

        for psi in df["score_psi"]
    ]

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    bars = ax.barh(

        df["scenario"],

        df["score_psi"],

        color=colors
    )

    ax.axvline(

        0.10,

        linestyle="--",

        color="#CA8A04",

        label="Moderate threshold"
    )

    ax.axvline(

        0.25,

        linestyle="--",

        color="#DC2626",

        label="Significant threshold"
    )

    ax.bar_label(

        bars,

        fmt="%.4f",

        padding=4
    )

    ax.set_xlim(

        0,

        max(
            0.35,
            df["score_psi"].max() * 1.2
        )
    )

    ax.set_title(
        "Prediction Score Drift by Scenario"
    )

    ax.set_xlabel("Population Stability Index")

    ax.legend()

    ax.grid(
        axis="x",
        alpha=0.2
    )

    fig.tight_layout()

    output = (
        output_dir / "prediction_score_drift.png"
    )

    fig.savefig(

        output,

        dpi=200,

        bbox_inches="tight"
    )

    plt.close(fig)

    print("PASS: Score drift chart saved")
    print(output)


# ==========================================
# ALERT RATE CHANGE
# ==========================================

def plot_alert_rate_change(summary, output_dir):

    df = summary.sort_values(

        "alert_rate_change_pp",

        ascending=True
    )

    colors = [

        "#DC2626" if value >= 0 else "#2563EB"

        for value in df["alert_rate_change_pp"]
    ]

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    bars = ax.barh(

        df["scenario"],

        df["alert_rate_change_pp"],

        color=colors
    )

    ax.axvline(

        0,

        color="black",

        linewidth=1
    )

    ax.bar_label(

        bars,

        fmt="%+.2f pp",

        padding=4
    )

    ax.margins(x=0.2)

    ax.set_title(
        "Alert Rate Change by Scenario"
    )

    ax.set_xlabel(
        "Alert Rate Change (Percentage Points)"
    )

    ax.grid(
        axis="x",
        alpha=0.2
    )

    fig.tight_layout()

    output = (
        output_dir / "alert_rate_change.png"
    )

    fig.savefig(

        output,

        dpi=200,

        bbox_inches="tight"
    )

    plt.close(fig)

    print("PASS: Alert rate chart saved")
    print(output)


# ==========================================
# MAIN
# ==========================================

def main():

    latest = get_latest_run()

    print("\nGENERATING SIMULATION VISUALIZATIONS")
    print("=" * 65)

    print("Report directory:", latest)

    features = pd.read_csv(

        latest / "feature_drift_results.csv"
    )

    summary = pd.read_csv(

        latest / "simulation_summary.csv"
    )

    assert len(summary) == 8

    assert len(features) == 192

    assert set(summary["scenario"]) == set(
        SCENARIO_ORDER
    )

    assert set(features["scenario"]) == set(
        SCENARIO_ORDER
    )

    assert not features.duplicated(
        subset=["feature", "scenario"]
    ).any()

    assert np.isfinite(features["psi"]).all()

    assert (features["psi"] >= 0).all()

    plot_feature_heatmap(
        features,
        latest
    )

    plot_score_drift(
        summary,
        latest
    )

    plot_alert_rate_change(
        summary,
        latest
    )

    print("\n" + "=" * 65)

    print("ALL 3 SIMULATION VISUALIZATIONS GENERATED")

    print("=" * 65)


if __name__ == "__main__":
    main()
