"""Regenerate the README curves from the point means reported in Fig. 5."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

ASSETS = Path(__file__).resolve().parents[1] / "assets"
LEVELS = (-6, -3, 0, 3, 6)
# Hollow markers let coincident series remain visible.
STYLES = {
    "ACPD (ours)": ("#17663E", "o", "-", 9),
    "T-BiLSTM": ("#7B4AA4", "s", (0, (4, 4)), 12),
    "LU-Net": ("#125FB5", "D", "--", 12),
    "Wavelet threshold": ("#966006", "v", (0, (6, 2, 1, 2)), 10),
    "SS-hybrid": ("#CA4718", "^", "-.", 13),
    "Adaptive filter": ("#465B73", "x", ":", 8),
}


def main() -> None:
    with (ASSETS / "fig_dsnr_curve.csv").open(encoding="utf-8-sig", newline="") as src:
        points = {}
        for row in csv.DictReader(src):
            key = row["noise_family"], row["method"], int(row["input_snr_db"])
            points[key] = float(row["delta_snr_db_mean"])

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(13, 7.6))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.29, top=0.91, wspace=0.10)
    ink = "#152D47"
    for ax, family in zip(axes, ("AWGN", "APGN"), strict=True):
        ax.set_title(family, fontsize=22, weight="bold", color=ink, pad=10)
        ax.set_xticks(LEVELS)
        ax.set_yticks(range(-4, 13, 2))
        ax.set(xlim=(-6.6, 6.6), ylim=(-4, 12))
        ax.tick_params(colors=ink, length=0, labelsize=16, pad=8)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#DCE4EB", linewidth=1)
        ax.axhline(0, color="#8A9BAB", linewidth=1.6)
        for method, (color, marker, style, size) in STYLES.items():
            values = [points[family, method, level] for level in LEVELS]
            primary = method == "ACPD (ours)"
            ax.plot(
                LEVELS, values, label=method, color=color, linestyle=style,
                marker=marker, markersize=size, markeredgewidth=2,
                markerfacecolor=color if primary else "none",
                linewidth=3.6 if primary else 2.3, zorder=4 if primary else 3,
            )

    axes[0].set_ylabel("Mean ΔSNR (dB)", fontsize=18, color=ink, labelpad=9)
    fig.supxlabel("Input SNR (dB)", fontsize=18, color=ink, y=0.18)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncols=3, frameon=False,
        fontsize=16, labelcolor=ink, handlelength=3, labelspacing=0.8,
    )
    fig.savefig(ASSETS / "dsnr_curve.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
