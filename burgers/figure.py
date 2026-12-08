"""Render the published figure directly from the evaluated fields."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .solver import HORIZON, ROLLOUT


def plot_forecast(reference, learned, coarse, rows, case, output):
    initial = reference[case, 0]
    x = (np.arange(initial.size) + 0.5) * 2 * np.pi / initial.size
    steps = [row["steps"] for row in rows]
    blue, orange, ink = "#006e80", "#b54b14", "#273644"
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6))
    fig.subplots_adjust(left=.09, right=.96, bottom=.09, top=.82, hspace=.56, wspace=.33)
    fig.suptitle("Forecasting viscous Burgers flow", x=.09, y=.97, ha="left",
                 fontsize=23, fontweight="bold", color=ink)
    fig.text(.09, .90, f"Held-out trajectory {case}   /   64 cells   /   viscosity 0.035",
             fontsize=11, color="#526572")

    profile, aggregate = axes[0]
    profile.plot(x, initial, ":", color="#9298a2", label="Initial")
    profile.plot(x, reference[case, -1], color=ink, linewidth=2.7, label="Reference")
    profile.plot(x, coarse[case, -1], "--", color=orange, label="Coarse solver")
    profile.plot(x, learned[case, -1], color=blue, linestyle="none", marker="o",
                 markersize=3.3, markevery=2, label="FNO")
    profile.set(title="Velocity after eight forecast steps", xlabel="Position x", ylabel="Velocity u")
    profile.legend(ncol=2, fontsize=8, frameon=False)
    profile.set_xticks([0, np.pi, 2*np.pi], ["0", "π", "2π"])

    methods = [("persistence", "Unchanged input", "#717781", ":"),
               ("coarse", "Coarse solver", orange, "--"),
               ("operator", "FNO", blue, "-")]
    for method, label, color, style in methods:
        aggregate.plot(steps, [100 * row[method] for row in rows], style, color=color,
                       label=label, marker="o", markersize=3.3)
    aggregate.set(title=f"Mean error across {len(reference)} test trajectories",
                  xlabel="Forecast step", ylabel="Relative L2 error (%)", yscale="log")
    aggregate.set_xticks(steps)
    aggregate.set_yticks([.5, 1, 2, 5, 10, 25, 50, 100], [".5", "1", "2", "5", "10", "25", "50", "100"])
    aggregate.legend(fontsize=8, frameon=False, loc="upper left", ncol=2)
    aggregate.grid(axis="y", alpha=.17)

    signed_error = learned[case] - reference[case]
    for ax, field, title, label in [
        (axes[1, 0], learned[case], "FNO rollout", "Velocity u"),
        (axes[1, 1], signed_error, "Signed forecast error", "FNO − reference"),
    ]:
        bound = max(float(np.abs(field).max()), 1e-9)
        image = ax.imshow(field, origin="lower", aspect="auto", interpolation="nearest",
                          extent=(0, 2*np.pi, -HORIZON/2, (ROLLOUT+.5)*HORIZON),
                          cmap="RdBu_r", vmin=-bound, vmax=bound)
        ax.set(title=title, xlabel="Position x", ylabel="Time")
        ax.set_xticks([0, np.pi, 2*np.pi], ["0", "π", "2π"])
        ax.set_yticks([0, .2, .4, .6, .8])
        fig.colorbar(image, ax=ax, pad=.025, fraction=.06, label=label)
    for ax in axes.flat:
        ax.title.set_fontweight("semibold")
        ax.title.set_fontsize(12)
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(labelsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=155, facecolor="white", bbox_inches="tight", pad_inches=.24)
    plt.close(fig)
