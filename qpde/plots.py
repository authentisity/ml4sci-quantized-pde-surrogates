"""Figures and results/summary.md from results/*.json. Run from the repository root: python -m qpde.plots"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Figures are drawn at the width they print at in the paper, so text prints at 6.5-7.5 pt.
plt.rcParams.update(
    {
        "font.size": 7,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "lines.linewidth": 1.2,
        "lines.markersize": 3,
        "axes.linewidth": 0.6,
        "legend.handlelength": 1.5,
    }
)
LABELS = {"W4_only": "W4", "A4_only": "A4"}

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"

SEEDS = (0, 1, 2)
SECONDS_PER_STEP = 0.8
BUBBLE_THRESHOLD = "0.7"
WIDTHS = ["W16A16", "W8A16", "W8A8", "W4A8", "W4A4"]
TARGETS = ["W8A8", "W4A8", "W4A4"]
METHODS = {"onestep": ("One-step", BLUE), "noise": ("Noise", ORANGE), "pushforward": ("Pushforward", AQUA)}
PURPLE = "#8a5cd1"
RESULTS = Path("results")
FIGURES = Path("figures")
SUMMARY = RESULTS / "summary.md"


def read(name):
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def seeds(prefix):
    """Per-seed results, or None unless all three seeds exist."""
    runs = [read(f"{prefix}_s{s}") for s in SEEDS]
    return runs if all(runs) else None


def report(r, name):
    if name == "float32":
        return r["float32"]
    for group in ("quantized", "isolation"):
        if name in r.get(group, {}):
            return r[group][name]
    return r["state_stress"][name] if name in r.get("state_stress", {}) else r[name]


def score(r, name):
    """KS stable time in seconds, or BubbleML mean stable steps at the headline threshold."""
    rep = report(r, name)
    if "stable_time" in rep:
        return rep["stable_time"]
    return float(np.mean(rep["stable_steps"][BUBBLE_THRESHOLD]))


def finetuned(base, kind, width):
    """The fine-tuned run that targets `width`: "qat", "mnoise", or "ftfloat" (the float fine-tuning control)."""
    names = {
        "qat": f"{base}_qat_{width}",
        "mnoise": f"{base}_mnoise_A{width.split('A')[1]}",
        "ftfloat": f"{base}_ftfloat",
    }
    r = read(names[kind])
    return None if r is None else score(r, width)


def finetuned_seeds(prefix, kind, width):
    values = [finetuned(f"{prefix}_s{s}", kind, width) for s in SEEDS]
    return None if None in values else values


def fmt(values, digits=1):
    return f"{np.mean(values):.{digits}f} ± {np.std(values, ddof=1):.{digits}f}"


# ---------------------------------------------------------------- figures


def axes(figsize, xlabel, ylabel, title):
    fig, ax = plt.subplots(figsize=figsize, facecolor=SURFACE, layout="constrained")
    style(ax, title)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    return fig, ax


def seed_dots(ax, xs, per_seed, color, label):
    """One faint dot per seed and a line through the means."""
    per_seed = np.array(per_seed)
    for seed_values in per_seed.T:
        ax.scatter(xs, seed_values, s=5, color=color, alpha=0.35, linewidths=0, zorder=2)
    ax.plot(
        xs,
        per_seed.mean(1),
        color=color,
        linewidth=1.2,
        marker="o",
        markersize=3.5,
        markeredgecolor=SURFACE,
        markeredgewidth=0.6,
        label=label,
        zorder=3,
    )


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, dpi=300, facecolor=SURFACE)
    plt.close(fig)


def relative_length(families):
    """RQ1: ratio to float32 by bit width, one line per model family (one-step training)."""
    fig, ax = axes(
        (2.5, 1.45),
        "Bit width",
        "Fraction of float32",
        "One-step training, 3 seeds",
    )
    xs = np.arange(len(WIDTHS))
    offsets = np.linspace(-0.1, 0.1, len(families))
    for (label, runs, color), offset in zip(families, offsets):
        ratios = [[score(r, w) / score(r, "float32") for r in runs] for w in WIDTHS]
        seed_dots(ax, xs + offset, ratios, color, label)
    ax.axhline(1, color=MUTED, linewidth=0.6, linestyle="--")
    ax.set_xticks(xs, WIDTHS)
    ax.set_ylim(0, 1.15)
    ax.legend(frameon=False, loc="lower left", labelcolor=INK)
    save(fig, "relative_length.png")


def methods_panel(ax, runs_by_method, names, unit):
    xs = np.arange(len(names))
    for (method, (label, color)), offset in zip(METHODS.items(), (-0.1, 0, 0.1)):
        runs = runs_by_method.get(method)
        if runs:
            seed_dots(ax, xs + offset, [[score(r, n) for r in runs] for n in names], color, label)
    ax.set_xticks(xs, names)
    ax.set_ylabel(unit, color=MUTED)


def training_methods(ks_runs, bubble_runs, persistence):
    """RQ3a: PTQ stable length by training method, KS U-Net and BubbleML."""
    names = ["float32", "W8A8", "W4A8", "W4A4"]
    fig, axs = plt.subplots(1, 2, figsize=(3.9, 1.45), facecolor=SURFACE, layout="constrained")
    for ax, runs, unit, title in (
        (axs[0], ks_runs, "Stable time (s)", "KS U-Net"),
        (axs[1], bubble_runs, "Stable steps", "BubbleML U-Net"),
    ):
        style(ax, title)
        methods_panel(ax, runs, names, unit)
        ax.set_ylim(0, None)
        ax.set_xlabel("Bit width (PTQ)", color=MUTED)
    axs[1].axhline(persistence, color=MUTED, linewidth=0.6, linestyle="--")
    axs[1].annotate(
        "persistence",
        (0, persistence),
        xytext=(0, 2),
        textcoords="offset points",
        color=MUTED,
        fontsize=6,
    )
    axs[0].legend(frameon=False, labelcolor=INK)
    save(fig, "training_methods.png")


def style(ax, title):
    ax.set_facecolor(SURFACE)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_title(title, color=INK, loc="left")


def qat_vs_noise(panels):
    """RQ3b: PTQ, matched-noise fine-tuning and QAT at each target width, as a ratio to float32."""
    fig, axs = plt.subplots(
        1, len(panels), figsize=(4.94, 1.32), facecolor=SURFACE, layout="constrained", squeeze=False
    )
    kinds = [("PTQ", BLUE), ("Float fine-tune + PTQ", MUTED), ("Matched noise + PTQ", ORANGE), ("QAT", AQUA)]
    for ax, (title, prefix, runs) in zip(axs[0], panels):
        style(ax, title)
        xs = np.arange(len(TARGETS))
        for (label, color), offset in zip(kinds, (-0.3, -0.1, 0.1, 0.3)):
            means, errs, dots = [], [], []
            for w in TARGETS:
                floats = [score(r, "float32") for r in runs]
                if label == "PTQ":
                    values = [score(r, w) for r in runs]
                else:
                    kind = {"QAT": "qat", "Matched noise + PTQ": "mnoise", "Float fine-tune + PTQ": "ftfloat"}[label]
                    values = finetuned_seeds(prefix, kind, w)
                if values is None:
                    means.append(np.nan), errs.append(0), dots.append([np.nan] * 3)
                    continue
                ratio = np.array(values) / np.array(floats)
                means.append(ratio.mean()), errs.append(ratio.std(ddof=1)), dots.append(ratio)
            ax.bar(xs + offset, means, 0.19, color=color, label=label, alpha=0.9)
            for x, d in zip(xs + offset, dots):
                ax.scatter([x] * len(d), d, s=2.5, color=INK, alpha=0.5, zorder=3, linewidths=0)
        ax.axhline(1, color=MUTED, linewidth=0.6, linestyle="--")
        ax.set_xticks(xs, TARGETS)
        ax.set_ylim(0, 1.35)
    axs[0][0].set_ylabel("Fraction of float32", color=MUTED)
    fig.legend(*axs[0][0].get_legend_handles_labels(), frameon=False, labelcolor=INK, loc="outside upper center", ncol=4)
    save(fig, "qat_vs_noise.png")


MECHANISM_COLORS = {"float32": INK, "W8A8": ORANGE, "W4A8": AQUA, "W4A4": YELLOW, "W4_only": PURPLE, "A4_only": BLUE}


def predictions(jacobians, ks_runs):
    """RQ4: stable time predicted by Eq. n* from the per-step error and the float32 growth rate."""
    rows = []
    for jac, run in zip(jacobians, ks_runs):
        lam, delta_f = jac["float32"]["growth_jvp"], jac["float32"]["step_error_rms"]
        n_f = score(run, "float32") / SECONDS_PER_STEP
        e_star = delta_f * (np.exp(lam * n_f) - 1) / (np.exp(lam) - 1)  # calibrated on the float32 model
        for name in MECHANISM_COLORS:
            delta = jac[name]["step_error_rms"]
            predicted = np.log1p(e_star * (np.exp(lam) - 1) / delta) / lam * SECONDS_PER_STEP
            rows.append((name, predicted, score(run, name)))
    return rows


def mechanism(rows):
    """RQ4: predicted against measured stable time."""
    fig, ax = axes(
        (1.66, 1.4),
        "Predicted (s)",
        "Measured (s)",
        "KS U-Net, one-step",
    )
    colors = MECHANISM_COLORS
    for name, color in colors.items():
        pts = np.array([(p, m) for n, p, m in rows if n == name])
        ax.scatter(pts[:, 0], pts[:, 1], s=7, color=color, label=LABELS.get(name, name), zorder=3, linewidths=0)
    top = max(max(p, m) for _, p, m in rows) * 1.08
    ax.plot([0, top], [0, top], color=MUTED, linewidth=0.6, linestyle="--")
    ax.set_xlim(0, top), ax.set_ylim(0, top)
    ax.legend(frameon=False, labelcolor=INK, fontsize=6, loc="upper left", handletextpad=0.1, borderpad=0.1, labelspacing=0.2)
    save(fig, "mechanism.png")


def error_spectrum(unet, fno):
    """RQ2: error by wavenumber at 8 s, before any rollout decorrelates, and the error of the conserved mean."""
    fig, axs = plt.subplots(1, 2, figsize=(3.9, 1.45), facecolor=SURFACE, layout="constrained")
    curves = {"float32": INK, "W8A8": ORANGE, "W4_only": PURPLE, "A4_only": BLUE}
    style(axs[0], "KS U-Net: error power at 8 s")
    style(axs[1], "KS: error of the mean")
    true = np.mean([r["true"]["10"] for r in unet], axis=0)
    axs[0].semilogy(
        np.arange(1, len(true)), true[1:] / true.sum(), color=MUTED, linewidth=0.8, linestyle="--", label="true solution"
    )
    for name, color in curves.items():
        spec = np.mean([r[name]["10"] for r in unet], axis=0)
        axs[0].semilogy(np.arange(1, len(spec)), spec[1:] / spec.sum(), color=color, label=LABELS.get(name, name))
        for runs, line in ((unet, "-"), (fno, "--")):
            drift = np.mean([r[name]["mean_error"] for r in runs], axis=0)
            axs[1].plot(np.arange(len(drift)) * SECONDS_PER_STEP, drift, color=color, linestyle=line)
    axs[0].set_ylim(1e-8, 1)
    axs[0].set_xlabel("Wavenumber", color=MUTED), axs[0].set_ylabel("Share of error power", color=MUTED)
    axs[1].set_xlabel("Rollout time (s)", color=MUTED), axs[1].set_ylabel("|mean error|", color=MUTED)
    (
        axs[1].plot([], [], color=MUTED, linestyle="-", label="U-Net"),
        axs[1].plot([], [], color=MUTED, linestyle="--", label="FNO"),
    )
    handles = [h for ax in axs for h in ax.get_legend_handles_labels()[0]]
    labels = [lab for ax in axs for lab in ax.get_legend_handles_labels()[1]]
    fig.legend(
        handles,
        labels,
        frameon=False,
        labelcolor=INK,
        loc="outside upper center",
        ncol=len(labels),
        handlelength=1.2,
        columnspacing=0.8,
        handletextpad=0.3,
    )
    save(fig, "error_spectrum.png")


def mixed_precision(panels):
    """E5: stable length against weight memory, most sensitive layers at W8A8 vs random layers."""
    fig, axs = plt.subplots(
        1, len(panels), figsize=(4.36, 1.38), facecolor=SURFACE, layout="constrained", squeeze=False
    )
    for ax, (title, runs) in zip(axs[0], panels):
        style(ax, title)
        for choice, color, label in (
            ("top", AQUA, "Most sensitive layers at W8A8"),
            ("random", MUTED, "Random layers at W8A8"),
        ):
            ks_ = sorted({c["k"] for c in runs[0]["mixed"]})
            means = []
            for k in ks_:
                ratios = [
                    np.mean([c["test_score"] for c in r["mixed"] if c["k"] == k and (c["choice"] == choice or k == 0)])
                    / r["test_float"]
                    for r in runs
                ]
                means.append(np.mean(ratios))
            ax.plot(ks_, means, marker="o", color=color, label=label)
        all_high = np.mean([r["test_all_high"] / r["test_float"] for r in runs])
        ax.axhline(all_high, color=ORANGE, linewidth=0.6, linestyle="--")
        ax.annotate("all W8A8", (0, all_high), xytext=(1, 2), textcoords="offset points", color=ORANGE, fontsize=6)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xticks(ks_, [str(k) if k in (0, 1, 4, 16) else "" for k in ks_])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xlabel(f"Layers at W8A8 (of {len(runs[0]['ranked'])})", color=MUTED)
        ax.set_ylim(0, 1.1)
    axs[0][0].set_ylabel("Fraction of float32", color=MUTED)
    fig.legend(*axs[0][0].get_legend_handles_labels(), frameon=False, labelcolor=INK, loc="outside upper center", ncol=2)
    save(fig, "mixed_precision.png")


# ---------------------------------------------------------------- summary tables


def summary():
    lines = ["# Results, mean ± std over 3 seeds", ""]
    ks_families = [("KS U-Net", "unet_w25"), ("KS FNO", "fno_w25")]
    for label, stem in ks_families:
        for method in METHODS:
            runs = seeds(f"{stem}_{method}")
            if not runs:
                continue
            lines += [
                f"## {label}, {method}: stable time (s), ratio to float32, one-step MSE",
                "",
                "| Setting | Stable time | Ratio | One-step MSE |",
                "|---|---|---|---|",
            ]
            for name in ["float32"] + WIDTHS + ["W4_only", "A4_only", "state16", "state8"]:
                if name.startswith("state"):
                    values = [r["state_stress_float_model"][name] for r in runs]
                    lines.append(
                        f"| {name} (float model, quantized state) | {fmt(values)} | "
                        f"{fmt([v / score(r, 'float32') for v, r in zip(values, runs)], 2)} | |"
                    )
                    continue
                values = [score(r, name) for r in runs]
                mse = np.mean([report(r, name)["one_step_mse"] for r in runs])
                lines.append(
                    f"| {name} | {fmt(values)} | {fmt([v / score(r, 'float32') for v, r in zip(values, runs)], 2)} "
                    f"| {mse:.2e} |"
                )
            floor = [r["noise_floor_times"] for r in runs]
            f64 = ", ".join(f"{r['float64_time'] - score(r, 'float32'):+.2f}" for r in runs)
            lines += [
                "",
                f"Noise floor: perturbed starts span {min(map(min, floor)):.2f}-{max(map(max, floor)):.2f} s "
                f"over all seeds; widest single-seed span {max(max(f) - min(f) for f in floor):.3f} s; "
                f"float64 minus float32: {f64} s.",
                "",
            ]
            lines += finetune_table(f"{stem}_{method}", runs)
    for method in METHODS:
        runs = seeds(f"bubble_{method}")
        if not runs:
            continue
        lines += [
            f"## BubbleML, {method}: stable steps at θ rel. L2 0.7 (0.5 / 0.85), heater flux bias",
            "",
            "| Setting | Steps at 0.7 | Ratio | at 0.5 | at 0.85 | One-step L2 | Flux bias |",
            "|---|---|---|---|---|---|---|",
        ]
        for name in ["float32"] + WIDTHS + ["W4_only", "A4_only", "state16", "state8", "state_clamp"]:
            if name not in r_names(runs[0]):
                continue
            reps = [report(r, name) for r in runs]
            at = lambda t: fmt([np.mean(rep["stable_steps"][t]) for rep in reps])  # noqa: E731
            ratio = fmt([score(r, name) / score(r, "float32") for r in runs], 2)
            lines.append(
                f"| {name} | {at('0.7')} | {ratio} | {at('0.5')} | {at('0.85')} | "
                f"{np.mean([rep['one_step_error'] for rep in reps]):.3f} | "
                f"{fmt([rep['heater_flux_bias'] for rep in reps], 3)} |"
            )
        floor = [r["noise_floor"][BUBBLE_THRESHOLD] for r in runs]
        lines += [
            "",
            f"Noise floor at 0.7: widest single-seed span {max(max(f) - min(f) for f in floor):.3f} steps.",
            "",
        ]
        lines += finetune_table(f"bubble_{method}", runs)
    SUMMARY.write_text("\n".join(lines) + "\n")


def r_names(r):
    names = {"float32"} | set(r.get("quantized", {})) | set(r.get("isolation", {})) | set(r.get("state_stress", {}))
    return names | ({"state_clamp"} if "state_clamp" in r else set())


def finetune_table(prefix, runs):
    rows = []
    for w in TARGETS:
        ptq = [score(r, w) / score(r, "float32") for r in runs]
        cells = [fmt(ptq, 2)]
        for kind in ("ftfloat", "mnoise", "qat"):
            values = finetuned_seeds(prefix, kind, w)
            cells.append("" if values is None else fmt([v / score(r, "float32") for v, r in zip(values, runs)], 2))
        rows.append(f"| {w} | " + " | ".join(cells) + " |")
    if all(row.endswith("|  |  |  |") for row in rows):
        return []
    return [
        "Ratio to the original float32 model after fine-tuning (same budget for every column):",
        "",
        "| Width | PTQ | Float fine-tune + PTQ | Matched noise + PTQ | QAT |",
        "|---|---|---|---|---|",
        *rows,
        "",
    ]


def per_trajectory(stem, name):
    """Stable time of every test trajectory, shape (3 seeds, 128)."""
    return np.array([report(r, name)["per_trajectory"] for r in seeds(stem)])


def bootstrap_ci(per_trajectory_values, draws=4000):
    """95% interval of the mean over test trajectories. It covers the choice of test set for these trained
    models, not retraining."""
    n = len(per_trajectory_values)
    picks = np.random.default_rng(0).integers(0, n, (draws, n))
    return np.percentile(per_trajectory_values[picks].mean(1), [2.5, 97.5])


def trajectory_tables():
    """KS: distribution over the test trajectories of the ratio to the same seed's float32 model."""
    stems = [
        ("U-Net, one-step", "unet_w25_onestep"),
        ("U-Net, noise", "unet_w25_noise"),
        ("U-Net, pushforward", "unet_w25_pushforward"),
        ("FNO, one-step", "fno_w25_onestep"),
    ]
    lines = [
        "\n## KS, distribution over the 128 test trajectories (3 seeds)\n",
        "Ratio of each trajectory's stable time to the same seed's float32 model.\n",
        "| Model | Width | Median | IQR | Mean [95% CI] | Share of rollouts shorter than float32 |",
        "|---|---|---|---|---|---|",
    ]
    for label, stem in stems:
        for w in ["W8A16"] + TARGETS:
            ratio = per_trajectory(stem, w) / per_trajectory(stem, "float32")
            q1, median, q3 = np.percentile(ratio, [25, 50, 75])
            lo, hi = bootstrap_ci(ratio.mean(0))
            lines.append(
                f"| {label} | {w} | {median:.2f} | {q1:.2f}-{q3:.2f} | {ratio.mean():.2f} [{lo:.2f}, {hi:.2f}] | "
                f"{(ratio < 1).mean():.1%} |"
            )
    lines += [
        "\nU-Net training methods against one-step, paired by trajectory (seconds, mean over seeds):\n",
        "| Width | Noise [95% CI] | Pushforward [95% CI] |",
        "|---|---|---|",
    ]
    for w in ["float32"] + TARGETS:
        cells = []
        for method in ("noise", "pushforward"):
            diff = (per_trajectory(f"unet_w25_{method}", w) - per_trajectory("unet_w25_onestep", w)).mean(0)
            lo, hi = bootstrap_ci(diff)
            cells.append(f"{diff.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]")
        lines.append(f"| {w} | " + " | ".join(cells) + " |")
    with open(SUMMARY, "a") as f:
        f.write("\n".join(lines) + "\n")


def width_check():
    """Do the PTQ ratios depend on model size or training length? One seed each, one-step training."""
    rows = [
        ("3.5M parameters, 40k iterations", "unet_w25_onestep_s1"),
        ("3.5M parameters, 80k iterations", "unet_w25_onestep_80k_s1"),
        ("14M parameters, 40k iterations", "unet_w50_onestep_s1"),
    ]
    lines = [
        "\n## KS U-Net, model size and training length (seed 1 only), ratio to float32\n",
        "| Model | float32 (s) | " + " | ".join(WIDTHS) + " |",
        "|---|---|" + "---|" * len(WIDTHS),
    ]
    for label, name in rows:
        r = read(name)
        if r:
            ratios = [f"{score(r, w) / score(r, 'float32'):.2f}" for w in WIDTHS]
            lines.append(f"| {label} | {score(r, 'float32'):.1f} | " + " | ".join(ratios) + " |")
    with open(SUMMARY, "a") as f:
        f.write("\n".join(lines) + "\n")


def main():
    summary()
    ks = {m: seeds(f"unet_w25_{m}") for m in METHODS}
    fno = seeds("fno_w25_onestep")
    bubble = {m: seeds(f"bubble_{m}") for m in METHODS}
    families = [
        (label, runs, color)
        for label, runs, color in (
            ("KS U-Net", ks["onestep"], BLUE),
            ("KS FNO", fno, PURPLE),
            ("BubbleML U-Net", bubble["onestep"], ORANGE),
        )
        if runs
    ]
    relative_length(families)
    spectra = [seeds(f"error_spectrum_{stem}_onestep") for stem in ("unet_w25", "fno_w25")]
    if all(spectra):
        error_spectrum(*spectra)
    persistence_curve = np.array(bubble["onestep"][0]["persistence_l2"])
    k = int(np.argmax(persistence_curve > 0.7))
    persistence = k - 1 + (0.7 - persistence_curve[k - 1]) / (persistence_curve[k] - persistence_curve[k - 1])
    training_methods({m: r for m, r in ks.items() if r}, {m: r for m, r in bubble.items() if r}, persistence)
    panels = [
        (t, p, r)
        for t, p, r in (
            ("KS U-Net", "unet_w25_onestep", ks["onestep"]),
            ("KS FNO", "fno_w25_onestep", fno),
            ("BubbleML U-Net", "bubble_onestep", bubble["onestep"]),
        )
        if r
    ]
    qat_vs_noise(panels)
    for label, stem, runs in [(f"U-Net {m}", f"unet_w25_{m}", ks[m]) for m in METHODS] + [
        ("FNO onestep", "fno_w25_onestep", fno)
    ]:
        jac = [read(f"jacobian_{stem}_s{s}") for s in SEEDS]
        if not all(jac):
            continue
        rows = predictions(jac, runs)
        if stem == "unet_w25_onestep":
            mechanism(rows)
        table = [
            "| Setting | growth/step (JVP) | growth FD eps=1 | sigma_max | step error RMS "
            "| predicted (s) | measured (s) |",
            "|---|---|---|---|---|---|---|",
        ]
        for name in ("float32", "W8A8", "W4A8", "W4A4", "W4_only", "A4_only"):
            get = lambda key: fmt([j[name][key] for j in jac], 3)  # noqa: E731
            pred = [p for n, p, _ in rows if n == name]
            meas = [m for n, _, m in rows if n == name]
            table.append(
                f"| {name} | {get('growth_jvp')} | {get('growth_fd_1')} | {get('sigma_max_mean')} | "
                f"{fmt([j[name]['step_error_rms'] for j in jac], 4)} | {fmt(pred)} | {fmt(meas)} |"
            )
        with open(SUMMARY, "a") as f:
            f.write(f"\n## RQ4, KS {label}\n\n" + "\n".join(table) + "\n")
    sens = [
        (t, [read(f"sensitivity_{p}_s{s}") for s in SEEDS])
        for t, p in (
            ("KS U-Net", "unet_w25_onestep"),
            ("KS FNO", "fno_w25_onestep"),
            ("BubbleML U-Net", "bubble_onestep"),
        )
    ]
    sens = [(t, r) for t, r in sens if all(r)]
    if sens:
        mixed_precision(sens)
        lines = ["\n## E5, mixed precision (rest of the layers at W4A4), ratio to float32\n"]
        for title, runs in sens:
            lines += [
                f"### {title}\n",
                "| Layers at W8A8 | Most sensitive | Random | Weight memory (top) |",
                "|---|---|---|---|",
            ]
            for k in sorted({c["k"] for c in runs[0]["mixed"]}):

                def ratio(choice):
                    return [
                        np.mean(
                            [c["test_score"] for c in r["mixed"] if c["k"] == k and (c["choice"] == choice or k == 0)]
                        )
                        / r["test_float"]
                        for r in runs
                    ]

                mem = [
                    next(c["weight_bits"] for c in r["mixed"] if c["k"] == k and (c["choice"] == "top" or k == 0))
                    / r["weight_bits_all_high"]
                    for r in runs
                ]
                lines.append(f"| {k} | {fmt(ratio('top'), 2)} | {fmt(ratio('random'), 2)} | {np.mean(mem):.2f} of W8 |")
            ranked = [r["ranked"][:5] for r in runs]
            lines.append(f"\nTop-5 layers by seed: {ranked}\n")
        with open(SUMMARY, "a") as f:
            f.write("\n".join(lines) + "\n")
    trajectory_tables()
    width_check()


if __name__ == "__main__":
    main()
