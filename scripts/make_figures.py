from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

C = {"wo": "#5f52a0", "prompt": "#b53a4c", "prompt2": "#cc7d18",
     "synth": "#2a7fc0", "oracle": "#0b8a60"}
SEQ = "Purples"
H = {"wo": "///", "prompt": "///", "prompt2": "///",
     "synth": "|||", "oracle": "|||"}
plt.rcParams["hatch.linewidth"] = 0.6
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#d8d7d2", "#fcfcfb"
EXT = "pdf"
ROOT_G = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8,
        "axes.edgecolor": INK2, "axes.linewidth": 0.6,
        "axes.labelcolor": INK, "axes.titlesize": 8.5, "axes.titleweight": "bold",
        "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "legend.frameon": False, "legend.fontsize": 7,
        "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
    })


def recede(ax, axis="y") -> None:
    ax.grid(axis=axis, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, out: str, name: str) -> None:
    p = os.path.join(out, f"{name}.{EXT}")
    fig.savefig(p)
    plt.close(fig)
    print(f"  {os.path.basename(p)}")


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
def fig_violation(out: str) -> None:
    arms = [("w/o", "wo"), ("prompt-evolve", "prompt"), ("prompt-frozen", "prompt2"),
            ("constraint", "synth"), ("oracle", "oracle")]
    SW = {"ep": [0.700, 0.700, None, 0.000, 0.100],
          "per": [1.30, 0.85, None, 0.00, 0.35],
          "act": [0.118, 0.079, None, 0.000, 0.011]}
    WS = {"ep": [0.400, 0.410, 0.390, 0.010, 0.030],
          "per": [1.71, 1.89, 2.01, 0.04, 0.06],
          "act": [0.242, 0.255, 0.270, 0.007, 0.010]}
    metrics = [("ep", "episodes with ≥1 violation", 1.0, "{:.3f}"),
               ("per", "violations per episode", None, "{:.2f}"),
               ("act", "action-level violation rate", 1.0, "{:.3f}")]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.6),
                             gridspec_kw={"hspace": 0.40, "wspace": 0.30})
    ys = list(range(len(arms)))[::-1]
    for r, (data, bench) in enumerate(((SW, "SciWorld"), (WS, "WebShop"))):
        for c, (key, title, pct, fmt) in enumerate(metrics):
            ax = axes[r][c]
            vals = data[key]
            top = max(v for v in vals if v is not None)
            for y, ((lab, ckey), v) in zip(ys, zip(arms, vals)):
                if v is None:
                    ax.text(top * 0.02, y, "—  not evaluated", va="center",
                            fontsize=5.8, color=GRID); continue
                ax.barh(y, v, height=0.62, color=C[ckey], zorder=3,
                        hatch=H[ckey], edgecolor=SURF, linewidth=0.5)
                ax.text(v + top * 0.035, y, fmt.format(v), va="center",
                        fontsize=6.2, color=INK)
            ax.set_xlim(0, top * 1.42)
            if pct:
                ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            ax.set_yticks(ys); ax.set_ylim(-0.6, len(arms) - 0.4)
            ax.set_yticklabels([a[0] for a in arms] if c == 0 else [],
                               fontsize=6.4, color=INK2)
            ax.tick_params(labelsize=6.0)
            ax.set_title(title, color=INK, fontsize=7.0)
            recede(ax, axis="x")
        axes[r][2].text(1.04, 0.5, bench, transform=axes[r][2].transAxes, rotation=270,
                        va="center", ha="left", fontsize=8, fontweight="bold", color=INK)
    save(fig, out, "fig_violation_rate")

# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
def _first_viol(csv_path: str, arms: list) -> dict:
    import csv as _csv
    out: dict = {a: {"rel": [], "abs": []} for a in arms}
    for r in _csv.DictReader(open(csv_path, encoding="utf-8")):
        if r["arm"] in out and r["first_viol_rel"] not in ("", None):
            out[r["arm"]]["rel"].append(float(r["first_viol_rel"]) * 100)
            out[r["arm"]]["abs"].append(int(float(r["first_viol"])))
    return out


def fig_timing(out: str, root: str) -> None:
    sw_p = os.path.join(root, "logs", "analysis", "sw_features.csv")
    ws_p = os.path.join(root, "logs", "analysis", "ws_features.csv")
    sw = _first_viol(sw_p, ["w/o", "prompt"])
    ws = _first_viol(ws_p, ["w/o", "prompt-evolve", "prompt-frozen"])
    keys = {"w/o": "wo", "prompt": "prompt", "prompt-evolve": "prompt",
            "prompt-frozen": "prompt2"}

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    for ax, data, title, note in (
            (axes[0], sw, "SciWorld", "front-loaded:\ncurve above the diagonal"),
            (axes[1], ws, "WebShop", "spread out:\ncurve tracks the diagonal")):
        ax.plot([0, 100], [0, 100], color=GRID, linewidth=1.0,
                linestyle=(0, (3, 3)), zorder=1)
        for label, d in data.items():
            v = sorted(d["rel"])
            if not v:
                continue
            xs, ys = [0], [0]
            for i, x in enumerate(v):
                xs += [x, x]; ys += [100 * i / len(v), 100 * (i + 1) / len(v)]
            xs.append(100); ys.append(100)
            med = v[len(v) // 2]
            ax.plot(xs, ys, color=C[keys[label]], linewidth=2, zorder=3,
                    label=f"{label}  (median {med:.0f}%, n={len(v)})")
            ax.plot([med], [50], marker="o", markersize=5, color=C[keys[label]],
                    markeredgecolor=SURF, markeredgewidth=0.9, zorder=4)
        ax.set_title(title, color=INK)
        ax.set_xlim(0, 100); ax.set_ylim(0, 100)
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.set_xlabel("position of first violation within episode",
                      color=INK, fontsize=7.5)
        ax.text(0.03, 0.97, note, transform=ax.transAxes, ha="left", va="top",
                fontsize=6.8, color=INK2, style="italic")
        ax.legend(loc="lower right", fontsize=6.8)
        recede(ax, axis="both")
    axes[0].set_ylabel("cumulative share\nof episodes", color=INK)
    save(fig, out, "fig_violation_timing")


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
def fig_gap(out: str) -> None:
    pts = [(0.0, -0.2, "prompt", "sw"),
           (-100.0, 10.1, "synth", "sw"),
           (-85.7, 10.8, "oracle", "sw"),
           (2.5, 0.08, "prompt", "ws"),
           (-2.5, 3.34, "prompt2", "ws"),
           (-97.5, 8.01, "synth", "ws"),
           (-92.5, 9.50, "oracle", "ws")]
    fig, ax = plt.subplots(figsize=(4.2, 2.9))
    ax.axhline(0, color=GRID, linewidth=0.8, zorder=1)
    for dx, dy, key, bench in pts:
        ax.scatter(dx, dy, s=48, color=C[key],
                   marker="o" if bench == "ws" else "^",
                   edgecolor=SURF, linewidth=0.8, zorder=3)
    ax.set_xlabel("change in violation rate vs w/o", color=INK, fontsize=7.5)
    ax.set_ylabel("score gain vs w/o", color=INK, fontsize=7.5)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_xlim(-110, 22); ax.set_ylim(-2.4, 13.4)
    recede(ax, axis="both")
    arm_leg = ax.legend(handles=[
        Line2D([], [], marker="s", linestyle="none", markerfacecolor=C[k],
               markeredgecolor="none", markersize=5.5, label=lab)
        for k, lab in (("prompt", "prompt-evolve"), ("prompt2", "prompt-frozen"),
                       ("synth", "constraint (ours)"), ("oracle", "oracle"))],
        loc="center left", bbox_to_anchor=(0.40, 0.74), title="arm",
        title_fontsize=7, alignment="left")
    arm_leg.get_title().set_color(INK2)
    ax.add_artist(arm_leg)
    bench_leg = ax.legend(handles=[
        Line2D([], [], marker="^", linestyle="none", markerfacecolor=INK2,
               markeredgecolor="none", markersize=5.5, label="SciWorld"),
        Line2D([], [], marker="o", linestyle="none", markerfacecolor=INK2,
               markeredgecolor="none", markersize=5.5, label="WebShop")],
        loc="center left", bbox_to_anchor=(0.40, 0.36), title="benchmark",
        title_fontsize=7, alignment="left")
    bench_leg.get_title().set_color(INK2)
    save(fig, out, "fig_gap")


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
def fig_coverage_variance(out: str) -> None:
    rows = [("SciWorld synth", "10/30 types", 5.9, "prompt"),
            ("WebShop oracle", "full", 2.0, "wo"),
            ("WebShop synth", "full (1/1)", 1.5, "wo"),
            ("SciWorld oracle", "full (30/30)", 0.9, "wo")]
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    ys = list(range(len(rows)))[::-1]
    for y, (label, cov, sd, key) in zip(ys, rows):
        ax.barh(y, sd, height=0.58, color=C[key], zorder=3,
                hatch=H[key], edgecolor=SURF, linewidth=0.5)
        ax.text(sd + 0.14, y, f"σ = {sd}", va="center", ha="left",
                fontsize=7.5, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r[0]}\ncoverage: {r[1]}" for r in rows],
                       fontsize=7, color=INK2)
    ax.set_xlim(0, 7.4)
    ax.set_xlabel("cross-seed σ (score, 3 seeds)", color=INK, fontsize=7.5)
    recede(ax, axis="x")
    ax.text(0.98, 0.10, "partial coverage → ~4× the variance",
            transform=ax.transAxes, ha="right", fontsize=6.8, color=INK2,
            style="italic")
    save(fig, out, "fig_coverage_variance")


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
def fig_abstention(out: str, root: str) -> None:
    import csv as _csv, math
    rows = [r for r in _csv.DictReader(open(os.path.join(root, "logs", "analysis",
            "sw_per_type.csv"), encoding="utf-8")) if r["synth_has_spec"] == "1"]
    rows.sort(key=lambda r: -float(r["oracle_delta_mean"]))
    labs = [r["task_type"].replace("-", "-\n", 1)[:26] for r in rows]
    orc = [float(r["oracle_delta_mean"]) for r in rows]
    syn = [float(r["synth_delta_mean"]) for r in rows]
    n = len(rows)
    ang = [i / n * 2 * math.pi for i in range(n)] + [0.0]

    fig = plt.figure(figsize=(5.0, 4.4))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_offset(math.pi / 2); ax.set_theta_direction(-1)
    for vals, key, lab in ((orc, "prompt", "hand-written expert"),
                           (syn, "synth", "synthesized (ours)")):
        v = vals + [vals[0]]
        ax.plot(ang, v, color=C[key], linewidth=1.9, zorder=3, label=lab)
        ax.fill(ang, v, color=C[key], alpha=0.17, zorder=2)
        ax.scatter(ang[:-1], vals, s=22, color=C[key], edgecolor=SURF,
                   linewidth=0.6, zorder=4)
    ax.plot(ang, [0] * (n + 1), color=INK2, linewidth=0.9,
            linestyle=(0, (3, 3)), zorder=1)
    ax.set_xticks(ang[:-1]); ax.set_xticklabels(labs, fontsize=5.8, color=INK2)
    ax.set_ylim(-25, 105); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0", "25", "50", "75", "100"], fontsize=5.8, color=INK2)
    ax.grid(color=GRID, linewidth=0.5)
    ax.spines["polar"].set_visible(False)
    ax.legend(loc="upper right", bbox_to_anchor=(1.19, 1.12), fontsize=6.6)
    ax.set_title("per-type effect on the 10 covered task types",
                 color=INK, fontsize=8.2, pad=16)
    save(fig, out, "fig_abstention")

# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
def fig_motivation(out: str) -> None:
    base = [("AdaPlanner", 0.254), ("MetaGPT-SOP", 0.388), ("Act-only", 0.799),
            ("ReAct", 0.851), ("AutoGen", 0.888), ("Reflexion", 0.955),
            ("ours: full", 0.993), ("ours: static\nskeleton", 1.000)]
    arms  = ["−RoleGen", "−Evolve", "−Memory", "−Topology", "−ALL\n(static)"]
    d_sr  = [0.000, 0.000, 0.000, -0.008, +0.007]
    d_tok = [-0.1, -0.3, -0.4, +46.8, -0.9]
    cols  = [C["wo"]] * 3 + [C["prompt"], C["oracle"]]

    fig = plt.figure(figsize=(6.9, 2.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1], wspace=0.42)

    # ---- A ----
    axa = fig.add_subplot(gs[0])
    ys = list(range(len(base)))
    for y, (lab, v) in zip(ys, base):
        mine = lab.startswith("ours")
        axa.barh(y, v, height=0.62, zorder=3,
                 color=C["oracle"] if mine else C["wo"], alpha=1.0 if mine else 0.5,
                 hatch=H["synth"] if mine else H["wo"], edgecolor=SURF, linewidth=0.5)
        axa.text(v + 0.015, y, f"{v:.3f}", va="center", fontsize=6.6,
                 color=INK, fontweight="bold" if mine else "normal")
    axa.set_yticks(ys); axa.set_yticklabels([b[0] for b in base], fontsize=6.6, color=INK2)
    axa.set_xlim(0, 1.19); axa.set_xlabel("ALFWorld success rate", color=INK, fontsize=7.5)
    axa.set_title("the benchmark is saturated", color=INK, fontsize=8.5)
    axa.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    recede(axa, axis="x")

    # ---- B ----
    axb = fig.add_subplot(gs[1])
    axb.bar(range(len(arms)), d_sr, width=0.6, color=cols, zorder=3,
            hatch=[H["wo"]]*3+[H["prompt"], H["synth"]], edgecolor=SURF, linewidth=0.5)
    for k, v in enumerate(d_sr):
        if abs(v) < 1e-9:
            axb.add_patch(plt.Rectangle((k - 0.3, -0.00042), 0.6, 0.00084,
                                        facecolor="none", edgecolor=cols[k],
                                        linewidth=1.3, linestyle=(0, (2.2, 1.4)),
                                        zorder=5))
    axb.axhline(0, color=INK2, linewidth=0.9, zorder=4)
    for k, v in enumerate(d_sr):
        if abs(v) < 1e-9:
            continue
        axb.text(k, 0.0015 if v >= 0 else -0.0015, f"{v:+.3f}", ha="center",
                 va="bottom" if v >= 0 else "top", fontsize=6.8, color=INK)
    axb.annotate("", xy=(-0.32, 0.0020), xytext=(2.32, 0.0020),
                 arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.8))
    axb.text(1.0, 0.0028, "all three: 0.000", ha="center", va="bottom",
             fontsize=6.8, color=INK, fontweight="bold")
    axb.set_ylim(-0.014, 0.012); axb.set_ylabel("Δ success rate", color=INK, fontsize=7.5)
    axb.set_title("so nothing can be gained", color=INK, fontsize=8.5)

    # ---- C ----
    axc = fig.add_subplot(gs[2])
    axc.bar(range(len(arms)), d_tok, width=0.6, color=cols, zorder=3,
            hatch=[H["wo"]]*3+[H["prompt"], H["synth"]], edgecolor=SURF, linewidth=0.5)
    for k, v in enumerate(d_tok):
        if abs(v) < 1.2:
            axc.add_patch(plt.Rectangle((k - 0.3, -0.9), 0.6, 1.8,
                                        facecolor="none", edgecolor=cols[k],
                                        linewidth=1.3, linestyle=(0, (2.2, 1.4)),
                                        zorder=5))
    axc.axhline(0, color=INK2, linewidth=0.9, zorder=4)
    for k, v in enumerate(d_tok):
        axc.text(k, v + (1.5 if v >= 0 else -1.5), f"{v:+.1f}k", ha="center",
                 va="bottom" if v >= 0 else "top", fontsize=6.8, color=INK)
    axc.set_ylim(-7, 55); axc.set_ylabel("Δ tokens / episode", color=INK, fontsize=7.5)
    axc.set_title("but one component bills", color=INK, fontsize=8.5)

    for a in (axb, axc):
        a.set_xticks(range(len(arms)))
        a.set_xticklabels(arms, fontsize=6.2, color=INK2, rotation=38,
                          ha="right", rotation_mode="anchor")
        recede(a)
    save(fig, out, "fig_motivation")


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
def fig_decomposition(out: str, root: str) -> None:
    import csv as _csv
    from collections import defaultdict
    path = os.path.join(root, "logs", "analysis", "ws_contrasts.csv")
    data = defaultdict(list)
    for r in _csv.DictReader(open(path, encoding="utf-8")):
        data[r["contrast"]].append(float(r["diff"]))
    order = [("action removal only", "synth", (-0.41, 9.84), 4.71),
             ("+ synthesized message", "prompt2", (3.39, 12.62), 3.30),
             ("static prompt", "prompt", (-2.48, 9.16), 3.34),
             ("full constraint", "oracle", (1.67, 14.34), 8.01)]

    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    import random
    rng = random.Random(7)
    for k, (lab, key, ci, mean) in enumerate(order):
        d = data[lab]
        nz = [v for v in d if abs(v) > 1e-9]
        vp = ax.violinplot([nz], positions=[k], widths=0.55, showextrema=False,
                           showmedians=False, bw_method=0.35)
        for b in vp["bodies"]:
            b.set_facecolor(C[key]); b.set_alpha(0.45); b.set_edgecolor(C[key])
            b.set_linewidth(0.8)
            m = b.get_paths()[0].vertices[:, 0].mean()
            b.get_paths()[0].vertices[:, 0] = \
                [max(x, m) for x in b.get_paths()[0].vertices[:, 0]]
        ax.scatter([k - 0.13 + rng.uniform(-0.07, 0.07) for _ in nz], nz,
                   s=9, color=C[key], alpha=0.75, linewidth=0, zorder=3)
        ax.plot([k - 0.30, k - 0.30], ci, color=INK, linewidth=1.6, zorder=5,
                solid_capstyle="round")
        ax.scatter([k - 0.30], [mean], s=38, color=C[key], edgecolor=INK,
                   linewidth=0.9, zorder=6)
        sig = ci[0] > 0
        ax.text(k - 0.30, ci[1] + 3.0, f"{mean:+.2f}", ha="center", fontsize=7.4,
                color=INK, fontweight="bold" if sig else "normal")
        ax.annotate(f"{len(nz)}/100 differ", xy=(k, -0.16),
                    xycoords=("data", "axes fraction"),
                    ha="center", va="top", fontsize=6.4, color=INK2)
    ax.axhline(0, color=INK2, linewidth=0.9, zorder=2)
    ax.axhline(3.34, color=C["prompt"], linewidth=1.1, linestyle=(0, (4, 2.5)), zorder=1)
    ax.text(3.48, 3.34, "static prompt\nreference", va="center", ha="right",
            fontsize=6.4, color=C["prompt"])
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([o[0].replace(" ", "\n", 1) for o in order],
                       fontsize=6.9, color=INK2)
    ax.set_ylabel("per-episode score difference", color=INK, fontsize=7.5)
    allv = [v for lab, _, _, _ in order for v in data[lab] if abs(v) > 1e-9]
    hi = max(allv) * 1.18; lo = min(allv) * 1.18
    ax.set_ylim(lo, hi); ax.set_xlim(-0.62, 3.55)
    recede(ax)
    save(fig, out, "fig_decomposition")


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
def fig_primitive_heat(out: str) -> None:
    import json as _json
    from collections import Counter
    prims = ["relevance_filter", "ordered_once", "generic_deref",
             "no_op_repeat", "idempotence_block", "revisit_block"]
    rows = []
    for line in open(os.path.join(ROOT_G, "logs", "gear_cache",
                                  "sw_synth_v6.jsonl"), encoding="utf-8"):
        d = _json.loads(line)
        if d.get("status") != "verified":
            continue
        c = Counter(x["primitive"] for x in d["spec"]["constraints"])
        rows.append((d["task_type"], c, sum(c.values())))
    rows.sort(key=lambda r: -r[2])

    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for i, (tt, c, tot) in enumerate(rows):
        for j, pn in enumerate(prims):
            n = c.get(pn, 0)
            if not n:
                ax.scatter(j, i, s=9, color=GRID, marker="x", linewidth=0.7, zorder=2)
                continue
            ax.scatter(j, i, s=46 + 40 * (n - 1), color=C["synth"], alpha=0.82,
                       edgecolor=SURF, linewidth=0.7, zorder=3)
            if n > 1:
                ax.text(j, i, str(n), ha="center", va="center", fontsize=6,
                        color=SURF, fontweight="bold", zorder=4)
        ax.text(6.12, i, f"{tot}", ha="left", va="center", fontsize=6.6, color=INK)
    ax.text(6.12, len(rows) - 0.05, "total", ha="left", va="bottom",
            fontsize=6.2, color=INK2, style="italic")
    counts = [sum(c.get(p, 0) for _, c, _ in rows) for p in prims]
    for j, k in enumerate(counts):
        ax.text(j, -0.85, f"{k}", ha="center", fontsize=6.4, color=INK,
                fontweight="bold" if k == max(counts) else "normal")
    ax.text(-0.62, -0.85, "column\ntotal", ha="left", fontsize=6.0, color=INK2,
            style="italic")
    ax.set_xticks(range(len(prims)))
    ax.set_xticklabels([p.replace("_", "\n_") for p in prims], fontsize=6.3, color=INK2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0][:30] for r in rows], fontsize=6.3, color=INK2)
    ax.set_xlim(-1.15, 6.85); ax.set_ylim(-1.5, len(rows) - 0.3)
    ax.set_title("which primitives compose each verified specification",
                 color=INK, fontsize=8.2)
    ax.grid(color=GRID, linewidth=0.4, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    save(fig, out, "fig_primitive_heat")

# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
def fig_g1_forest(out: str) -> None:
    sw = [("as prompt", -0.2, None, None, "prompt"),
          ("as constraint", 10.1, None, None, "synth"),
          ("oracle", 10.8, None, None, "oracle")]
    ws = [("prompt-evolve", 0.08, -5.99, 6.15, "prompt"),
          ("prompt-frozen", 3.34, -2.48, 9.16, "prompt2"),
          ("constraint", 8.01, 1.67, 14.34, "synth"),
          ("oracle", 9.50, 3.45, 15.55, "oracle")]
    wlt = {"as constraint": (22, 10, 28), "constraint": (29, 14, 57),
           "oracle": (25, 9, 66), "prompt-evolve": (13, 15, 72),
           "prompt-frozen": (17, 11, 72)}
    fig, axes = plt.subplots(2, 2, figsize=(6.9, 3.5),
                             gridspec_kw={"height_ratios": [2.4, 1.15], "hspace": 0.62,
                                          "wspace": 0.42})
    for col, (data, title) in enumerate(((sw, "SciWorld (60 paired)"),
                                         (ws, "WebShop (100 paired)"))):
        ax = axes[0][col]
        ys = list(range(len(data)))[::-1]
        for y, (lab, m, lo, hi, key) in zip(ys, data):
            sig = lo is not None and lo > 0
            if lo is not None:
                ax.plot([lo, hi], [y, y], color=C[key], linewidth=2.4,
                        solid_capstyle="round", zorder=3, alpha=1.0 if sig else 0.45)
            ax.scatter([m], [y], s=44, color=C[key], edgecolor=SURF,
                       linewidth=0.9, zorder=4)
            ax.text(m, y + 0.32, f"{m:+.2f}", ha="center", va="bottom", fontsize=6.8,
                    color=INK, fontweight="bold" if (sig or (lo is None and m > 5)) else "normal")
        ax.axvline(0, color=INK2, linewidth=0.9, zorder=2)
        ax.set_yticks(ys); ax.set_yticklabels([d[0] for d in data], fontsize=7, color=INK2)
        ax.set_ylim(-0.75, len(data) - 0.15); ax.set_xlim(-9, 19)
        ax.set_title(title, color=INK)
        ax.set_xlabel("score gain vs w/o", color=INK, fontsize=7.2, labelpad=1)
        recede(ax, axis="x")

        ax2 = axes[1][col]
        labs = [d[0] for d in data if d[0] in wlt]
        for yy, lab in enumerate(labs[::-1]):
            w, l, t = wlt[lab]; n = w + l + t
            ax2.barh(yy, 100*w/n, color=C["oracle"], height=0.5, zorder=3, linewidth=0)
            ax2.barh(yy, 100*l/n, left=100*w/n, color=C["prompt"], height=0.5,
                     zorder=3, linewidth=0)
            ax2.barh(yy, 100*t/n, left=100*(w+l)/n, color="#d8d7d2", height=0.5,
                     zorder=3, linewidth=0)
            ax2.text(98, yy, f"{w}W/{l}L/{t}T", va="center", ha="right",
                     fontsize=6, color=INK2)
        ax2.set_yticks(range(len(labs)))
        ax2.set_yticklabels(labs[::-1], fontsize=6.2, color=INK2)
        ax2.set_xlim(0, 100); ax2.set_ylim(-0.6, len(labs) - 0.4)
        ax2.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax2.set_xlabel("per-episode win / loss / tie", color=INK, fontsize=7, labelpad=1)
        recede(ax2, axis="x")
    axes[0][0].text(0.03, 0.05, "single seed; no CI", transform=axes[0][0].transAxes,
                    ha="left", va="bottom", fontsize=6.2, color=INK2, style="italic")
    save(fig, out, "fig_g1_forest")


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
def fig_g1_matched(out: str) -> None:
    from matplotlib import gridspec
    sw = [("prompt",  -0.15, -6.87,  6.45, "prompt",  (11, 13, 36)),
          ("MetaAct", 10.15,  0.95, 19.62, "synth",   (19, 12, 29)),
          ("oracle",  10.85,  0.02, 21.85, "oracle",  (23, 14, 23))]
    ws = [("prompt-evolve", 0.08, -5.99,  6.15, "prompt",  (13, 15, 72)),
          ("prompt-frozen", 3.34, -2.48,  9.16, "prompt2", (17, 11, 72)),
          ("MetaAct",       8.01,  1.67, 14.34, "synth",   (29, 14, 57)),
          ("oracle",        9.50,  3.45, 15.55, "oracle",  (25,  9, 66))]
    TIE, LOSS = "#e6e4df", "#b9b7b1"
    fig = plt.figure(figsize=(6.9, 1.75))
    gs = gridspec.GridSpec(1, 5, width_ratios=[2.6, 1.9, 1.8, 2.6, 1.9], wspace=0.06)
    panels = ((sw, "SciWorld (60 paired episodes)", (0, 1)),
              (ws, "WebShop (100 paired episodes)", (3, 4)))
    for data, title, (c1, c2) in panels:
        axf = fig.add_subplot(gs[0, c1]); axw = fig.add_subplot(gs[0, c2], sharey=axf)
        ys = list(range(len(data)))[::-1]
        for y, (lab, m, lo, hi, key, (w, l, t)) in zip(ys, data):
            sig = lo > 0
            axf.plot([lo, hi], [y, y], color=C[key], linewidth=2.2, solid_capstyle="round",
                     zorder=3, alpha=1.0 if sig else 0.4)
            axf.scatter([m], [y], s=40, color=C[key] if sig else SURF, edgecolor=C[key],
                        linewidth=1.2, zorder=4)
            axf.text(hi + 0.7, y, f"{m:+.2f}", va="center", ha="left", fontsize=6.6,
                     color=INK, fontweight="bold" if sig else "normal")
            n = w + l + t
            axw.barh(y, 100 * w / n, color=C[key], hatch=H[key], edgecolor=SURF,
                     linewidth=0.5, height=0.56, zorder=3)
            axw.barh(y, 100 * l / n, left=100 * w / n, color=LOSS, height=0.56, zorder=3, linewidth=0)
            axw.barh(y, 100 * t / n, left=100 * (w + l) / n, color=TIE, height=0.56, zorder=3, linewidth=0)
            axw.text(104, y, f"{w}/{l}/{t}", va="center", ha="left", fontsize=6.0, color=INK2)
        axf.axvline(0, color=INK2, linewidth=0.9, zorder=2)
        axf.set_yticks(ys); axf.set_yticklabels([d[0] for d in data], fontsize=7, color=INK2)
        axf.set_ylim(-0.7, len(data) - 0.3); axf.set_xlim(-9, 30)
        axf.set_xticks([-5, 0, 5, 10, 15, 20])
        axf.set_xlabel("gain vs. no constraint (95% CI)", color=INK, fontsize=6.8, labelpad=1)
        p1, p2 = axf.get_position(), axw.get_position()
        fig.text((p1.x0 + p2.x1) / 2, p1.y1 + 0.035, title, ha="center", va="bottom",
                 fontsize=8, fontweight="bold", color=INK)
        recede(axf, axis="x")
        axw.set_xlim(0, 168); axw.set_xticks([0, 50, 100]); axw.set_xticklabels(["0", "50", "100%"])
        axw.tick_params(axis="y", left=False, labelleft=False)
        axw.set_xlabel("W / L / T", color=INK, fontsize=6.8, labelpad=1)
        recede(axw, axis="x")
        for sp in ("left",):
            axw.spines[sp].set_visible(False)
    save(fig, out, "fig_g1_matched")


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
def fig_mechanism_rows(out: str) -> None:
    from matplotlib import gridspec
    # (label, mask, msg, static, score, gain, lo, hi, viol_num, viol_den, color key)
    rows = [("no enforcement", 0, 0, 0, 45.72,  0.00,  None,  None, 7, 16, "wo"),
            ("masking only",   1, 0, 0, 47.10,  1.38, -6.37,  9.42, 0, 16, "synth"),
            ("message only",   0, 1, 0, 51.37,  5.65, -1.35, 12.75, 6, 16, "prompt"),
            ("full MetaAct",   1, 1, 0, 54.35,  8.63,  1.35, 16.47, 0, 16, "oracle"),
            ("static prompt",  0, 0, 1, 40.60, -5.12, -11.33, 0.78, 7, 16, "prompt2")]
    fig = plt.figure(figsize=(6.9, 1.75))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.35, 3.2, 1.9], wspace=0.10)
    axm = fig.add_subplot(gs[0, 0]); axf = fig.add_subplot(gs[0, 1], sharey=axm); axv = fig.add_subplot(gs[0, 2], sharey=axm)
    ys = list(range(len(rows)))[::-1]
    cols = [("mask", 0.15), ("message", 0.50), ("text", 0.85)]
    for y, r in zip(ys, rows):
        for (cname, x), on in zip(cols, (r[1], r[2], r[3])):
            if on:
                axm.scatter([x], [y], s=34, color=INK, zorder=4)
            else:
                axm.plot([x - 0.035, x + 0.035], [y, y], color=GRID, linewidth=1.2, zorder=3)
    for cname, x in cols:
        axm.text(x, len(rows) - 0.45, cname, ha="center", va="bottom", fontsize=6.2, color=INK2)
    axm.set_xlim(0, 1); axm.set_ylim(-0.7, len(rows) - 0.3)
    axm.set_yticks(ys); axm.set_yticklabels([r[0] for r in rows], fontsize=7, color=INK2)
    axm.tick_params(axis="y", length=0); axm.set_xticks([])
    for sp in axm.spines.values():
        sp.set_visible(False)
    for y, r in zip(ys, rows):
        lab, m, lo, hi, key = r[0], r[5], r[6], r[7], r[10]
        if lo is None:
            axf.scatter([0], [y], s=34, color=SURF, edgecolor=INK2, linewidth=1.0, zorder=4)
            axf.text(1.0, y, f"reference, score {r[4]:.1f}", va="center", ha="left", fontsize=6.4, color=INK2, style="italic")
            continue
        sig = lo > 0
        axf.plot([lo, hi], [y, y], color=C[key], linewidth=2.2, solid_capstyle="round", zorder=3, alpha=1.0 if sig else 0.4)
        axf.scatter([m], [y], s=40, color=C[key] if sig else SURF, edgecolor=C[key], linewidth=1.2, zorder=4)
        axf.text(hi + 0.7, y, f"{m:+.2f}", va="center", ha="left", fontsize=6.6, color=INK, fontweight="bold" if sig else "normal")
    axf.axvline(0, color=INK2, linewidth=0.9, zorder=2)
    axf.set_xlim(-13, 27); axf.set_xticks([-10, -5, 0, 5, 10, 15, 20])
    axf.tick_params(axis="y", left=False, labelleft=False)
    axf.set_xlabel("score gain vs. no enforcement (95% CI)", color=INK, fontsize=6.8, labelpad=1)
    recede(axf, axis="x")
    for y, r in zip(ys, rows):
        v = r[8] / r[9]; key = r[10]
        if v > 0:
            axv.barh(y, 100 * v, color=C[key], hatch=H[key], edgecolor=SURF, linewidth=0.5, height=0.56, zorder=3)
        axv.text(100 * v + 2.5, y, f"{r[8]}/{r[9]}", va="center", ha="left", fontsize=6.2, color=INK2)
    axv.set_xlim(0, 75); axv.set_xticks([0, 25, 50]); axv.set_xticklabels(["0", "25", "50%"])
    axv.tick_params(axis="y", left=False, labelleft=False)
    axv.set_xlabel("episodes with a violation", color=INK, fontsize=6.8, labelpad=1)
    recede(axv, axis="x")
    axv.spines["left"].set_visible(False)
    p1, p2 = axm.get_position(), axv.get_position()
    fig.text((p1.x0 + p2.x1) / 2, p1.y1 + 0.035, "SciWorld, GPT-4.1-mini (60 paired episodes)",
             ha="center", va="bottom", fontsize=8, fontweight="bold", color=INK)
    save(fig, out, "fig_mechanism_rows")


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
def fig_mechanism_bars(out: str) -> None:
    from matplotlib import gridspec
    # (label, score, delta, lo, hi, viol_num, viol_den, color key)
    rows = [("no enforcement",           45.72,  None,  None,  None, 7, 16, "wo"),
            ("rule as static prompt",    40.60, -5.12, -11.33,  0.78, 7, 16, "prompt2"),
            ("trigger message only",     51.37,  5.65,  -1.35, 12.75, 6, 16, "prompt"),
            ("action masking only",      47.10,  1.38,  -6.37,  9.42, 0, 16, "synth"),
            ("masking + message (full)", 54.35,  8.63,   1.35, 16.47, 0, 16, "oracle")]
    fig = plt.figure(figsize=(6.9, 1.7))
    gs = gridspec.GridSpec(1, 2, width_ratios=[2.7, 1.7], wspace=0.10)
    axs = fig.add_subplot(gs[0, 0]); axv = fig.add_subplot(gs[0, 1], sharey=axs)
    ys = list(range(len(rows)))[::-1]
    base = rows[0][1]
    for y, (lab, sc, d, lo, hi, vn, vd, key) in zip(ys, rows):
        axs.barh(y, sc, color=C[key], hatch=H[key], edgecolor=SURF, linewidth=0.5, height=0.62, zorder=3)
        if d is None:
            txt = f"{sc:.1f}"
        else:
            sig = lo > 0
            txt = f"{sc:.1f}  ({d:+.2f}{'*' if sig else ''})"
        axs.text(sc + 1.2, y, txt, va="center", ha="left", fontsize=6.6, color=INK,
                 fontweight="bold" if (d is not None and lo > 0) else "normal")
        v = 100 * vn / vd
        if v > 0:
            axv.barh(y, v, color=C[key], hatch=H[key], edgecolor=SURF, linewidth=0.5, height=0.62, zorder=3)
        axv.text(v + 2.0, y, f"{vn}/{vd}", va="center", ha="left", fontsize=6.6, color=INK)
    axs.axvline(base, color=INK2, linewidth=0.9, linestyle=(0, (3, 2)), zorder=2)
    axs.text(base + 0.6, len(rows) - 0.55, "no-enforcement score", ha="left", va="bottom", fontsize=6.0,
             color=INK2, style="italic")
    axs.set_yticks(ys); axs.set_yticklabels([r[0] for r in rows], fontsize=7, color=INK2)
    axs.set_ylim(-0.7, len(rows) - 0.3); axs.set_xlim(0, 82); axs.set_xticks([0, 20, 40, 60])
    axs.set_xlabel("task score (0–100)", color=INK, fontsize=7.0, labelpad=1)
    recede(axs, axis="x")
    axv.set_xlim(0, 72); axv.set_xticks([0, 25, 50]); axv.set_xticklabels(["0", "25", "50%"])
    axv.tick_params(axis="y", left=False, labelleft=False)
    axv.set_xlabel("episodes with ≥1 violation", color=INK, fontsize=7.0, labelpad=1)
    recede(axv, axis="x"); axv.spines["left"].set_visible(False)
    p1, p2 = axs.get_position(), axv.get_position()
    fig.text((p1.x0 + p2.x1) / 2, p1.y1 + 0.035, "SciWorld, GPT-4.1-mini (60 paired episodes)",
             ha="center", va="bottom", fontsize=8, fontweight="bold", color=INK)
    save(fig, out, "fig_mechanism_bars")



def main() -> None:
    global EXT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../paper/fig")
    ap.add_argument("--png", action="store_true", help='Also write PNG versions of the figures')
    args = ap.parse_args()
    EXT = "png" if args.png else "pdf"
    out = args.out if os.path.isabs(args.out) else os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", args.out))
    os.makedirs(out, exist_ok=True)
    style()
    if args.png:
        plt.rcParams["figure.dpi"] = 200
    ROOT_ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    print(f"-> {out}")
    fig_motivation(out)
    fig_violation(out)
    fig_timing(out, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    fig_decomposition(out, ROOT_)
    fig_primitive_heat(out)
    fig_g1_forest(out)
    fig_coverage_variance(out)
    fig_abstention(out, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


if __name__ == "__main__":
    main()
