from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import statistics as st
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

_spec = importlib.util.spec_from_file_location(
    "mf", os.path.join(ROOT, "scripts", "make_figures.py"))
_mf = importlib.util.module_from_spec(_spec)
_argv, sys.argv = sys.argv, ["make_figures.py"]
_spec.loader.exec_module(_mf)
sys.argv = _argv
C, H, INK, INK2, GRID, SURF = _mf.C, _mf.H, _mf.INK, _mf.INK2, _mf.GRID, _mf.SURF
style, recede = _mf.style, _mf.recede


def save(fig, out: str, name: str, ext: str) -> None:
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, f"{name}.{ext}")
    fig.savefig(p)
    plt.close(fig)
    print(f"  ✓ {os.path.basename(p)}")


def _need(path: str, what: str) -> bool:
    if os.path.exists(path):
        return True
    print(f"– skip: missing {what}({os.path.relpath(path, ROOT)})")
    return False


def _load(path: str):
    return json.load(open(path, encoding="utf-8"))


# ===========================================================================
# ===========================================================================
def fig_gate_calibration(out: str, ext: str) -> None:
    p = os.path.join(ROOT, "logs", "analysis", "exp03_gate_sciworld_wide.json")
    if not _need(p, "gate-calibration per-"):
        return
    rows = _load(p)
    acc = [r for r in rows if r["passed"]]
    rej = [r for r in rows if not r["passed"]]

    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.25),
                             gridspec_kw={"wspace": 0.42, "width_ratios": [1.15, 1.0, 0.95]})

    ax = axes[0]
    Js = sorted(r["J"] for r in rows)
    nb = 8
    edges = [Js[int(round(i * (len(Js) - 1) / nb))] for i in range(nb + 1)]
    edges[-1] += 1e-9
    cx, cy, cn = [], [], []
    for i in range(nb):
        g = [r for r in rows if edges[i] <= r["J"] < edges[i + 1]]
        if len(g) < 5:
            continue
        cx.append(st.mean(r["J"] for r in g))
        cy.append(100 * sum(r["harmful"] for r in g) / len(g))
        cn.append(len(g))
    xi = np.arange(len(cx))
    bars = ax.bar(xi, cy, 0.68, color=C["prompt"], hatch=H["prompt"], zorder=3,
                  edgecolor=SURF, linewidth=0.5)
    for rect, y0 in zip(bars, cy):
        ax.text(rect.get_x() + rect.get_width() / 2, y0 + 1.2, f"{y0:.0f}%",
                ha="center", va="bottom", fontsize=6, color=INK)
    ax.set_xticks(xi)
    ax.set_xticklabels([f"{v:+.2f}" for v, _ in zip(cx, cn)],
                       fontsize=5.6, color=INK2)
    ax.text(0.97, 0.95, f"n = {min(cn)}–{max(cn)} per bin", transform=ax.transAxes,
            ha="right", va="top", fontsize=5.6, color=INK2, style="italic")
    ax.set_ylim(0, max(cy) * 1.28)
    ax.set_xlabel("offline gate score $J(g)$, octile mean", color=INK, fontsize=7.2, labelpad=1)
    ax.set_ylabel("% harmful on held-out", color=INK, fontsize=7.2, labelpad=1)
    ax.set_title("(a) Gate score vs. harm", color=INK)
    recede(ax)

    ax = axes[1]
    for key, lab, col in (("J", r"$-J(g)$", C["synth"]),
                          ("eff", r"eff$(g)$", C["oracle"]),
                          ("ok", r"ok$(g)$", C["prompt2"])):
        sc = [(-r["J"] if key == "J" else r[key]) for r in rows]
        lb = [1 if r["harmful"] else 0 for r in rows]
        order = sorted(range(len(sc)), key=lambda i: -sc[i])
        P, N = sum(lb), len(lb) - sum(lb)
        tp = fp = 0
        xs, ys = [0.0], [0.0]
        for i in order:
            if lb[i]:
                tp += 1
            else:
                fp += 1
            xs.append(fp / N); ys.append(tp / P)
        a = float(np.trapezoid(ys, xs)) if hasattr(np, "trapezoid") else float(np.trapz(ys, xs))
        ax.plot(xs, ys, color=col, linewidth=1.5, zorder=3, label=f"{lab}  AUC {a:.3f}")
    ax.plot([0, 1], [0, 1], color=GRID, linewidth=0.9, zorder=2)
    ax.set_xlabel("false positive rate", color=INK, fontsize=7.2, labelpad=1)
    ax.set_ylabel("true positive rate", color=INK, fontsize=7.2, labelpad=1)
    ax.set_title("(b) Criterion ROC", color=INK)
    ax.legend(loc="lower right", fontsize=6.2)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    recede(ax)

    ax = axes[2]
    groups = [("accepted", acc, C["synth"], H["synth"]), ("rejected", rej, C["prompt"], H["prompt"])]
    x = np.arange(2); w = 0.36
    for k, (lab, g, col, hh) in enumerate(groups):
        vals = [100 * sum(r["harmful"] for r in g) / len(g),
                100 * sum(r["catastrophic"] for r in g) / len(g)]
        b = ax.bar(x + (k - 0.5) * w, vals, w, color=col, hatch=hh, zorder=3,
                   edgecolor=SURF, linewidth=0.5, label=f"{lab} (n={len(g)})")
        for rect, v in zip(b, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.5, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=6.2, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(["harmful", "catastrophic"], fontsize=7, color=INK2)
    ax.set_xlabel("failure mode", color=INK, fontsize=7.2, labelpad=1)
    ax.set_ylabel("% of specs (held-out replay)", color=INK, fontsize=7.2, labelpad=1)
    ax.set_title("(c) Harm by decision", color=INK)
    ax.set_ylim(0, 32)
    ax.legend(loc="upper center", ncol=1, fontsize=6.2, bbox_to_anchor=(0.5, 1.02))
    recede(ax)
    save(fig, out, "fig_gate_calibration", ext)



# ===========================================================================
# ===========================================================================
def fig_prune(out: str, ext: str) -> None:
    p = os.path.join(ROOT, "logs", "analysis", "exp08_prune_sciworld.json")
    if not _need(p, "prune"):
        return
    rows = _load(p)
    full = {r["task_type"]: r for r in rows if r["variant"] == "Full Union"}
    mini = {r["task_type"]: r for r in rows if r["variant"] == "Minimal Pruned"}
    ks = sorted(set(full) & set(mini))
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.35), gridspec_kw={"wspace": 0.36})

    ax = axes[0]
    ys = np.arange(len(ks))
    o = sorted(ks, key=lambda t: -full[t]["rules"])
    for y, t in zip(ys, o):
        ax.plot([mini[t]["rules"], full[t]["rules"]], [y, y], color=GRID,
                linewidth=1.4, zorder=2, solid_capstyle="round")
        ax.scatter([full[t]["rules"]], [y], s=22, color=C["oracle"], zorder=4,
                   edgecolor=SURF, linewidth=0.6)
        ax.scatter([mini[t]["rules"]], [y], s=22, color=C["prompt"], zorder=4,
                   edgecolor=SURF, linewidth=0.6)
    ax.set_yticks(ys)
    ax.set_yticklabels([t[:26] for t in o], fontsize=5.6, color=INK2)
    ax.set_xlabel("rules in specification", color=INK, fontsize=7.2, labelpad=1)
    ax.set_title("(a) greedy pruning against the gate", color=INK)
    ax.scatter([], [], s=22, color=C["oracle"], label="full union")
    ax.scatter([], [], s=22, color=C["prompt"], label="minimal pruned")
    ax.legend(loc="upper right", fontsize=6.2)
    recede(ax, axis="x")

    ax = axes[1]
    x = np.arange(2); w = 0.34
    for k, (lab, d, col, hh) in enumerate((("full union", full, C["oracle"], H["oracle"]),
                                           ("minimal pruned", mini, C["prompt"], H["prompt"]))):
        vals = [st.mean(d[t]["J"] for t in ks), st.mean(d[t]["held_cov"] for t in ks)]
        b = ax.bar(x + (k - 0.5) * w, vals, w, color=col, hatch=hh, zorder=3,
                   edgecolor=SURF, linewidth=0.5, label=lab)
        for rect, v in zip(b, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.012, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=6.2, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(["gate score $J$\n(train evidence)",
                        "episode coverage\n(held-out replay)"], fontsize=6.6, color=INK2)
    ax.set_title("(b) the gate cannot see what pruning costs", color=INK)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper left", fontsize=6.2, ncol=2, bbox_to_anchor=(0.0, 1.005))
    recede(ax)
    worst = min(ks, key=lambda t: mini[t]["held_cov"] - full[t]["held_cov"])
    fig.text(0.52, -0.06,
             f"worst case  {worst}:  {full[worst]['rules']}→{mini[worst]['rules']} rules, "
             f"held-out episode coverage {full[worst]['held_cov']:.2f}→{mini[worst]['held_cov']:.2f}",
             fontsize=6, color=INK2, style="italic", ha="center", va="top")
    save(fig, out, "fig_prune", ext)


# ===========================================================================
# ===========================================================================
def fig_backbone_transfer(out: str, ext: str) -> None:
    pts = {}
    for b in ("ws", "sw"):
        p = os.path.join(ROOT, "logs", "analysis", f"exp01_{b}_points.json")
        if os.path.exists(p):
            pts[b] = _load(p)
    if not pts:
        print("– skip: missing cross-backbone (run first scripts/exp01_cross_backbone.py)")
        return
    n_bb = max(len(v) for v in pts.values())
    fig, axes = plt.subplots(1, len(pts), figsize=(3.5 * len(pts), 2.5),
                             squeeze=False, gridspec_kw={"wspace": 0.34})
    for col, (b, rows) in enumerate(sorted(pts.items())):
        ax = axes[0][col]
        rows = sorted(rows, key=lambda r: r["compliance_act"])
        xs = [100 * r["compliance_act"] for r in rows]
        ys = [r["gain"] for r in rows]
        for r, x, y in zip(rows, xs, ys):
            sig = r["lo"] * r["hi"] > 0
            ax.plot([x, x], [r["lo"], r["hi"]], color=C["synth"], linewidth=1.8,
                    solid_capstyle="round", zorder=3, alpha=1.0 if sig else 0.4)
            ax.scatter([x], [y], s=46, color=C["synth"], edgecolor=SURF,
                       linewidth=0.9, zorder=4)
        for i, (r, x, y) in enumerate(zip(rows, xs, ys)):
            ha = "left" if i == 0 else ("right" if i == len(rows) - 1 else "center")
            dx = 6 if ha == "left" else (-6 if ha == "right" else 0)
            ax.annotate(r["backbone"], (x, y), fontsize=6, color=INK2,
                        xytext=(dx, 9), textcoords="offset points", ha=ha)
        if len(rows) >= 3:
            k, m = np.polyfit(xs, ys, 1)
            xx = np.linspace(min(xs), max(xs), 20)
            ax.plot(xx, k * xx + m, color=INK2, linewidth=0.9, linestyle="--", zorder=2)
            rho = _mf_spearman(xs, ys)
            pex = 1.0 / math.factorial(len(rows)) if abs(rho + 1.0) < 1e-9 else float("nan")
            txt = r"Spearman $\rho$ = " + f"{rho:+.2f}"
            if pex == pex:
                txt += f"\nexact perm. $p$ = {pex:.3f}  (n={len(rows)})"
            ax.text(0.97, 0.95, txt, transform=ax.transAxes, ha="right", va="top",
                    fontsize=6.2, color=INK)
        else:
            ax.text(0.97, 0.95, f"{len(rows)} backbone(s)\n(ρ needs ≥3)",
                    transform=ax.transAxes, ha="right", va="top", fontsize=6.2,
                    color=INK2, style="italic")
        ax.axhline(0, color=INK2, linewidth=0.9, zorder=2)
        ax.set_xlabel("prompt-rule compliance (%)", color=INK, fontsize=7.2, labelpad=1)
        ax.set_ylabel("MetaAct − Prompt (score)", color=INK, fontsize=7.2, labelpad=1)
        ax.set_title("WebShop test100" if b == "ws" else "SciWorld test60", color=INK)
        recede(ax)
    print(f"(before has {n_bb} backbone prompt+MetaAct)")
    save(fig, out, "fig_backbone_transfer", ext)


def _mf_spearman(x, y):
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for pos, i in enumerate(o):
            r[i] = pos + 1.0
        return r
    rx, ry = rank(x), rank(y)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


# ===========================================================================
# ===========================================================================
def fig_online_evolution(out: str, ext: str, bench: str = "ws") -> None:
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from exp02_online_report import series_for
    got = series_for(bench)
    if "Online MetaAct" not in got:
        print(f"– skip: missing online-evolution {bench} in variant (logs/runs/exp02_{bench}_online/)")
        return
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.2), gridspec_kw={"wspace": 0.36})
    DISP = {"Static w/o": "no learning", "Prompt-Evolve": "textual lessons",
            "Online MetaAct": "MetaAct (online)", "Offline MetaAct": "MetaAct (offline)"}
    for arm, s in got.items():
        col = {"Static w/o": C["wo"], "Prompt-Evolve": C["prompt"],
               "Online MetaAct": C["synth"], "Offline MetaAct": C["oracle"]}.get(arm, INK2)
        axes[0].plot(s["idx"], s["roll_score"], color=col, linewidth=1.4, zorder=3,
                     label=DISP.get(arm, arm))
        axes[1].plot(s["idx"], s["roll_viol"], color=col, linewidth=1.4, zorder=3)
        if s.get("n_accepted"):
            axes[2].step(s["idx"], s["n_accepted"], color=col, linewidth=1.4,
                         where="post", zorder=3)
    axes[0].set_ylabel("rolling score (window 20)", color=INK, fontsize=7.2, labelpad=1)
    axes[0].set_title("(a) Task performance", color=INK)
    axes[0].legend(loc="lower right", fontsize=6)
    axes[1].set_ylabel("rolling violation rate", color=INK, fontsize=7.2, labelpad=1)
    axes[1].set_title("(b) Constraint violations", color=INK)
    axes[2].set_ylabel("# accepted constraints", color=INK, fontsize=7.2, labelpad=1)
    axes[2].set_title("(c) Constraints deployed", color=INK)
    for ax in axes:
        ax.set_xlabel("episode index", color=INK, fontsize=7.2, labelpad=1)
        recede(ax)
    save(fig, out, f"fig_online_evolution_{bench}", ext)




# ===========================================================================
# ===========================================================================
MECH = {
    "ws": {"dataset": "webshop", "cache": "logs/gear_cache/ws_synth.jsonl", "only": None,
           "arms": [("w/o", "glm_ws_wo"), ("message-only", "glm_ws_msgonly"),
                    ("mask-only", "glm_ws_maskonly"), ("full", "glm_ws_synth"),
                    ("static prompt", "glm_ws_prompt")]},
    "sw": {"dataset": "sciworld", "cache": "logs/gear_cache/sw_synth.jsonl",
           "only": ["ordered_once", "generic_deref"],
           "arms": [("w/o", "glm_sw_wo"), ("message-only", "glm_sw_msgonly"),
                    ("mask-only", "glm_sw_maskonly"), ("full", "glm_sw_synth"),
                    ("static prompt", "glm_sw_prompt")]},
}


def fig_mechanism_2x2(out: str, ext: str) -> None:
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from metaact.gear.cache import GearCache
    from metaact.gear.primitives import compile_spec
    from metaact.gear.replay import load_episode, replay
    panels = []
    for b, cfg in MECH.items():
        rows = {}
        for lab, rid in cfg["arms"]:
            f = os.path.join(ROOT, "logs", "runs", rid, "results.jsonl")
            if os.path.exists(f):
                rows[lab] = [json.loads(l) for l in open(f, encoding="utf-8")]
        if len(rows) < 4:
            continue
        c = GearCache(os.path.join(ROOT, cfg["cache"]))
        specs = {r["task_type"]: r["spec"] for r in c.rows if r.get("status") == "verified"}
        if cfg["only"]:
            keep = set(cfg["only"])
            specs = {tt: {**s, "constraints": cs} for tt, s in specs.items()
                     if (cs := [x for x in s.get("constraints", [])
                                if x.get("primitive") in keep])}
        guards = {tt: compile_spec(s) for tt, s in specs.items()}
        ids = set.intersection(*[{r["id"] for r in v} for v in rows.values()])
        stat = {}
        for lab, rs in rows.items():
            rid = dict(cfg["arms"])[lab]
            sel = [r for r in rs if r["id"] in ids]
            nv = nseen = 0
            for r in sel:
                g = guards.get(r.get("task_type", ""))
                tp = os.path.join(ROOT, "logs", "runs", rid, "traj",
                                  r["id"].replace("/", "_") + ".nodes.jsonl")
                if g is None or not os.path.exists(tp):
                    continue
                nseen += 1
                if any(z["blocked"] for z in replay(g, load_episode(tp), cfg["dataset"])):
                    nv += 1
            stat[lab] = (st.mean(r["score"] for r in sel),
                         nv / nseen if nseen else float("nan"))
        panels.append((b, len(ids), stat))
    if not panels:
        print("– skip:mechanism-2x2 message-only / mask-only variant run")
        return
    order = ["w/o", "message-only", "mask-only", "full", "static prompt"]
    col = {"w/o": C["wo"], "message-only": C["prompt"], "mask-only": C["synth"],
           "full": C["oracle"], "static prompt": C["prompt2"]}
    hh = {"w/o": H["wo"], "message-only": H["prompt"], "mask-only": H["synth"],
          "full": H["oracle"], "static prompt": H["prompt2"]}
    fig, axes = plt.subplots(1, 2 * len(panels), figsize=(3.6 * len(panels), 2.4),
                             squeeze=False, gridspec_kw={"wspace": 0.5})
    for k, (b, n, stat) in enumerate(panels):
        labs = [o for o in order if o in stat]
        for j, (metric, idx, ylab) in enumerate(
                ((f"score ({'WebShop' if b == 'ws' else 'SciWorld'}, n={n})", 0, "score"),
                 ("episode violation rate", 1, "rate"))):
            ax = axes[0][2 * k + j]
            vals = [stat[o][idx] for o in labs]
            good = [v for v in vals if v == v]
            for i, o in enumerate(labs):
                ax.bar(i, stat[o][idx], 0.66, color=col[o], hatch=hh[o], zorder=3,
                       edgecolor=SURF, linewidth=0.5)
                if stat[o][idx] == stat[o][idx]:
                    ax.text(i, stat[o][idx] + max(good) * 0.03,
                            f"{stat[o][idx]:.2f}" if idx else f"{stat[o][idx]:.1f}",
                            ha="center", va="bottom", fontsize=6, color=INK)
            ax.set_ylim(0, (max(good) or 1) * 1.30)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, fontsize=5.6, color=INK2, rotation=38, ha="right")
            ax.set_title(metric, color=INK, fontsize=7.6)
            recede(ax)
    save(fig, out, "fig_mechanism_2x2", ext)


# ===========================================================================
# textcraft  TextCraft deep dive
# ===========================================================================
def fig_textcraft(out: str, ext: str) -> None:
    p = os.path.join(ROOT, "logs", "analysis", "exp05_textcraft.json")
    if not _need(p, "textcraft (run first exp05_textcraft.py)"):
        return
    d = _load(p)
    arms = d["arms"]
    order = [a for a in ("act-only (no constraint)", "MetaAct-oracle",
                         "MetaAct-synth v6") if a in arms]
    short = {"act-only (no constraint)": "no constraints",
             "MetaAct-oracle": "oracle",
             "MetaAct-synth v6": "synth"}
    colmap = {"act-only (no constraint)": C["wo"], "MetaAct-oracle": C["oracle"]}
    hatmap = {"act-only (no constraint)": H["wo"], "MetaAct-oracle": H["oracle"]}
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.35),
                             gridspec_kw={"wspace": 0.42, "width_ratios": [1.0, 1.0, 1.15]})

    ax = axes[0]
    vals = [arms[a]["score"] for a in order]
    for i, a in enumerate(order):
        ax.bar(i, arms[a]["score"], 0.66, color=colmap.get(a, C["synth"]),
               hatch=hatmap.get(a, H["synth"]), zorder=3, edgecolor=SURF, linewidth=0.5)
        ax.text(i, arms[a]["score"] + 1.5, f"{arms[a]['score']:.1f}", ha="center",
                va="bottom", fontsize=6, color=INK)
    ax.axhline(arms[order[0]]["score"], color=C["wo"], linewidth=0.8,
               linestyle="--", zorder=2)
    ax.set_ylim(0, max(vals) * 1.22)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([short[a] for a in order], fontsize=5.8, color=INK2,
                       rotation=38, ha="right")
    ax.set_ylabel("task score (0-100)", color=INK, fontsize=7.2, labelpad=1)
    ax.set_xlabel("constraint source", color=INK, fontsize=7.2, labelpad=1)
    ax.set_title("(a) Task score", color=INK)
    recede(ax)

    ax = axes[1]
    sr = [arms[a]["sr"] for a in order]
    for i, a in enumerate(order):
        ax.bar(i, arms[a]["sr"], 0.66, color=colmap.get(a, C["synth"]),
               hatch=hatmap.get(a, H["synth"]), zorder=3, edgecolor=SURF, linewidth=0.5)
        ax.text(i, arms[a]["sr"] + 0.02, f"{arms[a]['sr']:.2f}", ha="center",
                va="bottom", fontsize=6, color=INK)
    ax.set_ylim(0, max(sr) * 1.22)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([short[a] for a in order], fontsize=5.8, color=INK2,
                       rotation=38, ha="right")
    ax.set_ylabel("success rate", color=INK, fontsize=7.2, labelpad=1)
    ax.set_xlabel("constraint source", color=INK, fontsize=7.2, labelpad=1)
    ax.set_title("(b) Success rate", color=INK)
    recede(ax)

    ax = axes[2]
    top = d.get("per_task_top", [])[:8]
    ys = np.arange(len(top))[::-1]
    for y, (t, v) in zip(ys, top):
        ax.barh(y, v, 0.62, color=C["synth"], hatch=H["synth"], zorder=3,
                edgecolor=SURF, linewidth=0.5)
        ax.text(v + 1.5, y, f"{v:+.0f}", va="center", ha="left", fontsize=6, color=INK)
    ax.set_yticks(ys); ax.set_yticklabels([t[:20] for t, _ in top], fontsize=5.8,
                                          color=INK2)
    ax.axvline(0, color=INK2, linewidth=0.9, zorder=2)
    ax.set_xlim(0, max(v for _, v in top) * 1.22 if top else 1)
    ax.set_xlabel("synth − oracle (score)", color=INK, fontsize=7.2, labelpad=1)
    ax.set_title("(c) Per-task advantage", color=INK)
    recede(ax, axis="x")
    save(fig, out, "fig_textcraft", ext)


FIGS = {
    "gate_calibration": fig_gate_calibration,
    "prune": fig_prune,
    "backbone_transfer": fig_backbone_transfer,
    "online_evolution": lambda o, e: [fig_online_evolution(o, e, b) for b in ("ws", "sw")],
    "mechanism_2x2": fig_mechanism_2x2,
    "textcraft": fig_textcraft,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "..", "paper", "fig"))
    ap.add_argument("--png", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, choices=list(FIGS))
    args = ap.parse_args()
    ext = "png" if args.png else "pdf"
    style()
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    print(f"[figs] -> {out}")
    for name, fn in FIGS.items():
        if args.only and name not in args.only:
            continue
        try:
            fn(out, ext)
        except Exception as e:
            print(f"  ✗ {name}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
