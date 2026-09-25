from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import statistics as st
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def _load_mod(name, fname):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(ROOT, "scripts", fname))
    mod = importlib.util.module_from_spec(spec)
    argv, sys.argv = sys.argv, [fname]
    spec.loader.exec_module(mod)
    sys.argv = argv
    return mod


_mf = _load_mod("mf", "make_figures.py")
_mfp = _load_mod("mfp", "make_figures_pending.py")
C, H, INK, INK2, GRID, SURF = _mf.C, _mf.H, _mf.INK, _mf.INK2, _mf.GRID, _mf.SURF
style, recede = _mf.style, _mf.recede

BOOT, SEED = 10000, 20260803
NOISE_FLOOR = {"sw": 10.58, "ws": 3.72}


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"),
                    dpi=400 if ext == "png" else None)
    plt.close(fig)
    print(f"  ✓ {name}.pdf / .png")


def _rows(rid):
    out = {}
    for r in rid.split("+"):
        p = os.path.join(ROOT, "logs", "runs", r, "results.jsonl")
        if not os.path.exists(p):
            return {}
        for l in open(p, encoding="utf-8"):
            d = json.loads(l)
            out[d["id"]] = d
    return out


def paired_ci(a, b, ids):
    d = [a[i]["score"] - b[i]["score"] for i in ids]
    rng = random.Random(SEED)
    bs = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(BOOT))
    return st.mean(d), bs[int(.025 * BOOT)], bs[int(.975 * BOOT)]


# ===========================================================================
# ===========================================================================
def fig_backbone(out):
    e1 = _load_mod("e1", "exp01_cross_backbone.py")
    cfg = e1.REG["sw"]
    order = ["DeepSeek-V4-flash", "GPT-4.1-mini", "Qwen3-8B"]
    arms = [("no constraints", "w/o", "wo"), ("prompt rule", "prompt", "prompt"),
            ("MetaAct", "metaact", "synth"), ("oracle", "oracle", "oracle")]
    data, gains = {}, {}
    for bb in order:
        m = cfg["backbones"][bb]
        got = {k: _rows(m[k]) for _, k, _ in arms}
        if any(len(v) < cfg["n_expect"] for v in got.values()):
            print(f"– skip cross-backbone:{bb} has variant incomplete")
            return
        ids = sorted(set.intersection(*[set(v) for v in got.values()]))
        data[bb] = {k: st.mean(got[k][i]["score"] for i in ids) for _, k, _ in arms}
        gains[bb] = paired_ci(got["metaact"], got["prompt"], ids)

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.5),
                             gridspec_kw={"wspace": 0.44, "width_ratios": [1.62, 1.0]})
    ax = axes[0]
    w, xs = 0.20, np.arange(len(order))
    for j, (lab, key, slot) in enumerate(arms):
        vals = [data[b][key] for b in order]
        ax.bar(xs + (j - 1.5) * w, vals, w, color=C[slot], hatch=H[slot], zorder=3,
               edgecolor=SURF, linewidth=0.5, label=lab)
        for x, v in zip(xs + (j - 1.5) * w, vals):
            ax.text(x, v + 0.8, f"{v:.1f}", ha="center", va="bottom",
                    fontsize=4.9, color=INK)
    ax.set_xticks(xs)
    ax.set_xticklabels(order, fontsize=6.6, color=INK2)
    ax.set_ylim(0, max(max(d.values()) for d in data.values()) * 1.34)
    ax.set_ylabel("task score (0-100)", color=INK, fontsize=7.2, labelpad=1)
    ax.set_xlabel("evaluation backbone", color=INK, fontsize=7.2, labelpad=1)
    ax.set_title("(a) Task score under each constraint condition", color=INK)
    ax.legend(loc="upper left", ncol=2, fontsize=5.8, columnspacing=1.0)
    recede(ax)

    ax = axes[1]
    ys = np.arange(len(order))[::-1]
    ax.axvspan(-NOISE_FLOOR["sw"], NOISE_FLOOR["sw"], color=GRID, alpha=.55, zorder=1)
    for y, bb in zip(ys, order):
        g, lo, hi = gains[bb]
        sig = lo * hi > 0
        ax.plot([lo, hi], [y, y], color=C["synth"], linewidth=1.9,
                solid_capstyle="round", zorder=3, alpha=1.0 if sig else 0.42)
        ax.scatter([g], [y], s=42, color=C["synth"], edgecolor=SURF,
                   linewidth=0.9, zorder=4)
        ax.text(hi + 0.7, y, f"{g:+.2f}" + (" *" if sig else ""), va="center",
                ha="left", fontsize=6.2, color=INK)
    ax.axvline(0, color=INK2, linewidth=0.9, zorder=2)
    ax.set_yticks(ys); ax.set_yticklabels(order, fontsize=6.6, color=INK2)
    ax.set_xlim(-16, 30)
    ax.set_xlabel("MetaAct − static prompt (paired, 95% CI)", color=INK,
                  fontsize=7.2, labelpad=1)
    ax.set_title("(b) Improvement of MetaAct over prompt rules", color=INK)
    ax.text(0.03, 0.44, "shaded band =\nSciWorld noise floor (10.58)",
            transform=ax.transAxes, ha="left", va="center", fontsize=5.6,
            color=INK2, style="italic")
    recede(ax, axis="x")
    save(fig, out, "fig_exp01_cross_backbone_twopanel")


def fig_backbone_merged(out):
    e1 = _load_mod("e1", "exp01_cross_backbone.py")
    cfg = e1.REG["sw"]
    order = ["DeepSeek-V4-flash", "GPT-4.1-mini", "Qwen3-8B"]
    arms = [("no constraints", "w/o", "wo"), ("prompt rule", "prompt", "prompt"),
            ("MetaAct", "metaact", "synth"), ("oracle", "oracle", "oracle")]
    data, gains = {}, {}
    for bb in order:
        m = cfg["backbones"][bb]
        got = {k: _rows(m[k]) for _, k, _ in arms}
        if any(len(v) < cfg["n_expect"] for v in got.values()):
            print(f"– skip cross-backbone:{bb} has variant incomplete")
            return
        ids = sorted(set.intersection(*[set(v) for v in got.values()]))
        data[bb] = {k: st.mean(got[k][i]["score"] for i in ids) for _, k, _ in arms}
        gains[bb] = paired_ci(got["metaact"], got["prompt"], ids)

    fig, ax = plt.subplots(figsize=(4.0, 2.3))
    w, STEP = 0.13, 0.62
    xs = np.arange(len(order)) * STEP
    for j, (lab, key, slot) in enumerate(arms):
        vals = [data[b][key] for b in order]
        ax.bar(xs + (j - 1.5) * w, vals, w, color=C[slot], hatch=H[slot], zorder=3,
               edgecolor=SURF, linewidth=0.5, label=lab)
        for x, v in zip(xs + (j - 1.5) * w, vals):
            ax.text(x, v + 0.7, f"{v:.1f}", ha="center", va="bottom",
                    fontsize=4.8, color=INK)
    x_p, x_m = xs + (1 - 1.5) * w, xs + (2 - 1.5) * w
    for i, bb in enumerate(order):
        g, lo, hi = gains[bb]
        top = max(data[bb]["prompt"], data[bb]["metaact"]) + 5.0
        ax.plot([x_p[i], x_p[i], x_m[i], x_m[i]],
                [top - 1.3, top, top, top - 1.3], color=INK2, linewidth=0.8, zorder=4)
        sig = lo * hi > 0
        ax.text((x_p[i] + x_m[i]) / 2, top + 0.8,
                f"$\\Delta$ = {g:+.2f}" + ("$^*$" if sig else ""),
                ha="center", va="bottom", fontsize=5.8,
                color=INK if sig else INK2)
    ax.set_xticks(xs)
    ax.set_xticklabels(order, fontsize=6.0, color=INK2)
    ax.set_xlim(-0.5 * STEP, (len(order) - 0.5) * STEP)
    ax.set_ylim(0, 72)
    ax.set_xlabel("evaluation backbone", color=INK, fontsize=7.2, labelpad=2)
    ax.set_ylabel("task score (0-100)", color=INK, fontsize=7.2, labelpad=1)
    ax.legend(loc="upper center", ncol=4, fontsize=5.6, columnspacing=0.9,
              handlelength=1.3, handletextpad=0.4, borderaxespad=0.25)
    recede(ax)
    save(fig, out, "fig_exp01_cross_backbone")


# ===========================================================================
# mechanism-2x2 Execution mechanism 2×2 —— SciWorld only
# ===========================================================================
def fig_mech2x2(out):
    from metaact.gear.cache import GearCache
    from metaact.gear.primitives import compile_spec
    from metaact.gear.replay import load_episode, replay
    arms = [("no enforcement", "g41m_sw_wo", "wo"),
            ("message only", "g41m_sw_msgonly", "prompt"),
            ("masking only", "g41m_sw_maskonly", "synth"),
            ("full MetaAct", "g41m_sw_synth", "oracle"),
            ("static prompt", "g41m_sw_prompt", "prompt2")]
    BASE = "no enforcement"
    got = {l: _rows(r) for l, r, _ in arms}
    if any(len(v) < 60 for v in got.values()):
        print("– skip mechanism-2x2: has variant incomplete")
        return
    ids = sorted(set.intersection(*[set(v) for v in got.values()]))
    cache = GearCache(os.path.join(ROOT, "logs/gear_cache/sw_synth.jsonl"))
    keep = {"ordered_once", "generic_deref"}
    guards = {}
    for r in cache.rows:
        if r.get("status") != "verified":
            continue
        cs = [x for x in r["spec"].get("constraints", []) if x.get("primitive") in keep]
        if not cs:
            continue
        guards[r["task_type"]] = compile_spec({**r["spec"], "constraints": cs})
    stat = {}
    for lab, rid, _ in arms:
        sc = st.mean(got[lab][i]["score"] for i in ids)
        nv = ns = 0
        for i in ids:
            g = guards.get(got[lab][i].get("task_type", ""))
            tp = os.path.join(ROOT, "logs", "runs", rid, "traj",
                              i.replace("/", "_") + ".nodes.jsonl")
            if g is None or not os.path.exists(tp):
                continue
            ns += 1
            nv += any(z["blocked"] for z in replay(g, load_episode(tp), "sciworld"))
        ci = paired_ci(got[lab], got[BASE], ids) if lab != BASE else None
        stat[lab] = (sc, nv / ns if ns else float("nan"), ci)

    labs = [l for l, _, _ in arms]
    slot = {l: s for l, _, s in arms}
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.5), gridspec_kw={"wspace": 0.30})
    ax = axes[0]
    for i, l in enumerate(labs):
        sc, _, ci = stat[l]
        ax.bar(i, sc, 0.66, color=C[slot[l]], hatch=H[slot[l]], zorder=3,
               edgecolor=SURF, linewidth=0.5)
        if ci:
            g, lo, hi = ci
            ax.errorbar(i, sc, yerr=[[sc - (stat[BASE][0] + lo)],
                                     [(stat[BASE][0] + hi) - sc]],
                        color=INK2, linewidth=0.9, capsize=2.2, zorder=4)
            ax.text(i, stat[BASE][0] + hi + 1.4, f"{g:+.2f}" + (" *" if lo * hi > 0 else ""),
                    ha="center", va="bottom", fontsize=5.8,
                    color=INK if lo * hi > 0 else INK2)

    ax.axhline(stat[BASE][0], color=C["wo"], linewidth=0.8, linestyle="--", zorder=2)
    ax.set_ylim(0, 78)
    ax.set_xticks(range(len(labs)))
    ax.set_xticklabels([f"{l}\n{stat[l][0]:.1f}" for l in labs], fontsize=5.8,
                       color=INK2, rotation=30, ha="right")
    ax.set_ylabel("task score (0-100)", color=INK, fontsize=7.2, labelpad=1)
    ax.set_xlabel("enforcement configuration", color=INK, fontsize=7.2, labelpad=1)
    ax.set_title("(a) Task score under each enforcement configuration", color=INK)
    recede(ax)

    ax = axes[1]
    for i, l in enumerate(labs):
        ax.bar(i, stat[l][1], 0.66, color=C[slot[l]], hatch=H[slot[l]], zorder=3,
               edgecolor=SURF, linewidth=0.5)
    ax.set_ylim(0, max(stat[l][1] for l in labs) * 1.28)
    ax.set_xticks(range(len(labs)))
    ax.set_xticklabels([f"{l}\n{stat[l][1]:.3f}" for l in labs], fontsize=5.8,
                       color=INK2, rotation=30, ha="right")
    ax.set_ylabel("episodes with ≥1 violation", color=INK, fontsize=7.2, labelpad=1)
    ax.set_xlabel("enforcement configuration", color=INK, fontsize=7.2, labelpad=1)
    ax.set_title("(b) Constraint violation rate", color=INK)
    recede(ax)
    save(fig, out, "fig_supabl01_mechanism_2x2_sw")


# ===========================================================================
# ===========================================================================
def fig_noisy(out):
    p = os.path.join(ROOT, "logs", "analysis", "exp10_noisy_evidence.json")
    if not os.path.exists(p):
        print("– skip noisy-evidence: missing exp10_noisy_evidence.json")
        return
    d = json.load(open(p, encoding="utf-8"))
    clean = next(r for r in d if r["mode"] == "clean")
    fam = [("label noise", "label", "prompt"), ("trajectory truncation", "trunc", "synth")]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), gridspec_kw={"wspace": 0.30})
    for j, (key, ylab, ttl) in enumerate(
            (("acc_rate", "acceptance rate", "(a) Gate acceptance rate"),
             ("harm_rate", "harmful rate", "(b) Harm among accepted"))):
        ax = axes[j]
        for lab, mode, slot in fam:
            rs = sorted([r for r in d if r["mode"] == mode], key=lambda r: r["rate"])
            xs = [0] + [100 * r["rate"] for r in rs]
            ys = [clean[key]] + [r[key] for r in rs]
            ax.plot(xs, ys, color=C[slot], linewidth=1.5, marker="o", markersize=3.4,
                    markeredgecolor=SURF, markeredgewidth=0.7, zorder=3, label=lab)
        ax.scatter([0], [clean[key]], s=44, color=C["wo"], edgecolor=SURF,
                   linewidth=0.9, zorder=5)
        ax.annotate("clean", (0, clean[key]), fontsize=5.8, color=INK2,
                    xytext=(3, 7), textcoords="offset points")
        ax.set_xlabel("evidence corruption (%)", color=INK, fontsize=7.2, labelpad=1)
        ax.set_ylabel(ylab, color=INK, fontsize=7.2, labelpad=1)
        ax.set_title(ttl, color=INK)
        ax.set_xlim(-2, 32)
        ax.set_ylim(0, max(clean[key], max(r[key] for r in d if "rate" in r)) * 1.30)
        if j == 0:
            ax.legend(loc="lower left", fontsize=6)
        else:
            worst = max(r[key] for r in d if r["mode"] == "label")
            ax.text(0.97, 0.06,
                    f"worst case: {clean[key]:.3f} → {worst:.3f}\n"
                    f"(absolute {worst - clean[key]:+.3f})",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=5.6,
                    color=INK2, style="italic")
        recede(ax)
    save(fig, out, "fig_exp10_noisy_evidence")


# ===========================================================================
# ===========================================================================
def fig_stress(out):
    p = os.path.join(ROOT, "logs", "analysis", "exp11_conflict.json")
    if not os.path.exists(p):
        print("– skip conflict: missing exp11_conflict.json")
        return
    d = json.load(open(p, encoding="utf-8"))
    base = next(r for r in d if r["kind"] == "self-only")
    fam = [("compatible", "synth", "disjoint scope"), ("overlapping", "prompt", "overlapping scope")]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), gridspec_kw={"wspace": 0.30})
    for j, (key, ylab, ttl) in enumerate(
            (("block", "action block rate",
              "(a) Action blocking vs. constraint set size"),
             ("dead", "episodes >50% blocked",
              "(b) Episode-level over-restriction"))):
        ax = axes[j]
        for lab, slot, disp in fam:
            rs = sorted([r for r in d if r["kind"] == lab], key=lambda r: r["rules"])
            ax.plot([base["rules"]] + [r["rules"] for r in rs],
                    [base[key]] + [r[key] for r in rs],
                    color=C[slot], linewidth=1.5, marker="o", markersize=3.4,
                    markeredgecolor=SURF, markeredgewidth=0.7, zorder=3, label=disp)
        ax.scatter([base["rules"]], [base[key]], s=44, color=C["wo"],
                   edgecolor=SURF, linewidth=0.9, zorder=5)
        ax.annotate("self-only", (base["rules"], base[key]), fontsize=5.8, color=INK2,
                    xytext=(4, -9), textcoords="offset points")
        ax.set_xlabel("constraints compiled together (avg. rules)", color=INK,
                      fontsize=7.2, labelpad=1)
        ax.set_ylabel(ylab, color=INK, fontsize=7.2, labelpad=1)
        ax.set_title(ttl, color=INK)
        ax.set_ylim(0, max(r[key] for r in d) * 1.32)
        if j == 0:
            ax.legend(loc="upper left", fontsize=6)
            ax.text(0.97, 0.06, "compile failure = 0.000 everywhere",
                    transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=5.8, color=INK, style="italic")
        recede(ax)
    save(fig, out, "fig_exp11_accumulation_stress")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    style()
    os.makedirs(a.out, exist_ok=True)
    print(":")
    for f in (fig_backbone_merged, fig_backbone, fig_mech2x2, fig_noisy, fig_stress):
        f(a.out)
    print("use make_figures_pending ():")
    for name, fn in (("fig_exp03_gate_calibration", _mfp.fig_gate_calibration),
                     ("fig_exp02_online_evolution_ws", _mfp.fig_online_evolution),
                     ("fig_exp05_textcraft", _mfp.fig_textcraft)):
        for ext in ("pdf", "png"):
            plt.rcParams["savefig.dpi"] = 400 if ext == "png" else "figure"
            fn(a.out, ext)
        plt.rcParams["savefig.dpi"] = "figure"
        for ext in ("pdf", "png"):
            src = {"fig_exp03_gate_calibration": "fig_gate_calibration",
                   "fig_exp02_online_evolution_ws": "fig_online_evolution_ws",
                   "fig_exp05_textcraft": "fig_textcraft"}[name]
            os.replace(os.path.join(a.out, f"{src}.{ext}"),
                       os.path.join(a.out, f"{name}.{ext}"))
        print(f"  ✓ {name}.pdf / .png")


if __name__ == "__main__":
    main()
