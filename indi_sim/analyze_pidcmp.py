#!/usr/bin/env python3
"""P7-1 decision 2026-10-29 item 3: fair PID baseline. PID default gains (airframe 4024) vs PID autotuned (4025,
PX4 mc_autotune_attitude_control on x500_arm) vs INDI, x500_arm, EV 1 cm, MG996R servo model.

    python3 analyze_pidcmp.py logs/p71c3_*.ulg [--out results/p71c3_pidcmp] -> <out>.json, <out>.md, <out>.png

Runs: aerial_manip_ws tools/run_p71_campaign.sh pidcmp, tags <prefix>_<scenario>_<ctrl>, ctrl pid_def / pid_at / indi.
Attitude error = setpoint vs estimate per axis (analyze_flight.attitude_error); "att err max" = largest |roll| or
|pitch| error in the window [deg]. Position = PX4 SITL ground truth; "xy max" = largest horizontal distance from the
truth mean over the 1 s before the window (hover: the window mean). Recovery = time until the attitude error stays
within +-0.5 deg on all axes (analyze_disturbance.settle_time), None if never in the window.
  hover    [hover_settled + 1 s, + 15 s]: att err max / rms, xy max
  reach    reach_slow (hold 2 s, out 2 s, hold 5 s, home 2 s, hold 3 s) [scenario_start, scenario_end]: att err max,
           xy max, recovery after the move out (from start + 4 s) and after the move home (from start + 11 s)
  disturb  per IndiDisturbance event (analyze_disturbance.event_metrics, window to the next event / end + 4 s):
           step 0.74 N m 5 s roll / pitch: att err max, recovery on (with the torque) and off (after its removal),
           xy max; sine 0.5 Hz 8 s: att err max, rms, xy max, recovery off
  pick     [over_table, pick_done]: att err max, xy max; success (analyze_phase6c.pick_run: ball home <= 2 cm, no
           table contact, no flip)
Statistics per main metric, each PID group vs INDI and PID default vs PID autotuned: Welch t-test and Mann-Whitney U
(two sided, scipy). With n = 5 per group the smallest possible Mann-Whitney p is 0.008.
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

import analyze_flight as af
from analyze_disturbance import event_metrics, events_of, settle_time
from analyze_phase6b import mission

CTRLS = ["pid_def", "pid_at", "indi"]
LABEL = {"pid_def": "PID mặc định", "pid_at": "PID autotune", "indi": "INDI"}
COLOR = {"pid_def": "#8a8a8a", "pid_at": "#d9822b", "indi": "#1f5fa8"}
PAIRS = [("pid_def", "indi"), ("pid_at", "indi"), ("pid_def", "pid_at")]


def ev_t(js, name):
    return next((e["t"] for e in js["events"] if e.get("event") == name), None)


def att_max(d, t0, t1):
    m = (d["t_att"] >= t0) & (d["t_att"] < t1)
    e = np.degrees(d["att_err"][:2, m])
    return float(np.max(np.abs(e))), float(np.sqrt(np.mean(np.sum(e ** 2, axis=0))))


def xy_max(d, t0, t1, ref=None):
    tg = d["t_gt"]
    w = (tg >= t0) & (tg < t1)
    if ref is None:
        b = (tg >= t0 - 1.0) & (tg < t0)
        ref = d["pos_gt"][:2, b].mean(axis=1) if b.sum() > 3 else d["pos_gt"][:2, w].mean(axis=1)
    p = d["pos_gt"][:2, w] - np.asarray(ref)[:, None]
    return float(np.max(np.hypot(p[0], p[1])))


def run(ulg):
    name = Path(ulg).stem
    m = re.match(r"(.+)_(hover|reach|disturb|pick)_(pid_def|pid_at|pid_p\d+|indi)_\d{8}_\d{6}$", name)
    if not m:
        return None
    sc, ctl = m.group(2), m.group(3)
    js = mission(ulg)
    out = {"name": name, "scenario": sc, "ctrl": ctl, "landed_on_stand": js.get("landed_on_stand"),
           "error": js.get("error")}
    d = af.load(ulg)
    d["att_err"] = af.attitude_error(d)
    off = d["t0_us"] * 1e-6  # mission / event times are sim time = ULog time; af.load: s from the log start
    err_deg = np.degrees(d["att_err"])
    if sc == "hover":
        t0 = ev_t(js, "hover_settled") or ev_t(js, "hover_not_settled") or ev_t(js, "airborne")
        t0 = t0 - off + 1.0
        t1 = t0 + 15.0
        out["att_err_max"], out["att_err_rms"] = att_max(d, t0, t1)
        w = (d["t_gt"] >= t0) & (d["t_gt"] < t1)
        out["xy_max"] = xy_max(d, t0, t1, ref=d["pos_gt"][:2, w].mean(axis=1))
    elif sc == "reach":
        if ev_t(js, "scenario_start") is None or ev_t(js, "scenario_end") is None:
            out["error"] = out.get("error") or "no scenario window"  # failed run (reported, no metrics)
            return out
        t0, t1 = ev_t(js, "scenario_start") - off, ev_t(js, "scenario_end") - off
        out["att_err_max"], out["att_err_rms"] = att_max(d, t0, t1)
        out["xy_max"] = xy_max(d, t0, t1)
        out["recovery_out"] = settle_time(d["t_att"], err_deg, t0 + 4.0, t0 + 9.0)
        out["recovery_home"] = settle_time(d["t_att"], err_deg, t0 + 11.0, t1)
    elif sc == "disturb":
        d["t0_offset"] = off
        evs = events_of(ulg)
        out["events"] = {}
        for k, ev in enumerate(evs):
            t_next = evs[k + 1]["t0"] - off if k + 1 < len(evs) else ev["t1"] - off + 4.0
            em = event_metrics(d, ev, t_next, ctl == "indi")
            label = ev["label"].replace("manip_high_", "")
            t0, t1 = ev["t0"] - off, min(t_next, ev["t1"] - off + 4.0)
            a_max, a_rms = att_max(d, t0, t1)
            out["events"][label] = {"att_err_max": a_max, "att_err_rms": a_rms,
                                    "xy_max": em.get("pos_dev_max_m", [None])[0],
                                    "recovery_on": em.get("recovery_during_s"),
                                    "recovery_off": em.get("recovery_after_s"),
                                    "motor_sat": em.get("motor_sat_frac")}
    elif sc == "pick":
        t0, t1 = ev_t(js, "over_table"), ev_t(js, "pick_done")
        if t0 is not None and t1 is not None:
            out["att_err_max"], out["att_err_rms"] = att_max(d, t0 - off, t1 - off)
            out["xy_max"] = xy_max(d, t0 - off, t1 - off)
        try:
            from analyze_phase6c import pick_run
            pr = pick_run(ulg)
            out["success"], out["table_contacts"] = bool(pr["success"]), pr["table_contacts"]
            out["hits"] = sum(a.get("hit", False) for a in pr["attempts"])
            out["attempts"] = len(pr["attempts"])
        except Exception as e:  # noqa: BLE001
            out["success_error"] = str(e)
    return out


def metric_values(runs, sc, key):
    """{ctrl: [values]} for scenario sc; key "event/metric" for disturb"""
    out = {}
    for c in CTRLS:
        vals = []
        for r in runs:
            if r["scenario"] != sc or r["ctrl"] != c:
                continue
            if "/" in key:
                ev, k = key.split("/")
                vals.append((r.get("events") or {}).get(ev, {}).get(k))
            else:
                vals.append(r.get(key))
        out[c] = vals
    return out


def ms(v, f="{:.2f}"):
    x = [a for a in v if a is not None]
    if not v:
        return "–"
    if not x:
        return f"never ({len(v)}/{len(v)})"
    s = f.format(np.mean(x)) + (f" ± {f.format(np.std(x, ddof=1))}" if len(x) > 1 else "")
    return s + (f" (never {len(v) - len(x)}/{len(v)})" if len(x) < len(v) else "")


def test(a, b):
    a, b = [x for x in a if x is not None], [x for x in b if x is not None]
    if len(a) < 2 or len(b) < 2:
        return None
    w = stats.ttest_ind(a, b, equal_var=False)
    u = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {"welch_p": float(w.pvalue), "mw_p": float(u.pvalue), "ratio": float(np.mean(a) / np.mean(b))
            if np.mean(b) else None}


METRICS = [  # (scenario, key, label, unit, main)
    ("hover", "att_err_max", "hover: lệch attitude max", "°", True),
    ("hover", "att_err_rms", "hover: lệch attitude RMS", "°", False),
    ("hover", "xy_max", "hover: xy max", "cm", True),
    ("reach", "att_err_max", "reach_slow: lệch attitude max", "°", True),
    ("reach", "xy_max", "reach_slow: xy max", "cm", True),
    ("reach", "recovery_out", "reach_slow: hồi phục sau khi vươn ra", "s", True),
    ("reach", "recovery_home", "reach_slow: hồi phục sau khi về home", "s", True),
]
for ax in ("roll", "pitch"):
    METRICS += [
        ("disturb", f"{ax}_step/att_err_max", f"bước 0.74 N·m {ax}: lệch attitude max", "°", True),
        ("disturb", f"{ax}_step/recovery_on", f"bước {ax}: hồi phục khi còn mô-men", "s", True),
        ("disturb", f"{ax}_step/recovery_off", f"bước {ax}: hồi phục sau khi bỏ mô-men", "s", True),
        ("disturb", f"{ax}_step/xy_max", f"bước {ax}: xy max", "cm", True),
        ("disturb", f"{ax}_sin0.5/att_err_max", f"sin 0.5 Hz {ax}: lệch attitude max", "°", True),
        ("disturb", f"{ax}_sin0.5/att_err_rms", f"sin 0.5 Hz {ax}: lệch attitude RMS", "°", False),
        ("disturb", f"{ax}_sin0.5/xy_max", f"sin 0.5 Hz {ax}: xy max", "cm", True),
    ]
METRICS += [("pick", "att_err_max", "cửa sổ gắp: lệch attitude max", "°", True),
            ("pick", "xy_max", "cửa sổ gắp: xy max", "cm", True)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ulogs", nargs="+")
    ap.add_argument("--out", default="results/p71c3_pidcmp")
    ap.add_argument("--ctrls", default="pid_def,pid_at,indi",
                    help="groups in the table, e.g. pid_at,pid_p8,pid_p10,indi (pid_p<P>: 4025 with MC_ROLL/PITCH_P = P, "
                         "decision 2026-10-29 item 3); pairs: each vs indi, pid_at vs each pid_p<P>")
    a = ap.parse_args()
    global CTRLS, PAIRS
    if a.ctrls != "pid_def,pid_at,indi":
        CTRLS = a.ctrls.split(",")
        sweep = [c for c in CTRLS if c.startswith("pid_p")]
        for k, c in enumerate(sweep):
            LABEL[c] = f"PID autotune, P {c[5:]}"
            COLOR[c] = ("#b15928", "#6a3d9a", "#33a02c")[k % 3]
        PAIRS = [(c, "indi") for c in CTRLS if c != "indi" and "indi" in CTRLS] + \
                [("pid_at", c) for c in sweep if "pid_at" in CTRLS]
    runs = [r for r in (run(x) for x in a.ulogs) if r]
    out = Path(a.out)
    out.with_suffix(".json").write_text(json.dumps(runs, indent=1, default=float))
    n = defaultdict(int)
    for r in runs:
        n[(r["scenario"], r["ctrl"])] += 1
    lines = ["| chỉ số | " + " | ".join(LABEL[c] for c in CTRLS) + " | " +
             " | ".join(f"{LABEL[p]} vs {LABEL[q]}: Welch p / MW p" for p, q in PAIRS) + " |",
             "|---|" + "---|" * (len(CTRLS) + len(PAIRS))]
    tests = {}
    for sc, key, lab, unit, main_ in METRICS:
        v = metric_values(runs, sc, key)
        if not any(v.values()):
            continue
        scale = 100.0 if unit == "cm" else 1.0
        vs = {c: [x * scale if x is not None else None for x in v[c]] for c in CTRLS}
        f = "{:.1f}" if unit == "cm" else "{:.2f}"
        cells = [ms(vs[c], f) for c in CTRLS]
        tcells = []
        for p, q in PAIRS:
            t = test(vs[p], vs[q])
            tests[f"{sc}:{key}:{p}-{q}"] = t
            tcells.append("–" if t is None else f"{t['welch_p']:.3f} / {t['mw_p']:.3f}")
        lines.append(f"| {'**' + lab + '**' if main_ else lab} [{unit}] | " + " | ".join(cells) + " | "
                     + " | ".join(tcells) + " |")
    sc_n = sorted({r["scenario"] for r in runs})
    lines.append("")
    lines.append("n mỗi nhóm: " + "; ".join(f"{sc} " + " / ".join(f"{n[(sc, c)]}" for c in CTRLS) for sc in sc_n))
    pk = [r for r in runs if r["scenario"] == "pick"]
    if pk:
        lines.append("")
        lines.append("| cửa sổ gắp | " + " | ".join(LABEL[c] for c in CTRLS) + " |\n|---|---|---|---|")
        for k, lab in (("success", "thành công (bóng về home ≤ 2 cm, không chạm bàn, không lật)"),
                       ("table_contacts", "số lần tay chạm bàn (tổng)"), ("hits", "lần kẹp trúng / lần thử")):
            cells = []
            for c in CTRLS:
                rr = [r for r in pk if r["ctrl"] == c]
                if k == "success":
                    cells.append(f"{sum(bool(r.get('success')) for r in rr)}/{len(rr)}")
                elif k == "hits":
                    cells.append(f"{sum(r.get('hits', 0) for r in rr)}/{sum(r.get('attempts', 0) for r in rr)}")
                else:
                    cells.append(str(sum(r.get(k) or 0 for r in rr)))
            lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("| hạ trên đế | " + " | ".join(
        f"{LABEL[c]} {sum(bool(r['landed_on_stand']) for r in runs if r['ctrl'] == c)}/"
        f"{sum(r['ctrl'] == c for r in runs)}" for c in CTRLS) + " |")
    text = "\n".join(lines) + "\n"
    out.with_suffix(".md").write_text(text)
    Path(str(out) + "_tests.json").write_text(json.dumps(tests, indent=1))
    print(text)
    plot(runs, out.with_suffix(".png"))


def plot(runs, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("hover", "att_err_max", "hover\nlệch att. max [°]", 1),
              ("reach", "att_err_max", "reach_slow\nlệch att. max [°]", 1),
              ("disturb", "roll_step/att_err_max", "bước 0.74 N·m roll\nlệch att. max [°]", 1),
              ("disturb", "pitch_step/att_err_max", "bước 0.74 N·m pitch\nlệch att. max [°]", 1),
              ("disturb", "roll_sin0.5/att_err_max", "sin 0.5 Hz roll\nlệch att. max [°]", 1),
              ("pick", "att_err_max", "cửa sổ gắp\nlệch att. max [°]", 1),
              ("hover", "xy_max", "hover\nxy max [cm]", 100),
              ("reach", "xy_max", "reach_slow\nxy max [cm]", 100),
              ("disturb", "roll_step/xy_max", "bước roll\nxy max [cm]", 100),
              ("disturb", "roll_step/recovery_off", "bước roll: hồi phục\nsau khi bỏ [s]", 1),
              ("reach", "recovery_home", "reach_slow: hồi phục\nsau khi về home [s]", 1),
              ("pick", "xy_max", "cửa sổ gắp\nxy max [cm]", 100)]
    have = {r["scenario"] for r in runs}
    panels = [p for p in panels if p[0] in have]
    cols = (len(panels) + 1) // 2
    fig, axes = plt.subplots(2, cols, figsize=(2.7 * cols, 6.5), squeeze=False)
    rng = np.random.default_rng(0)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    for ax, (sc, key, title, scale) in zip(axes.flat, panels):
        v = metric_values(runs, sc, key)
        for i, c in enumerate(CTRLS):
            x = [y * scale for y in v[c] if y is not None]
            if x:
                ax.plot(i + rng.uniform(-0.12, 0.12, len(x)), x, "o", color=COLOR[c], ms=6, alpha=0.8)
                ax.hlines(np.mean(x), i - 0.25, i + 0.25, color=COLOR[c], lw=2)
            never = sum(y is None for y in v[c])
            if never:
                # no value: never settled, or the run failed (no scenario window)
                ax.annotate(f"no value {never}", (i, 0), textcoords="axes fraction",
                            xytext=(i / max(len(CTRLS) - 1, 1) * 0.8 + 0.02, 0.92),
                            fontsize=7, color=COLOR[c])
        ax.set_xticks(range(len(CTRLS)))
        ax.set_xticklabels([LABEL[c].replace(" ", "\n") for c in CTRLS], fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("x500_arm, EV 1 cm: " + " vs ".join(LABEL[c] for c in CTRLS) + " (điểm = lượt, vạch = trung bình)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(png, dpi=120)


if __name__ == "__main__":
    main()
