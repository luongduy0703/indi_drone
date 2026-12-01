"""Compare the INDI SITL flights of the v1.17 port with the v1.18 branch (same scenarios; the earlier runs were on gz_x500).

    python3 compare_port.py v117 v117geo v118    # log prefixes in logs/

Uses analyze_flight.load / compute_metrics of indi_sim (same metric definitions as the earlier reports).
mean +- std over the runs of each version.
"""
import glob
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import analyze_flight as af  # noqa: E402

LOGS = str(__import__("pathlib").Path(__file__).resolve().parent / "logs")


def metrics(pattern):
    out = []
    for f in sorted(glob.glob(f"{LOGS}/{pattern}_2026112*.ulg")):
        out.append(af.compute_metrics(af.load(f)))
    return out


def ms(values, digits=2):
    v = np.array([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return "-"
    return f"{v.mean():.{digits}f} ± {v.std():.{digits}f}" if len(v) > 1 else f"{v[0]:.{digits}f}"


def steps(ms_list, key, field):
    """per run mean of a step metric over the steps that start settled"""
    per_run = []
    for m in ms_list:
        vals = [s[field] for s in m[key] if s["settled_start"] and s[field] is not None]
        per_run.append(float(np.mean(vals)) if vals else None)
    return per_run


rows = []
for ver in sys.argv[1:] or ("v117", "v118"):
    hover = metrics(f"{ver}_indi_hover")
    rate = metrics(f"{ver}_indi_rate_doublet")
    dbl = metrics(f"{ver}_indi_doublet")
    sw = metrics(f"{ver}_switch_0101")
    allm = hover + rate + dbl + sw
    r = {"ver": ver, "n": (len(hover), len(rate), len(dbl), len(sw))}
    r["fault"] = sum(m.get("fault", False) for m in allm)
    r["delta_limited"] = sum(m.get("delta_limited_samples", 0) for m in allm)
    r["release"] = sorted({m.get("takeoff_release_reason", "-") for m in allm})
    for ax in ("roll", "pitch", "yaw"):
        r[f"hover_att_rms_{ax}"] = ms([m.get(f"hover_att_err_rms_deg_{ax}") for m in hover], 3)
    r["hover_motor_diff_rms"] = ms([np.mean(m["hover_motor_diff_rms"]) for m in hover if "hover_motor_diff_rms" in m], 5)
    r["rate_overshoot_pct"] = ms(steps(rate, "rate_steps", "overshoot_pct"), 1)
    r["rate_rise_ms"] = ms([None if v is None else v * 1e3 for v in steps(rate, "rate_steps", "rise_10_90_s")], 1)
    r["roll_overshoot_pct"] = ms(steps(dbl, "roll_steps", "overshoot_pct"), 1)
    r["roll_rise_ms"] = ms([None if v is None else v * 1e3 for v in steps(dbl, "roll_steps", "rise_10_90_s")], 1)
    r["takeoff_att_max_deg"] = ms([max(m["takeoff_att_err_max_deg"][:2]) for m in allm if "takeoff_att_err_max_deg" in m], 2)
    r["switches"] = [(s["to"], max(s["att_err_max_after_deg"][:2]), s["motor_jump_max"])
                     for m in sw for s in m.get("mode_switches", [])]
    rows.append(r)

keys = [k for k in rows[0] if k not in ("ver",)]
print("| metric | " + " | ".join(r["ver"] for r in rows) + " |")
print("|---|" + "---|" * len(rows))
for k in keys:
    print(f"| {k} | " + " | ".join(str(r[k]) for r in rows) + " |")
