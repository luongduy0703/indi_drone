#!/usr/bin/env python3
"""Takeoff hold release thresholds (run_phase5.sh g): f450 and the off-center payload.

    python3 summarize_takeoff.py [--prefix p5b]          -> results/<prefix>_takeoff.md

Groups (mean ± std over the repeats):
  default 0.3 / 0.15: the INDI flights of pulse, manip_low, manip_high (f450) and payload (f450_payload),
  vz<V>_dz<D>: <prefix>_takeoff[_payload]_vz<V>_dz<D>_r<i>_indi, PID reference: the PID flights of the same programs.
Torque before liftoff: max |vehicle_torque_setpoint| (normalized allocator units) in [liftoff - 4 s, liftoff].
Attitude error at liftoff: the vehicle tilts on the ground before the whole body is 1 cm up (payload).
"""

import argparse
import glob
import re
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
import analyze_flight as af  # noqa: E402
from analyze_disturbance import RESULTS_DIR, fmt  # noqa: E402


def flight_metrics(path):
    d = af.load(path)
    m = af.compute_metrics(d)
    if d["t_liftoff"] is not None:
        err = af.attitude_error(d)
        i = np.searchsorted(d["t_att"], d["t_liftoff"])
        m["att_err_at_liftoff_deg"] = [float(np.degrees(abs(err[k, i]))) for k in range(3)]
    return m


def group_of(stem, prefix):
    m = re.match(prefix + r"_(.+)_r\d+_(pid|indi)_\d{8}_\d{6}$", stem)
    if not m:
        return None
    program, ctrl = m.groups()
    t = re.match(r"(takeoff(?:_payload)?)_vz([\d.]+)_dz([\d.]+)$", program)
    if t:
        model = "payload" if t.group(1).endswith("payload") else "f450"
        return model, f"INDI VZ {t.group(2)} / DZ {t.group(3)}"
    if program in ("pulse", "manip_low", "manip_high"):
        model = "f450"
    elif program == "payload":
        model = "payload"
    else:
        return None
    return model, "INDI VZ 0.3 / DZ 0.15 (default)" if ctrl == "indi" else "PID"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prefix", default="p5b")
    args = parser.parse_args()
    groups = defaultdict(list)
    for path in sorted(glob.glob(f"logs/{args.prefix}_*_r*_*.ulg")):
        g = group_of(Path(path).stem, args.prefix)
        if g:
            groups[g].append(flight_metrics(path))
    lines = [f"# Takeoff hold release ({args.prefix})\n",
             "| model | config | n | torque sp max before liftoff r / p / y | att err at liftoff r / p [°] | "
             "takeoff att err max r / p [°] | hold release after liftoff [s] | release reason |",
             "|---|---|---|---|---|---|---|---|"]
    order = ["PID", "INDI VZ 0.3 / DZ 0.15 (default)", "INDI VZ 0.15 / DZ 0.08", "INDI VZ 0.1 / DZ 0.08"]
    for model in ("f450", "payload"):
        for cfg in order + sorted({c for m, c in groups if m == model} - set(order)):
            ms = [m for m in groups.get((model, cfg), []) if m.get("liftoff_s") is not None]
            if not ms:
                continue
            tq = " / ".join(fmt([m["torque_sp_max_before_liftoff"][i] for m in ms], 4) for i in range(3))
            at = " / ".join(fmt([m["att_err_at_liftoff_deg"][i] for m in ms]) for i in range(2))
            to = " / ".join(fmt([m["takeoff_att_err_max_deg"][i] for m in ms]) for i in range(2))
            rel = fmt([m.get("hold_release_after_liftoff_s") for m in ms if "hold_release_after_liftoff_s" in m], 3) \
                if cfg != "PID" else "–"
            reasons = defaultdict(int)
            for m in ms:
                if "takeoff_release_reason" in m:
                    reasons[m["takeoff_release_reason"]] += 1
            rs = ", ".join(f"{k} {v}" for k, v in sorted(reasons.items())) if cfg != "PID" else "–"
            lines.append(f"| {model} | {cfg} | {len(ms)} | {tq} | {at} | {to} | {rel} | {rs} |")
    text = "\n".join(lines) + "\n"
    (RESULTS_DIR / f"{args.prefix}_takeoff.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
