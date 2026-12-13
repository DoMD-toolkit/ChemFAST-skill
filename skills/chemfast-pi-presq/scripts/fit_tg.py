#!/usr/bin/env python3
"""Estimate Tg at 100 seconds and the VFT divergence temperature from accepted PreSQ windows."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from choose_q import saved_q
from pathlib import Path
from statistics import median

import numpy as np
from scipy.optimize import curve_fit


def read_windows(root):
    rows = []
    for path in sorted(root.glob("windows*/*/tau.txt")):
        window = float(path.parent.parent.name.removeprefix("windows"))
        temperature = float(path.parent.name)
        tau = float(path.read_text(encoding="utf-8").strip())
        if not (math.isfinite(temperature) and temperature > 0 and 0 < tau <= 10**window):
            raise ValueError(f"Invalid or unaccepted relaxation observation: {path}")
        rows.append((window, temperature, tau))
    if Counter(w for w, _, _ in rows) != {1.5: 8, 2.5: 8, 3: 8, 3.5: 8, 4: 4}:
        raise ValueError("Incomplete PreSQ windows, expected 8+8+8+8+4 accepted points")
    return rows


def fit_vft(rows):
    by_temperature = defaultdict(list)
    for _, temperature, tau in rows:
        by_temperature[temperature].append(tau)
    if len(by_temperature) < 5:
        raise ValueError("At least five distinct accepted temperatures are required")
    temperatures = np.array(sorted(by_temperature))
    logs = np.log([median(by_temperature[t]) for t in temperatures])
    if not np.all(np.isfinite(logs)) or np.ptp(logs) < math.log(10):
        raise ValueError("Accepted relaxation times must span at least one decade")

    def vft(temperature, log_tau0, strength_k, t0):
        return log_tau0 + strength_k / (temperature - t0)

    upper = float(temperatures[0]) - 1.0
    start = upper * 0.65
    strength = float(np.ptp(logs) / np.ptp(1 / (temperatures - start)))
    fit, covariance = curve_fit(vft, temperatures, logs,
                                p0=[float(np.max(logs) - strength / (temperatures[0] - start)),
                                    strength, start],
                                bounds=([-np.inf, 0, 0], [np.inf, np.inf, upper]),
                                maxfev=20000)
    if not np.all(np.isfinite(covariance)) or min(fit[2], upper - fit[2]) < 0.1:
        raise ValueError("The divergence temperature is poorly identified or at a fit bound")
    log_tau0, strength_k, t0 = map(float, fit)
    denominator = math.log(1e14) - log_tau0
    if denominator <= 0 or strength_k <= 0:
        raise ValueError("No physical VFT solution at 100 s")
    tg = t0 + strength_k / denominator
    return {"definition": "VFT tau(Tg) = 100 s", "tau_target_s": 100, "t0_k": t0,
            "tg_k": tg, "tg_c": tg - 273.15, "log_tau0_ps": log_tau0, "strength_k": strength_k,
            "log_tau_rmse": float(np.sqrt(np.mean((vft(temperatures, *fit) - logs)**2))),
            "t0_fit_standard_error_k": float(np.sqrt(covariance[2, 2])),
            "observations": len(rows), "distinct_temperatures": len(temperatures),
            "temperature_range_k": [float(temperatures[0]), float(temperatures[-1])]}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run_data", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    rows = read_windows(args.run_data)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "temperature_tau.csv").open("w", newline="", encoding="utf-8") as table:
        writer = csv.writer(table)
        writer.writerow(["window_log10_ps", "temperature_k", "tau_ps"])
        writer.writerows(rows)
    result = fit_vft(rows)
    result.update(q_nm_inv=saved_q(args.run_data), q_selection_temperature_K=800)
    target = args.output / "tg.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(target)
    print(f"Tg (100 s) = {result['tg_k']:.2f} K = {result['tg_c']:.2f} °C")


if __name__ == "__main__":
    main()
