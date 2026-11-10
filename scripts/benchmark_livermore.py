"""Benchmark 1: per-flyover speed and slant-range measurement on real phone recordings (Livermore).

Data: P. Pathak, "Aeroplane data full analysis and raw files", Zenodo record 23424278
(https://zenodo.org/records/23424278), CC BY 4.0: 40 smartphone recordings of single aircraft passes
over Livermore, CA, each with audio.wav, a frequency-vs-time CSV, an ADS-B KML track and
final_results_40_cases.csv (per-pass truth).  Download and unpack it first (see plan.json
"data_preparation"); nothing from the download is executed.

For each pass and configuration the video method (legacy ``fit_event`` over the whole clip) and the new
method (``fit_flyover`` over the whole clip) measure speed and slant range.  Truth is read only after all
fits have finished.  PRIVACY: the recorder's coordinates are never reconstructed, stored or printed; the
KML tracks are not opened.  The plan is written before the first fit.
"""

import argparse
import csv
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from benchmark_common import (
    LEGACY_BAND,
    LEGACY_HARMONICS,
    NEW_METHOD,
    VIDEO_METHOD,
    git_head,
    peak_rss_mb,
    scrub,
    source_hashes,
    summary_stats,
    write_json,
)

from dopplertracker.detection import FlyoverOptions, fit_event, fit_flyover
from dopplertracker.signal import decode

CREDIT = {
    "dataset": "Aeroplane data full analysis and raw files",
    "author": "Praveen Pathak",
    "record": "https://zenodo.org/records/23424278",
    "doi_note": "Zenodo record 23424278",
    "license": "CC BY 4.0",
}
# Configurations are fixed here and in plan.json before any fit runs.
CONFIGS = {
    "default-band": {
        "spectrogram_band_hz": (40, 450),
        "video_band_hz": LEGACY_BAND,
        "new_band_hz": FlyoverOptions().band,
        "note": "Default 2048 Hz resample, 40-450 Hz band, default detector options.",
    },
    "wide-band": {
        "spectrogram_band_hz": (40, 1000),
        "video_band_hz": LEGACY_BAND,
        "new_band_hz": FlyoverOptions().band,
        "note": "Pre-registered wider spectrogram band; detector source-frequency bands unchanged.",
    },
    "wide-band-wide-f0": {
        "spectrogram_band_hz": (40, 1000),
        "video_band_hz": (60, 600),
        "new_band_hz": (60.0, 600.0),
        "note": (
            "Additional pre-registered configuration: wide spectrogram band and source-frequency search "
            "band widened to 60-600 Hz for both detectors, because the dataset's source frequencies "
            "reach about 340 Hz (above the default 300 Hz upper limit)."
        ),
    },
}
SAMPLE_RATE = 2048


def plan_document(args, cases):
    return {
        "benchmark": "livermore",
        "credit": CREDIT,
        "definitions": {"video_method": VIDEO_METHOD, "new_method": NEW_METHOD},
        "protocol": (
            "Per pass: decode audio.wav with dopplertracker.signal.decode (2048 Hz resample, 4 s window, "
            "0.5 s hop), whiten, then fit one pass over the whole clip. Video method: "
            f"fit_event(spec, whole clip, band, harmonics={LEGACY_HARMONICS}, seed=0, iterations=60). New "
            "method: fit_flyover(spec, whole clip, FlyoverOptions(band=...)); it never abstains, so z is "
            "reported and the fraction with z >= min_z (12) is given separately. Reported measurement is the "
            "fitted event's speed and slant distance. No refinement or location is attempted."
        ),
        "configurations": {
            k: {**v, "spectrogram_band_hz": list(v["spectrogram_band_hz"])} for k, v in CONFIGS.items()
        },
        "new_default_options": asdict(FlyoverOptions()),
        "data_preparation": (
            "Four zips and final_results_40_cases.csv downloaded from the Zenodo API with md5 checked against "
            "the record; unpacked with zipfile after verifying no member escapes the target directory; the HTML "
            "tool was not downloaded."
        ),
        "truth_columns": {
            "file": "final_results_40_cases.csv",
            "speed": "V_ADSB_at_closest_kmh / 3.6 (ADS-B ground speed at closest approach)",
            "horizontal_closest_approach_m": "L_ADSB_m",
            "height_above_recorder_m": (
                "H_ADSB_above_recorder_m (dataset's own definition: ADS-B geometric altitude, EGM96 MSL "
                "per altitude_basis column, minus recorder altitude)"
            ),
            "slant_range": "sqrt(L_ADSB_m^2 + H_ADSB_above_recorder_m^2), cross-checked against R_ADSB_m",
            "assumption": (
                "Heights are taken as the dataset states; no independent check of the recorder altitude "
                "reference. ADS-B ground speed differs from airspeed by the wind, which is not modelled."
            ),
            "closest_approach_time": (
                "The results CSV gives no absolute closest-approach time (only timing_difference_s, whose "
                "definition is not documented in the files used), so no closest-approach time error is "
                "reported; fitted CPA relative to clip start is stored per pass for reference only."
            ),
        },
        "privacy": "Recorder coordinates are not reconstructed, estimated, stored or printed; KML files are not read.",
        "passes": len(cases),
        "source_hashes": source_hashes(),
        "commit": git_head(),
    }


def load_cases(root):
    with open(root / "zips/final_results_40_cases.csv", newline="") as stream:
        table = list(csv.DictReader(stream))
    cases = []
    for row in table:
        folder = next((root / "raw").glob(f"V_*/{row['case']}"), None)
        if folder is None or not (folder / "audio.wav").exists():
            raise SystemExit(f"missing audio for {row['case']}")
        cases.append({"row": row, "audio": folder / "audio.wav"})
    return cases


def measure(spec, config):
    window = (float(spec.times[0]), float(spec.times[-1]))
    out = {}
    start = time.perf_counter()
    try:
        e = fit_event(spec, window, config["video_band_hz"], LEGACY_HARMONICS, seed=0, iterations=60)
        out["video"] = {"event": asdict(e), "error": None}
    except Exception as exc:
        out["video"] = {"event": None, "error": f"{type(exc).__name__}: {exc}"}
    out["video"]["seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    try:
        options = FlyoverOptions(band=tuple(config["new_band_hz"]))
        e = fit_flyover(spec, window, options)
        out["new"] = {"event": asdict(e), "error": None, "passes_min_z": bool(e.z >= options.min_z)}
    except Exception as exc:
        out["new"] = {"event": None, "error": f"{type(exc).__name__}: {exc}", "passes_min_z": False}
    out["new"]["seconds"] = time.perf_counter() - start
    return out


def evaluate(measurements, cases):
    """Truth is read here, after every fit has finished."""
    per_pass, collected = [], {}
    for case in cases:
        r = case["row"]
        speed = float(r["V_ADSB_at_closest_kmh"]) / 3.6
        horizontal, height = float(r["L_ADSB_m"]), float(r["H_ADSB_above_recorder_m"])
        slant = float(np.hypot(horizontal, height))
        if abs(slant - float(r["R_ADSB_m"])) > 0.5:
            raise ValueError(f"slant-range cross-check failed for {r['case']}")
        truth = {"speed_m_s": speed, "slant_m": slant, "horizontal_m": horizontal, "height_m": height}
        row = {"case": r["case"], "category": r["category"], "truth": truth, "fits": {}}
        for config, fits in measurements[r["case"]].items():
            row["fits"][config] = {}
            for method in ("video", "new"):
                fit = fits[method]
                event = fit["event"]
                entry = {"seconds": fit["seconds"], "error": fit["error"]}
                if event:
                    entry.update(
                        speed_m_s=event["speed"],
                        slant_m=event["distance"],
                        f0_hz=event["f0"],
                        cpa_s=event["cpa"],
                        speed_error_pct=100 * abs(event["speed"] - speed) / speed,
                        slant_error_pct=100 * abs(event["distance"] - slant) / slant,
                        z=event.get("z"),
                        score=event["score"],
                        passes_min_z=fit.get("passes_min_z"),
                    )
                row["fits"][config][method] = entry
                if event:
                    bucket = collected.setdefault((config, method), {"speed": [], "slant": [], "z": []})
                    bucket["speed"].append(entry["speed_error_pct"])
                    bucket["slant"].append(entry["slant_error_pct"])
                    bucket["z"].append(bool(fit.get("passes_min_z")))
        per_pass.append(row)
    summary = {}
    for (config, method), b in collected.items():
        summary.setdefault(config, {})[method] = {
            "passes_fitted": len(b["speed"]),
            "speed_abs_pct_error": summary_stats(b["speed"]),
            "slant_abs_pct_error": summary_stats(b["slant"]),
            "fraction_with_z_ge_min_z": float(np.mean(b["z"])) if method == "new" else None,
        }
    return per_pass, summary


def text_summary(summary, durations, n):
    lines = [
        "Benchmark 1: Livermore per-flyover measurement (Pathak, Zenodo 23424278, CC BY 4.0)",
        f"{n} passes; clip length min/median/max = {min(durations):.0f}/{np.median(durations):.0f}/"
        f"{max(durations):.0f} s",
        "Absolute percent error versus ADS-B ground speed and slant range (median / 90th percentile).",
        "",
        f"{'config':20s} {'method':6s} {'fitted':>6s} {'speed med':>9s} {'speed p90':>9s} "
        f"{'slant med':>9s} {'slant p90':>9s}",
    ]
    for config, methods in summary.items():
        for method, s in methods.items():
            lines.append(
                f"{config:20s} {method:6s} {s['passes_fitted']:6d} "
                f"{s['speed_abs_pct_error']['median']:9.1f} {s['speed_abs_pct_error']['p90']:9.1f} "
                f"{s['slant_abs_pct_error']['median']:9.1f} {s['slant_abs_pct_error']['p90']:9.1f}"
            )
    for config, methods in summary.items():
        if "new" in methods:
            lines.append(
                f"new method, {config}: z >= 12 on {methods['new']['fraction_with_z_ge_min_z']:.0%} of passes"
            )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data", default="data/livermore", help="Directory with zips/ and raw/ (see plan.json)"
    )
    parser.add_argument("--out", default="outputs/benchmarks/livermore")
    args = parser.parse_args()
    root, out = Path(args.data), Path(args.out)
    cases = load_cases(root)
    plan = plan_document(args, cases)
    write_json(out / "plan.json", plan)
    started = time.perf_counter()
    measurements, durations = {}, []
    for number, case in enumerate(cases, 1):
        measurements[case["row"]["case"]] = {}
        for name, config in CONFIGS.items():
            spec = decode(case["audio"], SAMPLE_RATE, band=config["spectrogram_band_hz"]).whiten()
            if name == "default-band":
                durations.append(float(spec.times[-1] - spec.times[0] + 4.0))
            measurements[case["row"]["case"]][name] = measure(spec, config)
        print(f"{number}/{len(cases)} {case['row']['case']}", flush=True)
    per_pass, summary = evaluate(measurements, cases)
    runtime = time.perf_counter() - started
    results = {
        "credit": CREDIT,
        "clip_seconds": {"min": min(durations), "median": float(np.median(durations)), "max": max(durations)},
        "summary": summary,
        "per_pass": per_pass,
        "runtime_s": runtime,
        "peak_rss_mb": peak_rss_mb(),
        "plan": plan,
    }
    write_json(out / "results.json", results)
    text = text_summary(summary, durations, len(cases))
    text += f"\nruntime {runtime:.0f} s, peak RSS {peak_rss_mb():.0f} MB\n"
    (out / "summary.txt").write_text(scrub(text))
    print(text)


if __name__ == "__main__":
    main()
