"""Benchmark 3: how much audio is needed (clip length).

The video says one location was found with about one minute of audio.  Part A refits the Oyster Bay
location with each flyover's window cut to +/-60, 30, 15 and 8 s around its automatically detected
closest approach (plus the detectors' own 120 s windows as reference), for the video method (legacy
events + brightness) and the new method (calibrated events + spline-linear and fused velocity), using the
protocol of scripts/compare_oyster_bay_autodetect.py.  Only the refinement window is cut; the events'
other parameters come from the whole-hour detection.  Part B repeats the cuts on synthetic scenes (dev seeds
0-4 only) with stress_benchmark.run_method.  Truth is read last.  The plan is written before the first fit.
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from benchmark_common import (
    FUSED,
    LEGACY_BAND,
    LEGACY_HARMONICS,
    LEGACY_TOP,
    NEW_METHOD,
    SPLINE_LINEAR,
    VIDEO_METHOD,
    OysterRefiner,
    cut_events,
    git_head,
    peak_rss_mb,
    scrub,
    slim,
    source_hashes,
    summary_stats,
    write_json,
)

from dopplertracker.detection import FlyoverOptions, detect, detect_flyovers, fit_event, load_events
from dopplertracker.evidence import assess_candidate
from dopplertracker.signal import Spectrogram
from dopplertracker.stress_benchmark import run_method
from dopplertracker.stress_scenes import stress_scene

WINDOWS_S = (60.0, 30.0, 15.0, 8.0)
SCENARIOS = ("clean", "adsb_noise", "rpm_drift", "realistic_combined")
SEEDS = (0, 1, 2, 3, 4)
SYNTHETIC_METHODS = {
    "video (brightness)": "brightness",
    "new (spline-linear)": "spline-linear",
    "new (fused)": "kalman-velocity-linear",
}
OYSTER_VIDEO = {"video (brightness)": "brightness"}
OYSTER_NEW = {
    "new (spline-linear)": SPLINE_LINEAR,
    "new (fused)": FUSED,
    "diagnostic: brightness on new events": "brightness",
}


def wkey(window):
    return window if window == "full" else str(int(window))


def plan_document(args, references):
    return {
        "benchmark": "clip-length",
        "definitions": {"video_method": VIDEO_METHOD, "new_method": NEW_METHOD},
        "windows_half_width_s": list(WINDOWS_S),
        "window_rule": (
            "Each event's window is replaced by (cpa - W, cpa + W), cpa being the event's own detected or "
            "scene-event closest approach; the rest of the event (f0, speed, distance, ranges) is unchanged, so "
            "only the audio the refiner and the evidence check see is cut. 'full' is the events' own window "
            "(120 s from the detectors; +/-45 s for synthetic scene events)."
        ),
        "oyster_bay": {
            "spectrogram": "data/oyster-bay/spectrogram.npz (the control hour), whitened",
            "video_detector": f"detect(spec, band={LEGACY_BAND}, window=120, stride=60, top={LEGACY_TOP}, harmonics={LEGACY_HARMONICS})",
            "new_detector": f"detect_flyovers(spec, FlyoverOptions(), top={args.top})",
            "new_options": asdict(FlyoverOptions()),
            "matching": f"events.json closest-approach times {references} within {args.match_seconds} s only",
            "protocol": "conditional refinement of scripts/compare_oyster_bay_autodetect.py at height -30 m, sound speed 343 m/s (primary condition only); calibration is redone for every cut",
            "video_hinted_supplement": "fit_event(spec, (t-60, t+60), band, harmonics, seed=0, iterations=60) around each known closest-approach time t, added because benchmark 2 showed the unhinted legacy top-10 missing a known flyover; brightness is then run on these events",
            "methods": [
                "video (brightness)",
                "video-hinted (brightness)",
                "new (spline-linear)",
                "new (fused)",
                "diagnostic: brightness on new events",
            ],
        },
        "synthetic": {
            "scenarios": list(SCENARIOS),
            "seeds": list(SEEDS),
            "seed_rule": "development seeds 0-4 only; seeds >= 100 are never used",
            "methods": SYNTHETIC_METHODS,
            "runner": "stress_benchmark.run_method(method, spec, events, tracks, candidate); evidence via assess_candidate",
            "error": "horizontal distance of the fitted position from the scene truth",
        },
        "source_hashes": source_hashes(),
        "commit": git_head(),
    }


def synthetic_part(progress):
    rows = []
    for scenario in SCENARIOS:
        for seed in SEEDS:
            scene = stress_scene(scenario, seed)
            spec, tracks, candidate = scene["spectrogram"], scene["tracks"], scene["candidate"]
            for window in ("full", *WINDOWS_S):
                events = scene["events"] if window == "full" else cut_events(scene["events"], window, spec)
                for label, method in SYNTHETIC_METHODS.items():
                    start = time.perf_counter()
                    row = {
                        "scenario": scenario,
                        "seed": seed,
                        "window": window,
                        "method": label,
                        "position": None,
                        "accepted": None,
                        "exception": None,
                    }
                    try:
                        result = run_method(method, spec, events, tracks, candidate)
                        evidence = assess_candidate(spec, events, tracks, result)
                        row.update(position=result["position"], accepted=bool(evidence["accepted"]))
                    except Exception as exc:
                        row["exception"] = f"{type(exc).__name__}: {exc}"
                    row["seconds"] = time.perf_counter() - start
                    row["_truth"] = scene["truth"]
                    rows.append(row)
            progress(f"{scenario} seed {seed}")
    return rows


def score_synthetic(rows):
    """Truth (stored on each row by the generator) is applied only here, after all fits."""
    for row in rows:
        truth = np.asarray(row.pop("_truth"), dtype=float)
        row["error_m"] = (
            None
            if row["position"] is None
            else float(np.linalg.norm(np.asarray(row["position"])[:2] - truth[:2]))
        )
    summary = {}
    for scope, selected in [("pooled", None), *((s, s) for s in SCENARIOS)]:
        for window in ("full", *WINDOWS_S):
            for label in SYNTHETIC_METHODS:
                group = [
                    r
                    for r in rows
                    if r["window"] == window
                    and r["method"] == label
                    and (selected is None or r["scenario"] == selected)
                ]
                stats = summary_stats([r["error_m"] for r in group])
                summary.setdefault(scope, {}).setdefault(wkey(window), {})[label] = {
                    **stats,
                    "attempts": len(group),
                    "exceptions": sum(r["exception"] is not None for r in group),
                    "accepted_fraction": float(np.mean([bool(r["accepted"]) for r in group])),
                    "within_100m_fraction": float(
                        np.mean([r["error_m"] is not None and r["error_m"] <= 100 for r in group])
                    ),
                }
    return summary


def oyster_part(args, directory, references, log):
    spec = Spectrogram.load(directory / "spectrogram.npz").whiten()
    video_events = detect(spec, LEGACY_BAND, 120.0, 60.0, LEGACY_TOP, LEGACY_HARMONICS)
    new_events = detect_flyovers(spec, FlyoverOptions(), top=args.top)

    def pick(events, strength):
        chosen = []
        for reference in references:
            nearby = [e for e in events if abs(e.cpa - reference) <= args.match_seconds]
            if not nearby:
                return None
            chosen.append(max(nearby, key=strength))
        return chosen

    # Supplement decided after benchmark 2 showed the unhinted legacy top-10 missing a known flyover: fit_event in
    # +/-60 s windows at the known times.
    hinted = [
        fit_event(spec, (r - 60.0, r + 60.0), LEGACY_BAND, LEGACY_HARMONICS, seed=0, iterations=60)
        for r in references
    ]
    detections = {
        "video": pick(video_events, lambda e: e.score),
        "video-hinted": hinted,
        "new": pick(new_events, lambda e: e.z),
    }
    refiner = OysterRefiner(directory, args.height, args.sound_speed)
    cells = []
    for label, methods in (
        ("video", OYSTER_VIDEO),
        ("video-hinted", {"video-hinted (brightness)": "brightness"}),
        ("new", OYSTER_NEW),
    ):
        chosen = detections[label]
        if chosen is None:
            log(f"{label}: a known flyover was not detected; skipped")
            continue
        for window in ("full", *WINDOWS_S):
            events = chosen if window == "full" else cut_events(chosen, window, spec)
            start = time.perf_counter()
            rows = refiner.run(spec, events, methods)
            for name, row in rows.items():
                cells.append(
                    {"window": window, "method": name, "events": [asdict(e) for e in events], **slim(row)}
                )
            log(f"oyster {label} window {window} done in {time.perf_counter() - start:.0f} s")
    return refiner, cells, {k: None if v is None else [asdict(e) for e in v] for k, v in detections.items()}


def text_summary(results):
    lines = [
        "Benchmark 3: clip length",
        "",
        "Oyster Bay (location error m / evidence accepted), window half-width:",
    ]
    windows = ["full", *[str(int(w)) for w in WINDOWS_S]]
    methods = list(dict.fromkeys(c["method"] for c in results["oyster_bay"]["cells"]))
    lines.append(f"{'method':40s}" + "".join(f"{w:>16s}" for w in windows))
    for method in methods:
        row = f"{method:40s}"
        for w in windows:
            cell = next(
                (
                    c
                    for c in results["oyster_bay"]["cells"]
                    if c["method"] == method and wkey(c["window"]) == w
                ),
                None,
            )
            if cell is None or cell["result"] is None:
                row += f"{'fail' if cell else 'n/a':>16s}"
            else:
                row += f"{cell['error_m']:10.0f} m {'Y' if cell['result']['accepted'] else 'N':>3s}"
        lines.append(row)
    lines += [
        "",
        "Synthetic dev seeds 0-4: median / p90 error (m) [accepted fraction], pooled over 4 scenarios x 5 seeds",
    ]
    lines.append(f"{'method':24s}" + "".join(f"{w:>24s}" for w in windows))
    summary = results["synthetic"]["summary"]["pooled"]
    for method in SYNTHETIC_METHODS:
        row = f"{method:24s}"
        for w in windows:
            c = summary[w][method]
            row += f"{c['median']:8.1f}/{c['p90']:8.1f} [{c['accepted_fraction']:.2f}]".rjust(24)
        lines.append(row)
    for scenario in SCENARIOS:
        lines += ["", f"  scenario {scenario}: median / p90 (m)"]
        for method in SYNTHETIC_METHODS:
            row = f"  {method:22s}"
            for w in windows:
                c = summary_for(results, scenario, w, method)
                row += ("n/a" if c["median"] is None else f"{c['median']:8.1f}/{c['p90']:8.1f}").rjust(24)
            lines.append(row)
    lines.append(f"\nruntime {results['runtime_s']:.0f} s, peak RSS {results['peak_rss_mb']:.0f} MB")
    return "\n".join(lines) + "\n"


def summary_for(results, scope, window, method):
    return results["synthetic"]["summary"][scope][window][method]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", default="data/oyster-bay")
    parser.add_argument("--out", default="outputs/benchmarks/clip-length")
    parser.add_argument("--match-seconds", type=float, default=20.0)
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--height", type=float, default=-30.0)
    parser.add_argument("--sound-speed", type=float, default=343.0)
    parser.add_argument("--skip-synthetic", action="store_true", help="Run only the Oyster Bay part")
    args = parser.parse_args()
    directory, out = Path(args.data), Path(args.out)
    references = [e.cpa for e in load_events([str(directory / "events.json")])]
    plan = plan_document(args, references)
    write_json(out / "plan.json", plan)
    started = time.perf_counter()

    def log(message):
        print(f"[{time.perf_counter() - started:7.0f} s] {message}", flush=True)

    refiner, cells, detections = oyster_part(args, directory, references, log)
    synthetic_rows = [] if args.skip_synthetic else synthetic_part(log)
    # Truth is read only now, after every fit has finished.
    truth = json.loads((directory / "published/provenance.json").read_text())["evaluation_truth"]
    for cell in cells:
        cell["error_m"] = refiner.error_m({"result": cell["result"]}, truth)
    results = {
        "plan": plan,
        "oyster_bay": {"detections": detections, "cells": cells},
        "synthetic": {
            "summary": score_synthetic(synthetic_rows) if synthetic_rows else {},
            "trials": synthetic_rows,
        },
        "runtime_s": time.perf_counter() - started,
        "peak_rss_mb": peak_rss_mb(),
    }
    write_json(out / "results.json", results)
    text = scrub(text_summary(results))
    (out / "summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
