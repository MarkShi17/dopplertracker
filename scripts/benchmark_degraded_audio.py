"""Benchmark 2: robustness to real-world audio degradation (Oyster Bay recording).

The video argues that phone calls and compressed audio still leak the location.  From
data/oyster-bay/recording.webm this makes degraded copies with ffmpeg into data/oyster-bay/degraded/
(telephone narrowband, Opus 16 kbit/s, MP3 64 kbit/s) and uses the original as control.  For each
condition, one at a time: spectrogram of the full hour, then both detectors with no hints.  The two known
flyovers (events.json closest-approach times only, matched within 20 s) are looked up; then conditional
refinement runs exactly as scripts/compare_oyster_bay_autodetect.py does (same shared coarse start and
calibration, published flight identities) with each condition's own automatic events: the video method
(legacy events + brightness) and the new method (calibrated events + spline-linear and fused velocity).
Truth is read last.  The plan is written before the first fit.
"""

import argparse
import gc
import json
import subprocess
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
    git_head,
    peak_rss_mb,
    scrub,
    slim,
    source_hashes,
    write_json,
)

from dopplertracker.detection import FlyoverOptions, detect, detect_flyovers, fit_event, load_events
from dopplertracker.physics import ideal_curve
from dopplertracker.scoring import ridge_contrast
from dopplertracker.signal import decode

FFMPEG_COMMON = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", "{src}", "-vn", "-ac", "1"]
# Settings fixed before any fit.  "control" decodes the original file directly.
CONDITIONS = {
    "control": {"file": None, "description": "Original recording.webm, no re-encoding."},
    "telephone": {
        "file": "telephone.wav",
        "description": (
            "Telephone narrowband: mono, 300-3400 Hz band-pass (two cascaded 2-pole high-pass at 300 Hz and "
            "one 2-pole low-pass at 3400 Hz, applied at the source rate), resampled to 8 kHz, G.711 mu-law."
        ),
        "ffmpeg_options": [
            "-af",
            "highpass=f=300:poles=2,highpass=f=300:poles=2,lowpass=f=3400:poles=2,aresample=8000",
            "-ar",
            "8000",
            "-c:a",
            "pcm_mulaw",
        ],
    },
    "opus16": {
        "file": "opus16.opus",
        "description": "Opus 16 kbit/s mono (libopus, default application and VBR).",
        "ffmpeg_options": ["-c:a", "libopus", "-b:a", "16k"],
    },
    "mp3-64": {
        "file": "mp3_64.mp3",
        "description": "MP3 64 kbit/s mono (libmp3lame, CBR).",
        "ffmpeg_options": ["-c:a", "libmp3lame", "-b:a", "64k"],
    },
}
HARMONICS_SHOWN = (1, 2, 3, 4)
HINT_S = 60.0
METHODS_VIDEO = {"brightness": "brightness"}
METHODS_NEW = {
    "spline-linear": SPLINE_LINEAR,
    "fused": FUSED,
    "brightness (diagnostic, new events)": "brightness",
}


def make_degraded(directory, name):
    spec = CONDITIONS[name]
    if spec["file"] is None:
        return directory / "recording.webm"
    target = directory / "degraded" / spec["file"]
    target.parent.mkdir(exist_ok=True)
    if not target.exists():
        command = [a.replace("{src}", str(directory / "recording.webm")) for a in FFMPEG_COMMON]
        subprocess.run([*command, *spec["ffmpeg_options"], str(target)], check=True, capture_output=True)
    return target


def locate(events, references, tolerance):
    """For each reference time, the highest-ranked-by-strength detection within tolerance; rank is its list index."""
    strength = (lambda e: e.z) if events and events[0].z is not None else (lambda e: e.score)
    found = []
    for reference in references:
        nearby = [(rank, e) for rank, e in enumerate(events, 1) if abs(e.cpa - reference) <= tolerance]
        if not nearby:
            found.append(None)
            continue
        rank, event = max(nearby, key=lambda item: strength(item[1]))
        found.append(
            {
                "rank": rank,
                "of": len(events),
                "score_or_z": float(strength(event)),
                "cpa": event.cpa,
                "f0": event.f0,
                "speed": event.speed,
                "distance": event.distance,
                "cpa_minus_reference_s": event.cpa - reference,
                "event": asdict(event),
            }
        )
    return found


def harmonic_levels(raw, white, reference_events):
    """Ridge level of each harmonic order along the control's detected curves (no truth involved).

    ``raw_db``: median 10*log10 raw power on the curve; ``contrast``: median whitened ridge contrast
    (ridge minus +/-3%/6% sidebands, the calibrated detector's statistic); ``valid``: fraction of curve samples
    whose ridge and sidebands lie inside the 40-450 Hz spectrogram band.
    """
    out = []
    for event in reference_events:
        times = raw.times[(raw.times >= event.window[0]) & (raw.times <= event.window[1])]
        curve = ideal_curve(times, event.f0, event.speed, event.distance, event.cpa)
        levels = {}
        for k in HARMONICS_SHOWN:
            frequency = k * curve
            valid = (frequency * 0.94 >= raw.frequencies[0]) & (frequency * 1.06 <= raw.frequencies[-1])
            if not valid.any():
                levels[k] = None
                continue
            power = raw.sample(times[valid], frequency[valid])
            contrast = ridge_contrast(white, times[valid], frequency[valid], 1)
            levels[k] = {
                "raw_db": float(np.median(10 * np.log10(np.maximum(power, 1e-30)))),
                "contrast": float(np.median(contrast)),
                "valid": float(valid.mean()),
            }
        out.append(levels)
    return out


def plan_document(args, references):
    return {
        "benchmark": "degraded-audio",
        "definitions": {"video_method": VIDEO_METHOD, "new_method": NEW_METHOD},
        "conditions": {k: {kk: vv for kk, vv in v.items()} for k, v in CONDITIONS.items()},
        "ffmpeg_common": FFMPEG_COMMON,
        "detection": {
            "spectrogram": "signal.decode defaults (2048 Hz, 4 s window, 0.5 s hop, 40-450 Hz), whitened",
            "video": f"detect(spec, band={LEGACY_BAND}, window=120, stride=60, top={LEGACY_TOP}, harmonics={LEGACY_HARMONICS})",
            "new": f"detect_flyovers(spec, FlyoverOptions(), top={args.top})",
            "new_options": asdict(FlyoverOptions()),
            "matching": f"events.json closest-approach times {references} within {args.match_seconds} s; the highest z (new) or score (video) wins; locations never used",
        },
        "refinement": {
            "protocol": "conditional refinement as scripts/compare_oyster_bay_autodetect.py: published flight pair and coarse start, shared clock shift +/-4 s and per-event f0 +/-12 Hz calibration",
            "primary_condition": {"height_m": args.height, "sound_speed_m_s": args.sound_speed},
            "video": "refine_spectral brightness on legacy events",
            "video-full-list": (
                "SUPPLEMENT added after run 1 (kept separately) showed the top-10 legacy list missing "
                "flyovers: the same detect() call with top=100, matched the same way"
            ),
            "video-hinted": (
                "SUPPLEMENT added after run 1: fit_event(spec, (t-60, t+60), band, harmonics, seed=0, "
                "iterations=60) around each known closest-approach time t, as if hand-fitting at known times"
            ),
            "new": "fit_projected ModelOptions(degree=1, smoothing='spline') and ModelOptions(degree=1, velocity='fused') on calibrated events; velocities from traces-velocity.npz for fused, traces.npz otherwise",
            "extra_diagnostic": "brightness on the calibrated events, to separate detector from refiner effects",
            "only_primary_height_and_sound_speed": "-30 m / 343 m/s only (the other autodetect conditions are not run)",
        },
        "post_hoc_note": (
            "Run 1 of this benchmark used only the pre-registered unhinted video method; its legacy top-10 list "
            "missed a known flyover in every condition, leaving the video method without a location. The "
            "'video-full-list' and 'video-hinted' variants were added afterwards and the benchmark was rerun in "
            "full; they are supplements, not part of the pre-registered comparison."
        ),
        "truth": "provenance.json evaluation_truth, read after every fit has finished",
        "harmonic_analysis": "Ridge level of harmonics 1-4 along the control's detected curves for every condition.",
        "source_hashes": source_hashes(),
        "commit": git_head(),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", default="data/oyster-bay")
    parser.add_argument("--out", default="outputs/benchmarks/degraded-audio")
    parser.add_argument("--match-seconds", type=float, default=20.0)
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--height", type=float, default=-30.0)
    parser.add_argument("--sound-speed", type=float, default=343.0)
    args = parser.parse_args()
    directory, out = Path(args.data), Path(args.out)
    references = [e.cpa for e in load_events([str(directory / "events.json")])]
    plan = plan_document(args, references)
    write_json(out / "plan.json", plan)
    refiner = OysterRefiner(directory, args.height, args.sound_speed)
    options = FlyoverOptions()
    started = time.perf_counter()
    records, control_events = {}, None
    for name in CONDITIONS:
        tick = time.perf_counter()
        path = make_degraded(directory, name)
        raw = decode(path)
        spec = raw.whiten()
        record = {"audio_bytes": path.stat().st_size, "spectrogram_shape": list(spec.power.shape)}
        t = time.perf_counter()
        video_all = detect(spec, LEGACY_BAND, 120.0, 60.0, 100, LEGACY_HARMONICS)
        video_events = video_all[:LEGACY_TOP]
        record["video_detect_s"] = time.perf_counter() - t
        t = time.perf_counter()
        report = {}
        new_events = detect_flyovers(spec, options, top=args.top, report=report)
        record["new_detect_s"] = time.perf_counter() - t
        record["detections"] = {
            "video": [
                {"rank": i, "cpa": e.cpa, "f0": e.f0, "score": e.score} for i, e in enumerate(video_events, 1)
            ],
            "video_full_list": [
                {"rank": i, "cpa": e.cpa, "f0": e.f0, "score": e.score} for i, e in enumerate(video_all, 1)
            ],
            "new": [{"rank": i, "cpa": e.cpa, "f0": e.f0, "z": e.z} for i, e in enumerate(new_events, 1)],
        }
        # Post-hoc supplement: fit_event in +/-60 s windows at the known times (the video's author fitted by hand).
        hinted = [
            fit_event(spec, (r - HINT_S, r + HINT_S), LEGACY_BAND, LEGACY_HARMONICS, seed=0, iterations=60)
            for r in references
        ]
        found = {
            "video": locate(video_events, references, args.match_seconds),
            "video-full-list": locate(video_all, references, args.match_seconds),
            "video-hinted": [
                {
                    "rank": None,
                    "of": None,
                    "score_or_z": e.score,
                    "cpa": e.cpa,
                    "f0": e.f0,
                    "speed": e.speed,
                    "distance": e.distance,
                    "cpa_minus_reference_s": e.cpa - r,
                    "event": asdict(e),
                }
                for e, r in zip(hinted, references, strict=True)
            ],
            "new": locate(new_events, references, args.match_seconds),
        }
        record["found"] = found
        record["refinement"] = {}
        for label in found:
            methods = METHODS_NEW if label == "new" else METHODS_VIDEO
            if any(f is None for f in found[label]):
                record["refinement"][label] = "skipped: a known flyover was not detected"
                continue
            chosen = [asdict_to_event(f["event"]) for f in found[label]]
            record["refinement"][label] = {k: slim(v) for k, v in refiner.run(spec, chosen, methods).items()}
            if label == "new" and name == "control":
                control_events = chosen
        if name == "control" and control_events is None and not any(f is None for f in found["new"]):
            control_events = [asdict_to_event(f["event"]) for f in found["new"]]
        if control_events is not None:
            record["harmonics"] = harmonic_levels(raw, spec, control_events)
        record["seconds"] = time.perf_counter() - tick
        record["peak_rss_mb_so_far"] = peak_rss_mb()
        records[name] = record
        write_json(out / "partial.json", {"plan": plan, "conditions": records})
        print(
            name, "done", round(record["seconds"], 1), "s, peak RSS", round(peak_rss_mb()), "MB", flush=True
        )
        del raw, spec, report
        gc.collect()
    # Truth is read only now, after every fit above has finished.
    truth = json.loads((directory / "published/provenance.json").read_text())["evaluation_truth"]
    for record in records.values():
        for label, rows in record["refinement"].items():
            if isinstance(rows, dict):
                for row in rows.values():
                    row["error_m"] = refiner_error(refiner, row, truth)
    published = refiner.published
    results = {
        "plan": plan,
        "conditions": records,
        "published_refined_error_m": published["oyster_bay_refined_50m.csv"]["horizontal_error_m"],
        "published_coarse_error_m": published["oyster_bay_search_best_per_pair.csv"]["horizontal_error_m"],
        "runtime_s": time.perf_counter() - started,
        "peak_rss_mb": peak_rss_mb(),
    }
    write_json(out / "results.json", results)
    (out / "partial.json").unlink(missing_ok=True)
    text = scrub(text_summary(results))
    (out / "summary.txt").write_text(text)
    print(text)


def refiner_error(refiner, row, truth):
    if row["result"] is None:
        return None
    return refiner.error_m({"result": row["result"]}, truth)


def asdict_to_event(data):
    from dopplertracker.detection import Event

    return Event(**{**data, "window": tuple(data["window"])})


def text_summary(results):
    lines = [
        "Benchmark 2: degraded audio (Oyster Bay), whole hour, no hints; references from events.json times only",
        "",
        "Detection (rank among detections, score for video / z for new, f0 Hz, CPA s):",
    ]
    for name, record in results["conditions"].items():
        for label in record["found"]:
            cells = []
            for f in record["found"][label]:
                cells.append(
                    "MISSED"
                    if f is None
                    else (
                        f"#{f['rank']}/{f['of']} {'z' if label == 'new' else 'score'}={f['score_or_z']:.2f} "
                        f"f0={f['f0']:.1f} cpa={f['cpa']:.1f}"
                    )
                )
            lines.append(f"  {name:10s} {label:16s} " + " | ".join(cells))
    lines += ["", "Location error (m) and evidence decision:"]
    for name, record in results["conditions"].items():
        for label, rows in record["refinement"].items():
            if not isinstance(rows, dict):
                lines.append(f"  {name:10s} {label:16s} {rows}")
                continue
            for method, row in rows.items():
                tag = f"{label} / {method}"
                if row["result"] is None:
                    lines.append(f"  {name:10s} {tag:56s} failed: {row['error']}")
                else:
                    error = row["error_m"]
                    lines.append(
                        f"  {name:10s} {tag:56s} error {error:8.1f} m  accepted={row['result']['accepted']}"
                    )
    lines += [
        "",
        "Harmonic ridge level along control curves (raw dB / whitened contrast / in-band fraction), per flyover:",
    ]
    for name, record in results["conditions"].items():
        for i, flyover in enumerate(record.get("harmonics", []), 1):
            cells = []
            for k, v in flyover.items():
                cells.append(
                    f"h{k}: n/a"
                    if v is None
                    else f"h{k}: {v['raw_db']:.0f}dB/{v['contrast']:.2f}/{v['valid']:.2f}"
                )
            lines.append(f"  {name:10s} flyover {i}  " + "  ".join(cells))
    lines.append(
        f"\nPublished baselines: coarse {results['published_coarse_error_m']} m, refined {results['published_refined_error_m']} m"
    )
    lines.append(f"runtime {results['runtime_s']:.0f} s, peak RSS {results['peak_rss_mb']:.0f} MB")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
