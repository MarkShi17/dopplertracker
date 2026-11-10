"""Helpers shared by the three video-method benchmarks (livermore, degraded audio, clip length).

Nothing here is tuned on any benchmark: every setting is a library default or is
written to the benchmark's plan.json before the first fit runs.
"""

import hashlib
import json
import resource
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np

from dopplertracker.advanced import ModelOptions, fit_projected
from dopplertracker.data import subset_runs
from dopplertracker.detection import FlyoverOptions
from dopplertracker.evidence import assess_candidate
from dopplertracker.geo import LocalFrame
from dopplertracker.physics import Atmosphere, Trajectory
from dopplertracker.refine import refine_spectral
from dopplertracker.scoring import joint_score
from dopplertracker.terrain import ConstantElevation

# Definitions written verbatim into every plan.json.
VIDEO_METHOD = (
    "Legacy detector detection.detect / detection.fit_event (automated straight-pass brightness curve fit, "
    "as the video does by hand; harmonics=2, band (60, 300) Hz, window 120 s, stride 60 s, library defaults "
    "otherwise) for event measurement, then refine_spectral(method='brightness') (spectrogram brightness "
    "scoring) for location."
)
NEW_METHOD = (
    "Calibrated detector detection.detect_flyovers(spec, FlyoverOptions()) / fit_flyover for event "
    "measurement, then fit_projected with ModelOptions(degree=1, smoothing='spline') ('spline-linear') and, "
    "where reported velocities exist, ModelOptions(degree=1, velocity='fused') ('fused')."
)
SPLINE_LINEAR = ModelOptions(degree=1, smoothing="spline")
FUSED = ModelOptions(degree=1, velocity="fused")
LEGACY_BAND = (60, 300)
LEGACY_HARMONICS = 2
LEGACY_TOP = 10


def peak_rss_mb():
    """Peak resident set size of this process in MB (ru_maxrss is bytes on macOS, kB on Linux)."""
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / 1e6 if Path("/System").exists() else value / 1e3


def source_hashes():
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path("src/dopplertracker").glob("*.py")
    }


def git_head():
    out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() or None


def write_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False))


def summary_stats(values):
    values = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not values:
        return {"n": 0, "median": None, "p90": None}
    return {"n": len(values), "median": float(np.median(values)), "p90": float(np.quantile(values, 0.9))}


def scrub(text):
    """Remove local absolute paths from strings destined for docs/."""
    return text.replace("/Users/", "<home>/").replace("/private/tmp", "<tmp>")


# ----- Oyster Bay conditional refinement (same protocol as scripts/compare_oyster_bay.py) -------------


def load_flights(path, icaos):
    """Tracks of the given ICAO codes only (bounded memory); velocities kept when the file has them."""
    with np.load(path, allow_pickle=False) as z:
        frame = LocalFrame(*z["frame"])
        names = set(z.files)
        tracks = [
            Trajectory(
                item["id"],
                z[f"t{i}"],
                z[f"p{i}"],
                item.get("max_gap", 30.0),
                item,
                velocities=z[f"v{i}"] if f"v{i}" in names else None,
            )
            for i, item in enumerate(json.loads(str(z["metadata"])))
            if item["id"].split(":")[0] in icaos
        ]
    return tracks, frame


def select_tracks(tracks, coarse, events, initial_clock):
    """The covering segment per published ICAO, cut to the event window +/-120 s (velocities kept)."""
    chosen = []
    for index, event in enumerate(events, 1):
        matching = [
            t
            for t in tracks
            if t.id.startswith(coarse[f"icao{index}"] + ":")
            and t.times[0] < initial_clock + event.window[0] - 30
            and t.times[-1] > initial_clock + event.window[1]
        ]
        if len(matching) != 1:
            raise ValueError(f"Expected one covering flight segment for event {index}, got {len(matching)}")
        track = matching[0]
        mask = (track.times >= initial_clock + event.window[0] - 120) & (
            track.times <= initial_clock + event.window[1] + 120
        )
        metadata = dict(track.metadata)
        for key in ("position_source_runs", "vertical_rate_source_runs"):
            if key in metadata:
                metadata[key] = subset_runs(metadata[key], mask)
        chosen.append(
            Trajectory(
                track.id,
                track.times[mask],
                track.positions[mask],
                track.max_gap,
                metadata,
                velocities=None if track.velocities is None else track.velocities[mask],
            )
        )
    return chosen


class OysterRefiner:
    """Conditional refinement given events: shared coarse start and calibration, as in compare_oyster_bay.py.

    Flight identities and the coarse start come from the published baseline (the protocol is explicitly
    conditional); only the events differ.  Truth is never read here.
    """

    def __init__(self, directory, height=-30.0, sound_speed=343.0):
        directory = Path(directory)
        published = json.loads((directory / "published/verified_published_baseline.json").read_text())
        self.coarse = published["oyster_bay_search_best_per_pair.csv"]["highest_scoring_row"]
        self.published = published
        icaos = {self.coarse["icao1"], self.coarse["icao2"]}
        self.plain, self.frame = load_flights(directory / "traces.npz", icaos)
        self.velocity, _ = load_flights(directory / "traces-velocity.npz", icaos)
        self.atmosphere = Atmosphere(sound_speed)
        self.elevation = ConstantElevation(height)
        self.height = height
        self.latlon = [float(self.coarse["lat"]), float(self.coarse["lon"])]
        self.observer = self.frame.to_local([*self.latlon, height])

    def run(self, spec, events, methods):
        """Fit ``methods`` (name -> 'brightness' | ModelOptions) with ``events``; returns one dict per method."""
        initial_clock = float(self.coarse["t_heard1"]) - events[0].cpa + float(self.coarse["shift"])
        score, clock, f0, scores = joint_score(
            spec,
            events,
            select_tracks(self.plain, self.coarse, events, initial_clock),
            self.observer,
            initial_clock,
            atmosphere=self.atmosphere,
            shift_radius=4,
            shift_steps=17,
            frequency_radius=12,
            frequency_steps=121,
        )
        rows = {}
        for name, method in methods.items():
            source = (
                self.velocity
                if isinstance(method, ModelOptions) and method.velocity != "differenced"
                else self.plain
            )
            chosen = select_tracks(source, self.coarse, events, initial_clock)
            # Calibration always uses the plain tracks (identical positions); the candidate carries its result.
            candidate = {
                "position": self.observer.tolist(),
                "clock": clock,
                "f0": f0,
                "flights": [t.id for t in chosen],
                "score": score,
            }
            row = {
                "calibration": {"clock": clock, "f0": f0, "score": score},
                "result": None,
                "error": None,
            }
            try:
                if method == "brightness":
                    result = refine_spectral(
                        spec,
                        events,
                        chosen,
                        candidate,
                        "brightness",
                        self.atmosphere,
                        frame=self.frame,
                        elevation=self.elevation,
                    )
                else:
                    result = fit_projected(
                        spec,
                        events,
                        chosen,
                        candidate,
                        method,
                        self.atmosphere,
                        frame=self.frame,
                        elevation=self.elevation,
                    )
                result["evidence"] = assess_candidate(spec, events, chosen, result, self.atmosphere)
                result["lat_lon_height"] = self.frame.to_geodetic(result["position"]).tolist()
                row["result"] = result
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows[name] = row
        return rows

    def error_m(self, row, truth):
        """Horizontal error of a fitted row against evaluation truth (lat, lon); call only after all fits."""
        if row["result"] is None:
            return None
        truth_position = self.frame.to_local([*truth, 0.0])
        return float(np.linalg.norm(np.asarray(row["result"]["position"])[:2] - truth_position[:2]))


def slim(row):
    """Compact JSON record of a refinement row (drops bulky per-sample diagnostics)."""
    result = row["result"]
    out = {"error": row["error"], "calibration": row["calibration"]}
    if result is None:
        return {**out, "result": None}
    evidence = result["evidence"]
    out["result"] = {
        "position": result["position"],
        "clock": result["clock"],
        "f0": result["f0"],
        "score": result["score"],
        "success": result["success"],
        "at_bounds": result.get("at_bounds"),
        "lat_lon_height": result["lat_lon_height"],
        "accepted": evidence["accepted"],
        "coverage": evidence["coverage"],
        "mean_frame_support": evidence["mean_frame_support"],
        "per_event": evidence["per_event"],
    }
    return out


def cut_events(events, half_width, spec):
    """Events whose window is cut to cpa +/- half_width seconds (clipped to the recording)."""
    cut = []
    for event in events:
        window = (
            float(max(spec.times[0], event.cpa - half_width)),
            float(min(spec.times[-1], event.cpa + half_width)),
        )
        cut.append(replace(event, window=window))
    return cut


def default_new_options():
    return FlyoverOptions()
