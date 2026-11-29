#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads a UTF-8 JSON line {"timestamps": [...], "values": [...]} from each .in
file in MAKEFUN_INPUT_DIR (default /input) and writes a UTF-8 JSON line
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).

Method (Python standard library only, fully deterministic):
  1. Split active readings from the low floor readings logged during inactive
     periods, then drop isolated sensor glitches with a median filter.
  2. Apply the insufficient-data rules (too few active readings, too short an
     active span, or a departure visible only in the last few readings).
  3. Find the first sustained departure of a short rolling median from the
     early baseline, confirm it with the pre/post reading and span counts,
     and locate the onset at the midpoint between the last pre-departure
     reading and the first elevated reading.
  4. Classify the post-onset shape: still rising at the end
     (sustained_rise), a flat higher plateau (step_stable), or an elevation
     that recovered toward the baseline (spike_recovery).
"""

import json
import math
import os
from pathlib import Path

LOG3 = math.log10(3.0)


def _quantile(sorted_vals, q):
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2 == 1:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def _log10(v):
    return math.log10(v) if v > 0 else -9.0


def _active_readings(ts, vs):
    """Return [(time, log10 value)] for active readings.

    Floor readings during inactive periods sit far below the operating
    level, so a threshold at min(0.15, 0.3 * q90) separates them while still
    working when the operating level itself is small. A median filter then
    drops floor stragglers and lone glitches that slipped past the threshold.
    """
    n = len(vs)
    if n == 0:
        return []
    q90 = _quantile(sorted(vs), 0.90)
    thr = min(0.15, 0.30 * q90) if q90 > 0 else 0.15
    cand = [(ts[i], vs[i]) for i in range(n) if vs[i] > thr]
    if len(cand) < 15 and n >= 15:
        # Threshold was too aggressive for this series; fall back to all.
        cand = [(ts[i], vs[i]) for i in range(n)]
    if len(cand) < 3:
        return [(t, _log10(v)) for t, v in cand]
    logs = [_log10(v) for _, v in cand]
    band = math.log10(4.0)
    kept = []
    for i, (t, _v) in enumerate(cand):
        lo = max(0, i - 2)
        hi = min(len(cand), i + 3)
        neigh = [logs[k] for k in range(lo, hi) if k != i]
        if len(neigh) < 2:
            kept.append((t, logs[i]))
            continue
        med = _median(neigh)
        if abs(logs[i] - med) <= band:
            kept.append((t, logs[i]))
    return kept


def _rolling_median(z, half=1):
    """Centered rolling median with a shrinking window at the edges."""
    n = len(z)
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(_median(z[lo:hi]))
    return out


def _runs_above(med, thr):
    """Maximal runs of indices where med[i] > thr, as (start, end) pairs."""
    runs = []
    i = 0
    n = len(med)
    while i < n:
        if med[i] > thr:
            j = i
            while j + 1 < n and med[j + 1] > thr:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def _kink_onset(t, z):
    """Broken-line change point: the single break that best splits the whole
    series into two least-squares lines (prefix sums, O(n)).

    A slow rise crosses a level threshold days after it truly starts, so a
    threshold onset would be late for it; the kink locates where the slope
    itself changes instead. Fitted on raw amplitudes, where a steady rise
    is a straight line; in log space the same rise bends and the kink
    lands late. Returns the break time, or None when no clear kink exists
    (single line fits nearly as well, or the later slope is not above the
    earlier one).
    """
    n = len(z)
    if n < 12:
        return None
    pt = [0.0]
    pz = [0.0]
    ptt = [0.0]
    ptz = [0.0]
    pzz = [0.0]
    for x, y in zip(t, z):
        pt.append(pt[-1] + x)
        pz.append(pz[-1] + y)
        ptt.append(ptt[-1] + x * x)
        ptz.append(ptz[-1] + x * y)
        pzz.append(pzz[-1] + y * y)

    def sse(i, j):
        m = j - i
        if m < 2:
            return 0.0
        sx = pt[j] - pt[i]
        sy = pz[j] - pz[i]
        sxx = ptt[j] - ptt[i]
        sxy = ptz[j] - ptz[i]
        syy = pzz[j] - pzz[i]
        den = m * sxx - sx * sx
        if den <= 0:
            return syy - sy * sy / m
        b = (m * sxy - sx * sy) / den
        return syy - sy * sy / m - b * b * den / m

    def slope(i, j):
        m = j - i
        sx = pt[j] - pt[i]
        sy = pz[j] - pz[i]
        sxx = ptt[j] - ptt[i]
        sxy = ptz[j] - ptz[i]
        den = m * sxx - sx * sx
        if den <= 0:
            return 0.0
        return (m * sxy - sx * sy) / den

    total = sse(0, n)
    best_k = None
    best_sse = None
    for k in range(6, n - 5):
        s = sse(0, k) + sse(k, n)
        if best_sse is None or s < best_sse:
            best_sse = s
            best_k = k
    if best_k is None or best_sse is None:
        return None
    if best_sse > 0.8 * total:
        return None
    if slope(best_k, n) <= slope(0, best_k):
        return None
    if t[best_k - 1] - t[0] < 10:
        return None
    return 0.5 * (t[best_k - 1] + t[best_k])


def _late_rise(z):
    """How much the level rises across the last half of a segment, in dex.

    Measured in log units over the segment itself, so it does not depend on
    the series' day span: hidden series can span up to 3650 days, where a
    per-day slope threshold would miss a real sustained rise.
    """
    if len(z) < 4:
        return 0.0
    late = z[len(z) // 2:]
    late_start = _median(late[:max(3, len(late) // 4)])
    late_end = _median(z[-max(3, len(z) // 4):])
    return late_end - late_start


def _classify_shape(t, z, a, l0, lpeak):
    """Classify a confirmed change whose run reaches the end of the series.

    t, z are the post-onset readings (from the run start). Returns the label.
    """
    post_end = _median(z[-max(3, len(z) // 4):])
    if _late_rise(z) > 0.10 and post_end - l0 > 0.15 and post_end >= lpeak - 0.15:
        return "sustained_rise"
    return "step_stable"


def _tail_is_insufficient(t, z, med, thr):
    """Rule C: a clear upward departure only at the very end, with 2 to 5
    elevated active readings and under 7 days from the departure midpoint
    to the last active timestamp, means insufficient_data."""
    n = len(z)
    for k in (5, 4, 3, 2):
        if n - k < 1:
            continue
        tail = z[n - k:]
        if _median(tail) > thr:
            pre_max = max(med[:n - k]) if n - k > 0 else float("-inf")
            if _median(tail) <= pre_max + 0.05:
                # A return to an earlier high regime, not a new departure.
                return False
            onset_est = 0.5 * (t[n - k - 1] + t[n - k])
            if t[-1] - onset_est < 7:
                return True
            break
    return False


def classify(ts, vs):
    act = _active_readings(ts, vs)
    n = len(act)
    if n < 15:
        return "insufficient_data", None
    t = [a[0] for a in act]
    z = [a[1] for a in act]
    if t[-1] - t[0] < 14:
        return "insufficient_data", None

    k0 = max(6, min(12, n // 5))
    early = z[:k0]
    l0 = _median(early)
    mad = _median([abs(x - l0) for x in early])
    sig_level = 1.4826 * mad
    # Noise scale from 5-reading lag differences: a slow weekly cycle moves
    # the level by far more over days than consecutive readings suggest, so
    # plain first differences would understate the level noise and a brief
    # restart transient in the early window would overstate it. The lag
    # difference is robust to both, and the level MAD stays as a floor.
    lag = 5
    lag_diffs = [abs(z[j + lag] - z[j]) for j in range(n - lag)]
    sig_lag = 1.4826 * _median(lag_diffs) / math.sqrt(2.0) if lag_diffs else 0.0
    # Take the smaller of the two noise estimates: each has a failure mode
    # (level MAD inflated by an early transient, lag differences inflated
    # when the cycle period lines up with the lag), and the 0.06 floor on
    # dep below still guards against negligible drift.
    sigma = max(min(sig_lag, sig_level), 0.01)
    dep = max(2.0 * sigma, 0.06)
    thr = l0 + dep

    med = _rolling_median(z, half=1)
    runs = _runs_above(med, thr)

    for a, b in runs:
        if b - a + 1 < 3:
            continue
        # A run reaches the end when it ends within the last few readings
        # and the series still ends elevated; a run that merely stops a
        # couple of readings short because one window dipped (a step whose
        # last windows wobble) still counts, while a spike that recovered
        # at the very end does not, because its last readings are back
        # near the baseline.
        extends_to_end = b >= n - 3 and _median(z[-3:]) > l0 + 0.5 * dep
        if not extends_to_end:
            run_span = t[min(b, n - 1)] - t[a]
            if run_span < 2.0:
                continue
        # Confirmation: enough readings strictly before onset, spanning
        # at least 10 days; otherwise the departure cannot be confirmed.
        if a < 6 or (t[a - 1] - t[0]) < 10:
            return "insufficient_data", None
        post_t = t[a:]
        post_z = z[a:]
        if len(post_z) < 7 or (post_t[-1] - post_t[0]) < 14:
            return "insufficient_data", None
        onset = 0.5 * (t[a - 1] + t[a]) if a > 0 else t[0]
        if extends_to_end:
            # A real level shift (or a rise) must show up in the post
            # median or in a late rise; otherwise this run was a transient
            # bump that happened to reach the end.
            if _median(post_z) - l0 < 0.5 * dep and _late_rise(post_z) <= 0.10:
                continue
            lpeak = max(med[a:])
            label = _classify_shape(post_t, post_z, a, l0, lpeak)
            if label == "sustained_rise":
                # A slow rise crosses the level threshold late; if a slope
                # kink sits clearly earlier, it is the truer onset. Take
                # the earlier of the raw-amplitude and log-amplitude kinks:
                # a value-linear rise kinks in raw space, a log-linear
                # (exponential) rise kinks in log space.
                kink_v = _kink_onset(t, [10.0 ** zz for zz in z])
                kink_l = _kink_onset(t, z)
                kinks = [k for k in (kink_v, kink_l) if k is not None]
                if kinks:
                    kink = min(kinks)
                    if onset - kink > 10:
                        onset = kink
            return label, round(onset, 4)
        # The run ended: an elevation that recovered toward the baseline.
        lpeak = max(med[a:b + 1])
        if lpeak - l0 <= 0.15:
            continue
        return "spike_recovery", round(onset, 4)

    if _tail_is_insufficient(t, z, med, thr):
        return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(in_dir.glob("*.in"))
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label, "onset_time": onset}
        (out_dir / (f.stem + ".out")).write_text(
            json.dumps(out) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
