# Vibration Trend Classification and Onset Estimation

Entry for the make.fun competition
`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`
("Vibration Trend Classification and Onset Estimation", $20, winner-takes-all).

## What it does

`main.py` (Python 3.13, standard library only, deterministic) reads a JSON
line `{"timestamps": [...], "values": [...]}` from each `.in` file in
`MAKEFUN_INPUT_DIR` (default `/input`) and writes a JSON line
`{"label": ..., "onset_time": ...}` to the matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`).

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`.

## Method

1. **Active readings.** Inactive periods log low floor readings, so values
   below `min(0.15, 0.3 * q90)` are dropped, then a median filter removes
   floor stragglers and isolated sensor glitches.
2. **Insufficient data.** Fewer than 15 active readings, an active span
   under 14 days, or a departure visible only in the last 2–5 readings
   (rule C) all yield `insufficient_data`.
3. **Change detection.** A short rolling median is compared against the
   early baseline; the departure threshold combines a 5-reading lag
   noise estimate with the early level spread, floored at 0.06 dex so
   negligible drift stays `no_change`. A departure is confirmed only with
   enough readings before and after onset.
4. **Classification.** A run that reaches the end and keeps rising is a
   `sustained_rise`; a flat higher plateau is `step_stable`; an elevation
   that ends and recovers toward the baseline is `spike_recovery`.
   Onset is the midpoint between the last pre-departure and first elevated
   reading; for a sustained rise, a broken-line slope kink (fitted in both
   raw and log amplitude) corrects the onset when the rise is slow.

## Verification

- Passes all 8 public examples in the competition kit (checked with the
  kit's own checker): 8/8, with onsets matching the references exactly or
  within the 4-day tolerance.
- Deterministic: two runs over the same inputs produce byte-identical
  outputs.
- Fast: a 30,000-reading series processes in well under the 1.2 s
  per-case cap.

## License

MIT. See `LICENSE`.
