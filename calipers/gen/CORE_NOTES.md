# Candidate A — notes

**Signal.** Each wave is a truncated, shifted Gaussian lobe, `A·(g(z)−g(k))/(1−g(k))` for |z|<k. It is zero outside its open window, and each side has its own sigma. Fiducials are window edges, so they are exact. QRS = q, R, s lobes (if q or s is absent, R reaches that edge itself). The T wave is asymmetric, with its apex at 62 % of the window.

**Truncation k.** Measured edges (P on/off, QRS on, J, T end) use k = 2.0. Inner edges use k = 3. With k = 3, NeuroKit2's `dwt` delineation reads P onset about 14 ms late and T end about 22 ms early, which would fail a ±10 ms V1 check. With k = 2 both errors are ≤ 3 ms. The cost is a small corner where each wave meets the baseline.

**ST.** A smootherstep ramp runs from the S lobe to J, then an exact plateau `st_mv` covers [J, T onset], then a smooth decay to 0 at T end. The PR segment is never touched.

**PVCs.** A PVC has no P wave. QRS onset = previous QRS onset + c·RR, with c seeded in [0.55, 0.70] and narrowed if the previous T wave needs it. Its QRS is 130–160 ms with a slurred R 1.35–1.7× the normal R, a discordant ST and T, and the sinus schedule continues (full compensatory pause).

**Exactness and determinism.** Truth comes from fiducials. ST is read from `clean_mv` (interpolated at J+60 ms). Arrays are rounded to 1 µV, so ST values off the µV grid are not exact. Each randomness use gets its own `default_rng(seed).spawn(4)` stream, so adding noise never moves beats.

**Rejects.** Rejected combinations raise `ValueError("code: ...")`: tp_overlap, qt_short_for_qrs, pr_too_short, pvc_no_room, trace_too_tall, duration_mismatch. `p_dur_ms` alone is clamped silently to keep a PR segment of at least 20 ms.

**Render.** The stroke is an analytic distance field: coverage = clip(w/2+0.5−d, 0, 1), with round joins. It uses only + − × ÷ and sqrt. Integer coordinates are pixel centres. The baseline is snapped to a 1 mm line. `cal_pulse_bbox_px` gives centre-line coordinates. Fonts are vendored. There is no grid in the header, because the grid lines broke OCR.

**Limits.** Beats are dropped whole at strip edges, so the start or end may show extra baseline. Tesseract reads "Lead II" as "Lead Il", but speed and gain read exactly.

Regenerate samples with `python -m candidates.a.render`.
