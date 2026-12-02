# How the certificate is computed

**Item**: one (task, model) pair, asked n times (default 10).

**Run status.** `ok` runs are scored with the `correct` column. `truncated` and `unparsed` runs count in n and are always wrong. `error` runs (the API returned nothing) are excluded from n and reported as `n_errors`. k = correct runs.

**Wilson 95 % interval** (z = 1.959964, p = k/n):

    centre = (p + z²/2n) / (1 + z²/n)
    half   = z·sqrt(p(1−p)/n + z²/4n²) / (1 + z²/n)

lo = centre − half (exactly 0 when k = 0), hi = centre + half (exactly 1 when k = n). n = 0 gives (0, 1).

**Label.** HARD if hi < 0.5; EASY if lo > 0.5; otherwise UNSTABLE. NO_DATA if n = 0. At n = 10: HARD ⇔ k ≤ 1, EASY ⇔ k ≥ 9. With n = 3, even 0/3 has hi = z²/(3+z²) = 0.56, so a 3-run evaluation can never certify an item as HARD.

**3-run flip probability.** X ~ Hypergeometric(population n, successes k, 3 draws without replacement) is the number of correct runs in a random 3-run subset. The 3-run rule says "stumped" if X ≤ 1.

* k/n > 0.5 (n-run majority passes): P_flip = P(X ≤ 1)
* k/n < 0.5 (n-run majority fails): P_flip = P(X ≥ 2)
* k/n = 0.5: tie, P_flip undefined (counted separately); n < 3: undefined.

Example: n = 10, k = 6: P(X ≤ 1) = [C(4,3) + 6·C(4,2)] / C(10,3) = 40/120 = 1/3. At n = 10 only k = 2…8 (the UNSTABLE counts) can flip.

**Audit numbers** (`audit.json`): expected flips = Σ P_flip; flip share = expected flips / items with a defined P_flip. Expected 3-run "stumped" calls = Σ P(X ≤ 1), split by certificate label (the UNSTABLE + EASY part is wrongly called hard). `first3` repeats the check with each item's first three counted runs.

**Agreement.** Modal answer m = the observed answer with the most answers within ±tolerance/2 of it. Tolerance 0 = exact; labels ignore case. agreement = (runs matching m) / n, where unparsed runs never match. **Wrong-answer consistency** is the same measure over wrong runs that have a readable answer. NaN if fewer than 2.

**Accuracy per model × family**: acc = mean over tasks of k/n. The CI is Wilson with p = acc and n = number of tasks (conservative: runs of one task are correlated). Pooled k/n is `acc_runs`.
