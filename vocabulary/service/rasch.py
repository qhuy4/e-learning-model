"""Rasch 1PL (logistic) model: JMLE fit, ability estimation, CEFR cuts.

Pure Python (no scipy). Scale anchor: mean item difficulty = 0 after fit.
"""
import math

CLAMP = 6.0


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def fit_jmle(obs, persons, items, n_iter=1000, tol=1e-5):
    """Joint MLE for the Rasch model.

    obs: list of (person_index, item_index, x in {0,1})
    persons/items: ordered id lists (indices align with obs)
    Returns: item_params {id: {b, se, n}}, person_params {id: {theta, se, n, raw}},
             info {iterations, converged, max_delta}
    """
    n_p, n_i = len(persons), len(items)
    p_obs = [[] for _ in range(n_p)]
    i_obs = [[] for _ in range(n_i)]
    for pi, ii, x in obs:
        p_obs[pi].append((ii, x))
        i_obs[ii].append((pi, x))

    theta = [0.0] * n_p
    b = [0.0] * n_i
    for pi in range(n_p):
        n = len(p_obs[pi])
        raw = sum(x for _, x in p_obs[pi])
        theta[pi] = _logit((raw + 0.5) / (n + 1))
    for ii in range(n_i):
        n = len(i_obs[ii])
        if n:
            pbar = sum(x for _, x in i_obs[ii]) / n
            b[ii] = -_logit(pbar)

    converged = False
    max_delta = float("inf")
    it = 0
    for it in range(1, n_iter + 1):
        max_delta = 0.0
        for pi in range(n_p):
            g = w = 0.0
            for ii, x in p_obs[pi]:
                p = _sigmoid(theta[pi] - b[ii])
                g += x - p
                w += p * (1 - p)
            if w < 1e-9:
                continue
            d = max(-0.5, min(0.5, g / w))
            new_t = max(-CLAMP, min(CLAMP, theta[pi] + d))
            max_delta = max(max_delta, abs(new_t - theta[pi]))
            theta[pi] = new_t
        for ii in range(n_i):
            g = w = 0.0
            for pi, x in i_obs[ii]:
                p = _sigmoid(theta[pi] - b[ii])
                g += p - x
                w += p * (1 - p)
            if w < 1e-9:
                continue
            d = max(-0.5, min(0.5, g / w))
            new_b = max(-CLAMP, min(CLAMP, b[ii] + d))
            max_delta = max(max_delta, abs(new_b - b[ii]))
            b[ii] = new_b
        if max_delta < tol:
            converged = True
            break

    # anchor: mean(b) = 0  (shift b down, theta up by the same constant)
    answered = [i for i in range(n_i) if i_obs[i]]
    if answered:
        shift = sum(b[i] for i in answered) / len(answered)
        b = [x - shift for x in b]
        theta = [x + shift for x in theta]

    item_params = {}
    for ii in range(n_i):
        w = sum(_sigmoid(theta[pi] - b[ii]) * (1 - _sigmoid(theta[pi] - b[ii]))
                for pi, _ in i_obs[ii])
        n = len(i_obs[ii])
        item_params[items[ii]] = {
            "b": round(b[ii], 4),
            "se": round(1.0 / math.sqrt(w), 4) if w > 1e-9 else None,
            "n": n,
        }
    person_params = {}
    for pi in range(n_p):
        w = sum(_sigmoid(theta[pi] - b[ii]) * (1 - _sigmoid(theta[pi] - b[ii]))
                for ii, _ in p_obs[pi])
        n = len(p_obs[pi])
        raw = sum(x for _, x in p_obs[pi])
        person_params[persons[pi]] = {
            "theta": round(theta[pi], 4),
            "se": round(1.0 / math.sqrt(w), 4) if w > 1e-9 else None,
            "n": n, "raw": raw,
        }
    info = {"iterations": it, "converged": converged,
            "max_delta": round(max_delta, 8)}
    return item_params, person_params, info


def estimate_theta(b_by_item, responses, n_iter=100, clamp=8.0):
    """Ability from a response pattern with FIXED difficulties.
    responses: {item_id: 0/1}. Items without a known b are ignored."""
    pairs = [(b_by_item[i], x) for i, x in responses.items() if i in b_by_item]
    if not pairs:
        return None, None
    raw = sum(x for _, x in pairs)
    theta = _logit((raw + 0.5) / (len(pairs) + 1))
    w = 0.0
    for _ in range(n_iter):
        g = w = 0.0
        for b, x in pairs:
            p = _sigmoid(theta - b)
            g += x - p
            w += p * (1 - p)
        if w < 1e-9:
            break
        d = max(-1.0, min(1.0, g / w))
        theta = max(-clamp, min(clamp, theta + d))
        if abs(d) < 1e-7:
            break
    se = 1.0 / math.sqrt(w) if w > 1e-9 else None
    return round(theta, 4), (round(se, 4) if se else None)


def make_cuts(band_mean_b):
    """Midpoints between adjacent-band mean difficulties.
    band_mean_b: {band: mean b} in level order. Returns (cuts, monotonic)."""
    means = [band_mean_b[k] for k in ("A1", "A2", "B1", "B2", "C1", "C2")]
    cuts = [(means[i] + means[i + 1]) / 2 for i in range(5)]
    monotonic = all(cuts[i] < cuts[i + 1] for i in range(4))
    return [round(c, 4) for c in cuts], monotonic


BANDS = ["A1", "A2", "B1", "B2", "C1", "C2"]


def band_from_theta(theta, cuts):
    """Band for ability theta given 5 ascending cut points."""
    for i, cut in enumerate(cuts):
        if theta < cut:
            return BANDS[i]
    return "C2"
