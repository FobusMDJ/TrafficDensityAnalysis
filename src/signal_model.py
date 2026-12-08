"""
Stochastic signal modeller: models the vehicle-count signal N(t) of a video as a Poisson process.

Theory (M/G/inf): if vehicles enter the camera view as a Poisson process with rate lambda_a and each stays
a random time D, the number in view N(t) is Poisson distributed with mean  lambda_a * E[D]  (Little's law).

Steps
 1. Signal:        N(t) sampled at 1 Hz (count in the frame nearest each second)
 2. Characterise:  mean, variance, dispersion index D = Var/Mean, autocorrelation R(tau), stationarity
 3. Fit:           Poisson(lambda) with lambda = mean;  chi-square goodness of fit on decorrelated samples
 4. Theory check:  arrival rate x mean time in view  vs  observed mean  (from tracker IDs)
 5. Simulate:      M/G/inf with the fitted arrival rate and the observed times in view; compare with real
"""
import os, json, math
import numpy as np
from scipy import stats

MIN_SECONDS = 60          # shorter clips: statistics only, no verdict
MIN_INDEP = 50            # decorrelated samples needed for the goodness-of-fit test (fewer gives false verdicts)


def _sample_1hz(t, N):
    t, N = np.asarray(t, float), np.asarray(N, float)
    grid = np.arange(math.ceil(t[0]), math.floor(t[-1]) + 1e-9, 1.0)
    idx = np.clip(np.searchsorted(t, grid), 0, len(t) - 1)
    prev = np.clip(idx - 1, 0, len(t) - 1)
    idx = np.where(np.abs(t[prev] - grid) < np.abs(t[idx] - grid), prev, idx)
    return grid - grid[0], N[idx].astype(int)


def acf(x, max_lag):
    x = np.asarray(x, float) - np.mean(x)
    v = np.dot(x, x)
    if v == 0: return np.ones(max_lag + 1)
    return np.array([1.0] + [np.dot(x[:-k], x[k:]) / v for k in range(1, max_lag + 1)])


def _chi2_poisson(samples, lam):
    """Chi-square goodness of fit of integer samples to Poisson(lam); bins merged so expected >= 5."""
    n = len(samples)
    kmax = int(max(samples.max(), stats.poisson.ppf(0.999, lam)))
    obs = np.bincount(samples, minlength=kmax + 1).astype(float)[:kmax + 1]
    exp = n * stats.poisson.pmf(np.arange(kmax + 1), lam)
    exp[-1] += n * stats.poisson.sf(kmax, lam)                  # tail into last bin
    bo, be, co, ce = [], [], 0.0, 0.0
    for o, e in zip(obs, exp):                                  # merge low-expected bins
        co += o; ce += e
        if ce >= 5: bo.append(co); be.append(ce); co = ce = 0.0
    if ce > 0:
        if be: bo[-1] += co; be[-1] += ce
        else: bo.append(co); be.append(ce)
    bo, be = np.array(bo), np.array(be)
    dof = len(bo) - 1 - 1                                       # minus 1 estimated parameter (lambda)
    if dof < 1: return None, None, dof
    chi = float(((bo - be) ** 2 / be).sum())
    return chi, float(stats.chi2.sf(chi, dof)), dof


def simulate_mginf(rate, dwells, duration, rng, n0_mean=0.0):
    """M/G/inf: Poisson arrivals at `rate`/s, each stays a time drawn from `dwells`. Returns N at 1 Hz."""
    grid = np.arange(0, int(duration) + 1, 1.0)
    N = np.zeros(len(grid), int)
    # vehicles already in view at t=0 (stationary start): Poisson(n0_mean), residual time ~ uniform part of a dwell
    for _ in range(rng.poisson(n0_mean)):
        d = rng.choice(dwells) * rng.uniform()
        N[grid < d] += 1
    t = rng.exponential(1 / rate) if rate > 0 else duration + 1
    while t < duration:
        d = rng.choice(dwells)
        N[(grid >= t) & (grid < t + d)] += 1
        t += rng.exponential(1 / rate)
    return N


def model_poisson(t, N, track_spans=None, out_dir=None, name="video", seed=0):
    """
    t, N:        per-frame timestamps (s) and vehicle counts
    track_spans: list of (first_seen_s, last_seen_s, class) for tracked vehicles (optional)
    Returns a report dict; with out_dir also writes signal_model.json and signal_model.png.
    """
    rep = {"signal": "N(t) = vehicles in zone, sampled at 1 Hz", "model": "Poisson (M/G/inf)"}
    if t is None or len(t) < 2:
        rep["verdict"] = "no signal (empty video)"; return rep
    ts, n = _sample_1hz(t, N)
    T = len(n)
    mean, var = float(n.mean()), float(n.var(ddof=1)) if T > 1 else 0.0
    rep.update({"duration_s": T, "samples": T, "mean": round(mean, 3), "variance": round(var, 3),
                "dispersion_index": round(var / mean, 3) if mean > 0 else None, "lambda_hat": round(mean, 3)})

    # autocorrelation and decorrelation time
    max_lag = int(min(120, max(T // 3, 1)))
    r = acf(n, max_lag)
    below = np.where(r < 1 / math.e)[0]
    tau0 = int(below[0]) if len(below) else max_lag
    rep["acf_decorrelation_s"] = tau0
    rep["acf_first_10"] = [round(float(v), 3) for v in r[:11]]
    # a strong ACF peak after decorrelation = a repeating cycle (e.g. a traffic light)
    if tau0 < max_lag:
        k = tau0 + int(np.argmax(r[tau0:]))
        if r[k] > 0.3 and k > tau0 + 2:
            rep["periodic_cycle_s"] = k
            rep["periodic_cycle_acf"] = round(float(r[k]), 3)

    # stationarity: compare the mean of 4 equal segments (Poisson rate constant?)
    segs = np.array_split(n, 4) if T >= 8 else [n]
    seg_means = [float(s.mean()) for s in segs]
    rep["segment_means"] = [round(m, 2) for m in seg_means]
    if len(segs) > 1 and mean > 0:
        # Kruskal-Wallis on decorrelated values from each segment (robust to non-normal counts)
        thin = [s[::max(tau0, 1)] for s in segs]
        if all(len(s) >= 3 for s in thin) and len({*np.concatenate(thin)}) > 1:
            h, p = stats.kruskal(*thin)
            rep["stationarity_p"] = round(float(p), 4)
            rep["stationary"] = bool(p > 0.05)

    # goodness of fit on decorrelated samples (every tau0 seconds) so samples are ~independent
    indep = n[::max(tau0, 1)]
    rep["independent_samples"] = int(len(indep))
    if len(indep) >= MIN_INDEP and mean > 0:
        chi, p, dof = _chi2_poisson(indep, mean)
        if chi is not None:
            rep.update({"chi2": round(chi, 3), "chi2_dof": dof, "chi2_p": round(p, 4)})
        m_i, v_i = float(indep.mean()), float(indep.var(ddof=1))
        D_i = v_i / m_i if m_i > 0 else None
        if D_i is not None:   # index-of-dispersion test: (n-1) D ~ chi2(n-1) under Poisson
            stat = (len(indep) - 1) * D_i
            p_disp = 2 * min(stats.chi2.sf(stat, len(indep) - 1), stats.chi2.cdf(stat, len(indep) - 1))
            rep.update({"dispersion_index_indep": round(D_i, 3), "dispersion_p": round(float(p_disp), 4)})

    # theory check with tracker data (Little's law) + simulation
    rng = np.random.default_rng(seed)
    sim = None
    if track_spans:
        t0, t1 = float(t[0]), float(t[-1])
        spans = [(a, b) for a, b, *_ in track_spans if b - a >= 0.5]          # drop 1-frame flickers
        arrivals = [a for a, b in spans if a > t0 + 1.0]                       # entered after the start
        dwells = np.array([b - a for a, b in spans if b < t1 - 1.0] or [b - a for a, b in spans])
        if len(arrivals) >= 5 and len(dwells) >= 5:
            rate = len(arrivals) / (t1 - t0 - 1.0)
            pred = rate * float(dwells.mean())
            rep.update({"arrival_rate_per_min": round(rate * 60, 2), "mean_time_in_view_s": round(float(dwells.mean()), 2),
                        "littles_law_predicted_mean": round(pred, 3),
                        "littles_law_error_pct": round(100 * (pred - mean) / mean, 1) if mean > 0 else None})
            sim = simulate_mginf(rate, dwells, T - 1, rng, n0_mean=pred)
            rs = acf(sim, max_lag)
            rep["simulation"] = {"type": "M/G/inf (Poisson arrivals, observed times in view)",
                                 "mean": round(float(sim.mean()), 3), "variance": round(float(sim.var(ddof=1)), 3),
                                 "acf_first_10": [round(float(v), 3) for v in rs[:11]]}
    if sim is None:   # fallback: independent Poisson samples
        sim = rng.poisson(mean, T) if mean > 0 else np.zeros(T, int)
        rep["simulation"] = {"type": "i.i.d. Poisson(lambda) per second (no tracker data)",
                             "mean": round(float(sim.mean()), 3), "variance": round(float(sim.var(ddof=1)), 3)}

    rep["verdict"] = _verdict(rep, T)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "signal_model.json"), "w") as f:
            json.dump(rep, f, indent=2)
        _plot(ts, n, sim, r, acf(sim, max_lag), mean, rep, os.path.join(out_dir, "signal_model.png"), name)
        rep["plot"] = os.path.join(out_dir, "signal_model.png")
    return rep


def _verdict(rep, T):
    if T < MIN_SECONDS:
        return f"Too short ({T} s) for a reliable test; record at least {MIN_SECONDS} s (10+ min is best)."
    if rep.get("mean", 0) == 0:
        return "No vehicles detected."
    if "chi2_p" not in rep:
        return (f"Only {rep['independent_samples']} independent samples (signal changes slowly); "
                f"record a longer video for the goodness-of-fit test.")
    D = rep.get("dispersion_index_indep", rep["dispersion_index"])
    fits = rep["chi2_p"] > 0.05
    shape = ("over-dispersed (Var > Mean): bursty arrivals, e.g. platoons from a traffic light" if D > 1.25 else
             "under-dispersed (Var < Mean): very regular or capacity-limited flow" if D < 0.8 else
             "variance ≈ mean, as Poisson predicts")
    head = "Poisson model FITS" if fits else "Poisson model does NOT fit"
    extra = "" if rep.get("stationary", True) else " Rate changes over the video (not stationary)."
    if "periodic_cycle_s" in rep:
        extra += f" Repeating cycle of about {rep['periodic_cycle_s']} s detected (likely a traffic light)."
    return f"{head} (chi-square p = {rep['chi2_p']}); {shape}.{extra}"


def _plot(ts, n, sim, r, rs, lam, rep, path, name):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(11, 11))
    ax[0].plot(ts, n, lw=1.2, label="real N(t)")
    ax[0].plot(ts[:len(sim)], sim[:len(ts)], lw=1.0, alpha=.7, label=rep["simulation"]["type"].split(" (")[0] + " simulation")
    ax[0].axhline(lam, ls="--", c="k", lw=.8, label=f"mean λ = {lam:.2f}")
    ax[0].set(xlabel="time (s)", ylabel="vehicles in zone", title=f"{name}: vehicle-count signal N(t)"); ax[0].legend()
    k = np.arange(0, max(n.max(), sim.max()) + 2)
    ax[1].bar(k - .2, np.bincount(n, minlength=len(k))[:len(k)] / len(n), width=.4, label="real")
    ax[1].bar(k + .2, np.bincount(sim, minlength=len(k))[:len(k)] / len(sim), width=.4, alpha=.7, label="simulated")
    ax[1].plot(k, stats.poisson.pmf(k, lam), "ko-", ms=4, lw=1, label=f"Poisson({lam:.2f}) pmf")
    ax[1].set(xlabel="N", ylabel="probability", title=f"Distribution · dispersion Var/Mean = {rep.get('dispersion_index')}"); ax[1].legend()
    ax[2].plot(np.arange(len(r)), r, label="real R(τ)")
    ax[2].plot(np.arange(len(rs)), rs, alpha=.8, label="simulated R(τ)")
    ax[2].axhline(1 / math.e, ls=":", c="k", lw=.8, label="1/e (decorrelation)")
    ax[2].set(xlabel="lag τ (s)", ylabel="autocorrelation", title="Autocorrelation"); ax[2].legend()
    fig.suptitle(rep["verdict"], fontsize=10, wrap=True)
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(path, dpi=110); plt.close(fig)
