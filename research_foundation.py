"""Foundation-model test for GARNET (gold, oil, Bitcoin, dollar).
Zero-shot pretrained forecasters (Chronos-Bolt, Chronos-2) are run walk-forward on 5-minute prices: at each origin they only see
the past, so there is no leakage from our data. Two questions, judged with the same strict standards as the earlier tests:
 1. DIRECTION: does the sign of the forecast beat a coin flip / the majority-direction baseline? (binomial test, Bonferroni
    over models x assets x horizons, plus a planted-signal positive control and a random-walk negative control)
 2. RANGES: do the model's 70% / 90% bands hold their coverage with narrower width than GARNET's EWMA-volatility bands?
Writes research_foundation_report.json. Nothing in the live answers changes because of this file."""
import json, sys, datetime as dt
import numpy as np, pandas as pd
from scipy.stats import binomtest, norm

ASSETS = {"gold": "GC=F", "oil": "CL=F", "bitcoin": "BTC-USD", "dollar": "DX-Y.NYB"}
HZ = {10: 2, 20: 4, 30: 6, 60: 12}       # minutes -> number of 5-minute bars
MAXH, CTX, STEP, BAR_S = 12, 512, 12, 300  # origins every hour; 512-bar context
MODELS = {"chronos-bolt-small": "amazon/chronos-bolt-small", "chronos-2": "amazon/chronos-2"}
QL = [0.05, 0.15, 0.5, 0.85, 0.95]
Z70, Z90 = norm.ppf(0.85), norm.ppf(0.95)
OUT = "research_foundation_report.json"


def load(ticker):
    import yfinance as yf
    d = yf.download(ticker, period="60d", interval="5m", progress=False, auto_adjust=True)
    c = d["Close"]
    c = c.iloc[:, 0] if isinstance(c, pd.DataFrame) else c
    c = c.dropna().astype(float)
    c = c[c > 0]
    c.index = pd.to_datetime(c.index, utc=True)
    return c


def origins(close):
    """Indices i where the context is full and the price MAXH bars later exists with no gap (market open throughout)."""
    t = close.index.values.astype("datetime64[s]").astype(np.int64)
    out = []
    for i in range(CTX, len(close) - MAXH, STEP):
        if t[i + MAXH] - t[i] <= (MAXH + 2) * BAR_S:
            out.append(i)
    return out


def ewma_sigma(logp):
    r = np.diff(logp)
    v = pd.Series(r ** 2).ewm(alpha=0.03, adjust=False).mean().values
    return np.sqrt(v)  # sigma after bar k is v[k-1]


def load_model(name, repo):
    import torch
    if name == "chronos-2":
        from chronos import Chronos2Pipeline
        return Chronos2Pipeline.from_pretrained(repo, device_map="cpu")
    from chronos import BaseChronosPipeline
    return BaseChronosPipeline.from_pretrained(repo, device_map="cpu", torch_dtype=torch.float32)


def forecast(name, pipe, contexts):
    """contexts: list of 1-D arrays (log price minus last value). Returns array (n, MAXH, len(QL)) of log-price offsets."""
    import torch
    res = []
    for i in range(0, len(contexts), 32):
        b = [torch.tensor(c, dtype=torch.float32) for c in contexts[i:i + 32]]
        if name == "chronos-2":
            q, _ = pipe.predict_quantiles(b, prediction_length=MAXH, quantile_levels=QL)
        else:
            q, _ = pipe.predict_quantiles(b, prediction_length=MAXH, quantile_levels=QL)
        for j in range(len(b)):
            res.append(np.asarray(q[j], dtype=float).reshape(-1, MAXH, len(QL))[0])
    return np.array(res)


def mock_forecast(contexts, sig_list, planted=None, actual=None, rng=None):
    """Selftest stand-in: Normal quantiles from the EWMA sigma (a correct, uninformative model). `planted` makes the median
    point the right way with the given accuracy, to prove the statistics detect a real signal."""
    out = []
    for k, s in enumerate(sig_list):
        h = np.arange(1, MAXH + 1)
        sd = s * np.sqrt(h)
        q = np.stack([norm.ppf(p) * sd for p in QL], axis=1)
        if planted is not None:
            right = rng.random() < planted
            sgn = np.sign(actual[k]) if right else -np.sign(actual[k])
            q = q + sgn * 0.3 * sd[:, None]
        out.append(q)
    return np.array(out)


def evaluate(close, model_fn, tag):
    lp = np.log(close.values)
    ori = origins(close)
    if len(ori) < 100:
        return {"error": f"only {len(ori)} usable origins"}
    sig_all = ewma_sigma(lp)
    ctxs = [lp[i - CTX + 1:i + 1] - lp[i] for i in ori]
    sig = np.array([sig_all[i - 1] for i in ori])
    actual_by_h = {m: np.array([lp[i + h] - lp[i] for i in ori]) for m, h in HZ.items()}
    q = model_fn(ctxs, sig, actual_by_h[60])
    res = {}
    for m, h in HZ.items():
        act = actual_by_h[m]
        keep = act != 0
        med = q[:, h - 1, 2]
        pred_up = med > 0
        up = act > 0
        n = int(keep.sum())
        hits = int((pred_up[keep] == up[keep]).sum())
        # baseline: majority direction of the outcomes seen so far (expanding, past only)
        past_up = np.cumsum(up) - up
        past_n = np.arange(len(up))
        maj = np.where(past_n > 0, past_up / np.maximum(past_n, 1) >= 0.5, True)
        base_hits = int((maj[keep] == up[keep]).sum())
        p = binomtest(hits, n, 0.5).pvalue if n else 1.0
        lo70, hi70, lo90, hi90 = q[:, h - 1, 1], q[:, h - 1, 3], q[:, h - 1, 0], q[:, h - 1, 4]
        cov70 = float(np.mean((act >= lo70) & (act <= hi70)))
        cov90 = float(np.mean((act >= lo90) & (act <= hi90)))
        sd = sig * np.sqrt(h)
        b70 = float(np.mean(np.abs(act) <= Z70 * sd))
        b90 = float(np.mean(np.abs(act) <= Z90 * sd))
        w70 = float(np.mean(hi70 - lo70) / np.mean(2 * Z70 * sd))
        w90 = float(np.mean(hi90 - lo90) / np.mean(2 * Z90 * sd))
        # fair comparison: scale each method's band by ONE constant so it hits exactly 70% / 90% coverage, then compare widths
        def eq_ratio(lo, hi, target):
            c = (lo + hi) / 2
            hw = np.maximum((hi - lo) / 2, 1e-12)
            km = np.quantile(np.abs(act - c) / hw, target)
            ke = np.quantile(np.abs(act) / np.maximum(sd, 1e-12), target)
            return float(np.mean(km * hw) / np.mean(ke * sd))
        eq70, eq90 = eq_ratio(lo70, hi70, 0.70), eq_ratio(lo90, hi90, 0.90)
        res[str(m)] = {"eqcov_width_ratio70": round(eq70, 3), "eqcov_width_ratio90": round(eq90, 3), "n": n, "direction_acc": round(hits / n, 4) if n else None, "majority_baseline": round(base_hits / n, 4) if n else None,
                       "p_vs_coin": round(p, 4), "model_cov70": round(cov70, 3), "ewma_cov70": round(b70, 3), "width_ratio70": round(w70, 3),
                       "model_cov90": round(cov90, 3), "ewma_cov90": round(b90, 3), "width_ratio90": round(w90, 3)}
    return res


def run_real():
    report = {"updated_at": dt.datetime.now(dt.timezone.utc).isoformat(), "models": {}, "controls": {}}
    data = {}
    for a, t in ASSETS.items():
        try:
            data[a] = load(t)
            print(a, len(data[a]), "bars", flush=True)
        except Exception as e:
            print("load failed", a, e)
    n_tests = len(MODELS) * len(data) * len(HZ)
    report["bonferroni_alpha"] = 0.05 / max(n_tests, 1)
    rng = np.random.default_rng(0)
    rw = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.0007, 6000))) * 100, index=pd.date_range("2026-01-05", periods=6000, freq="5min", tz="UTC"))
    for name, repo in MODELS.items():
        try:
            pipe = load_model(name, repo)
        except Exception as e:
            report["models"][name] = {"error": f"load failed: {e}"}
            print("model load failed", name, e, flush=True)
            continue
        fn = lambda c, s, a, p=pipe, n=name: forecast(n, p, c)
        report["models"][name] = {}
        for a, c in data.items():
            try:
                report["models"][name][a] = evaluate(c, fn, f"{name}/{a}")
                print(name, a, json.dumps(report["models"][name][a]), flush=True)
            except Exception as e:
                report["models"][name][a] = {"error": str(e)}
                print("failed", name, a, e, flush=True)
        try:  # negative control: on a pure random walk a real model must NOT find direction
            report["controls"][f"{name}_random_walk"] = evaluate(rw, fn, "rw")
        except Exception as e:
            report["controls"][f"{name}_random_walk"] = {"error": str(e)}
    # positive control for the statistics: planted 60%-accurate forecaster on a random walk
    rng2 = np.random.default_rng(1)
    pf = lambda c, s, a: mock_forecast(c, s, planted=0.60, actual=a, rng=rng2)
    report["controls"]["planted_60pct_signal"] = evaluate(rw, pf, "planted")
    json.dump(report, open(OUT, "w"), indent=1)
    print("\n==== SUMMARY (direction vs coin, Bonferroni alpha %.5f) ====" % report["bonferroni_alpha"])
    for name, byasset in report["models"].items():
        for a, byh in byasset.items():
            if "error" in byh:
                continue
            for m, r in byh.items():
                flag = "PASS" if r["p_vs_coin"] < report["bonferroni_alpha"] and r["direction_acc"] > max(0.5, r["majority_baseline"]) else "no"
                print(f"{name:20s} {a:8s} {m:>3s}min n={r['n']:4d} dir={r['direction_acc']:.3f} base={r['majority_baseline']:.3f} p={r['p_vs_coin']:.3f} {flag} | cov70 {r['model_cov70']:.2f} vs ewma {r['ewma_cov70']:.2f} width x{r['width_ratio70']:.2f} | cov90 {r['model_cov90']:.2f} vs {r['ewma_cov90']:.2f} width x{r['width_ratio90']:.2f} | AT EQUAL COVERAGE width vs EWMA: 70% x{r['eqcov_width_ratio70']:.2f}, 90% x{r['eqcov_width_ratio90']:.2f}")


def selftest():
    rng = np.random.default_rng(3)
    sig_true = 0.0007 * np.exp(0.5 * np.sin(np.arange(6000) / 400))
    lpv = np.cumsum(rng.normal(0, 1, 6000) * sig_true) + np.log(100)
    close = pd.Series(np.exp(lpv), index=pd.date_range("2026-01-05", periods=6000, freq="5min", tz="UTC"))
    honest = lambda c, s, a: mock_forecast(c, s)
    r = evaluate(close, honest, "mock")
    for m, x in r.items():
        assert 0.40 < x["direction_acc"] < 0.60, x
        assert abs(x["model_cov70"] - 0.70) < 0.10 and abs(x["model_cov90"] - 0.90) < 0.07, x
    rng2 = np.random.default_rng(4)
    pr = evaluate(close, lambda c, s, a: mock_forecast(c, s, planted=0.66, actual=a, rng=rng2), "planted")
    assert pr["60"]["direction_acc"] > 0.57 and pr["60"]["p_vs_coin"] < 0.01, pr["60"]
    print("selftest ok: honest model ~50%% direction & calibrated; planted 66%% signal detected (p=%.4f)" % pr["60"]["p_vs_coin"])


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else run_real()
