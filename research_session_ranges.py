"""Back-test: would session-aware ranges (use only past windows from the same trading session: Asia / Europe / US) give better
ranges for gold (and bitcoin/oil as a cross-check) than the current global method?  Replays GARNET's own make_range() on ~60
days of real 5-minute bars, exactly as the live updater sees it (only the trailing 7 days of past data at each origin).
Judged by coverage vs the 70%/90% targets and the Winkler interval score (width + penalty for misses; lower = better), with a
paired day-block confidence interval on the score difference. Writes research_session_ranges_report.json."""
import json, sys, datetime as dt
import numpy as np, pandas as pd
import short_range_updater as sru

OUT = "research_session_ranges_report.json"
HZ = {10: 2, 20: 4, 30: 6, 60: 12}
STEP = 6                       # an origin every 30 minutes
LOOK = 7 * 288                 # trailing 7 days, like the live updater


def load(ticker):
    import yfinance as yf
    d = yf.download(ticker, period="60d", interval="5m", progress=False, auto_adjust=True)
    c = d["Close"]
    c = c.iloc[:, 0] if isinstance(c, pd.DataFrame) else c
    c = c.dropna().astype(float)
    c = c[c > 0]
    c.index = pd.to_datetime(c.index, utc=True)
    return c


def winkler(lo, hi, y, alpha):
    return (hi - lo) + (2 / alpha) * np.maximum(lo - y, 0) + (2 / alpha) * np.maximum(y - hi, 0)


def replay(close, asset, flag):
    sru.SESSION_AWARE[asset] = flag
    t_idx = close.index.values.astype("datetime64[s]").astype(np.int64)
    rows = []
    for i in range(LOOK, len(close) - 12, STEP):
        if t_idx[i + 12] - t_idx[i] > 14 * 300:     # market closed inside the window
            continue
        win = close.iloc[i - LOOK + 1:i + 1]
        for m, h in HZ.items():
            r = sru.make_range(win, h, asset, event_widen=False, events=None)
            if r is None:
                continue
            y = float(close.iloc[i + h])
            b = r["base_price"]
            rows.append({"t": close.index[i], "m": m, "y": y, "b": b, "lo70": r["range_low"], "hi70": r["range_high"],
                         "lo90": r["range_low90"], "hi90": r["range_high90"]})
    return pd.DataFrame(rows)


def summarise(a, b):
    """a = current (global), b = session-aware. Returns per-horizon comparison."""
    out = {}
    for m in HZ:
        x, y = a[a.m == m].reset_index(drop=True), b[b.m == m].reset_index(drop=True)
        n = min(len(x), len(y))
        x, y = x.iloc[:n], y.iloc[:n]
        if n < 100:
            out[str(m)] = {"error": f"n={n}"}; continue
        res = {"n": int(n)}
        for lvl, alpha in (("70", 0.30), ("90", 0.10)):
            for tag, d in (("global", x), ("session", y)):
                lo, hi, yy, bb = d[f"lo{lvl}"].values, d[f"hi{lvl}"].values, d.y.values, d.b.values
                res[f"{tag}_cov{lvl}"] = round(float(np.mean((yy >= lo) & (yy <= hi))), 3)
                res[f"{tag}_width{lvl}_pct"] = round(float(np.mean((hi - lo) / bb) * 100), 4)
            sg = winkler(x[f"lo{lvl}"].values, x[f"hi{lvl}"].values, x.y.values, alpha) / x.b.values
            ss = winkler(y[f"lo{lvl}"].values, y[f"hi{lvl}"].values, y.y.values, alpha) / y.b.values
            diff = pd.Series(ss - sg).groupby(pd.to_datetime(x.t).dt.date.values).mean()   # day blocks
            mu, se = float(diff.mean()), float(diff.std(ddof=1) / np.sqrt(len(diff)))
            res[f"score{lvl}_change_pct"] = round(mu / float(np.mean(sg)) * 100, 2)         # negative = session-aware better
            res[f"score{lvl}_ci95_pct"] = [round((mu - 1.96 * se) / float(np.mean(sg)) * 100, 2), round((mu + 1.96 * se) / float(np.mean(sg)) * 100, 2)]
        out[str(m)] = res
    return out


def run_real():
    rep = {"updated_at": dt.datetime.now(dt.timezone.utc).isoformat(), "assets": {}}
    for asset, tk in (("gold", "GC=F"), ("bitcoin", "BTC-USD"), ("oil", "CL=F")):
        c = load(tk)
        a, b = replay(c, asset, False), replay(c, asset, True)
        rep["assets"][asset] = summarise(a, b)
        print(asset, json.dumps(rep["assets"][asset]), flush=True)
    json.dump(rep, open(OUT, "w"), indent=1)
    print("\n==== SUMMARY: session-aware vs current (score change, negative = better; 95% CI) ====")
    for asset, byh in rep["assets"].items():
        for m, r in byh.items():
            if "error" in r:
                continue
            print(f"{asset:8s} {m:>3s}min n={r['n']:4d} | 70%: cov {r['global_cov70']:.2f}->{r['session_cov70']:.2f} score {r['score70_change_pct']:+.1f}% {r['score70_ci95_pct']} | 90%: cov {r['global_cov90']:.2f}->{r['session_cov90']:.2f} score {r['score90_change_pct']:+.1f}% {r['score90_ci95_pct']}")


def selftest():
    rng = np.random.default_rng(5)
    n = 288 * 40
    idx = pd.date_range("2026-01-05", periods=n, freq="5min", tz="UTC")
    hr = idx.hour.values
    sig = np.where(hr < 7, 0.0004, np.where(hr < 13, 0.0008, 0.0016))      # volatility depends on session -> session-aware should win
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 1, n) * sig)), index=idx)
    a, b = replay(close, "gold", False), replay(close, "gold", True)
    s = summarise(a, b)
    good = [v for v in s.values() if "error" not in v]
    assert good and np.mean([v["score70_change_pct"] for v in good]) < 0, s
    # control: homogeneous volatility -> no real difference expected
    close2 = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.001, n))), index=idx)
    s2 = summarise(replay(close2, "gold", False), replay(close2, "gold", True))
    g2 = [v for v in s2.values() if "error" not in v]
    assert abs(np.mean([v["score70_change_pct"] for v in g2])) < 3, s2
    print("selftest ok: session effect detected when present (%.1f%% better), none when absent (%.1f%%)" %
          (-np.mean([v["score70_change_pct"] for v in good]), np.mean([v["score70_change_pct"] for v in g2])))


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else run_real()
