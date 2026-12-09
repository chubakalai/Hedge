"""ladder_plan - choose the stop and the rescue price of a leveraged long from a touch probability. numpy only.

Idea (same as ladder.py): long at leverage L from P0 with equity E0. Stop at s. After the stop, buy again at leverage L at a
rescue price r chosen so that a return to P0 gives back exactly E0 (fees included). Closed form:
    E1 = equity after the stop,   r = L * P0 / (E0/E1 - 1 + L*(1+maker_fee))
The stop is the tightest one whose rescue lies at least d below it, where d is the drop that is touched within HORIZON with
probability PROB. That d is what the models below estimate.

Commands
  fetch   download candles to CSV   (yahoo: daily history | binance: 1m/5m/1h/1d since 2017, incremental)
  plan    stop / rescue / take-profit ladder from the latest data, for every probability model
  compare walk-forward test of the models: for a target P, how often did price really touch the predicted level?

  python ladder_plan.py fetch --source yahoo
  python ladder_plan.py fetch --source binance --interval 1m
  python ladder_plan.py plan    --csv data/BTCUSDT_binance_1h.csv --horizon 3d --prob 0.7 --lev 2
  python ladder_plan.py compare --csv data/BTC-USD_yahoo_1d.csv   --horizon 90d

Models (a touch = low of any bar inside the horizon reaches the level, not just the close)
  emp-flat / emp-linear / emp-inverse / emp-exp   empirical touch frequency over past start times, weighted by age:
        flat 1 | linear (n-r)/n | inverse 1/r | exp 0.5^(r/halflife).  This is your decay idea, but counting touches
        (path dependent) instead of time spent below the level.
  ewma-gbm   first-passage of a geometric Brownian motion, volatility from an EWMA (halflife, default 11 d = RiskMetrics 0.94)
        P(touch) = Phi((x-m)/s) + exp(2 m x / s^2) Phi((x+m)/s),  x = ln(level/price) < 0,  s = sigma sqrt(T),  m = nu T
        nu = 0 gives the plain 2 Phi(x/s).
CSV columns: open_time (ms UTC), open, high, low, close, volume."""
import argparse, json, math, os, re, sys, time, urllib.error, urllib.request
from datetime import datetime, timezone
from statistics import NormalDist

import numpy as np

ND = NormalDist()
DATA = os.environ.get("DATA_DIR", "data")
BINANCE_HOSTS = ["https://api.binance.com", "https://data-api.binance.vision"]
BINANCE_START = 1502928000000                          # 2017-08-17 00:00 UTC, first BTCUSDT candle
INTERVAL_SEC = {"1m": 60, "3m": 180, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "2h": 7200, "4h": 14400, "1d": 86400}
MODELS = ["emp-flat", "emp-linear", "emp-inverse", "emp-exp", "ewma-gbm"]
HEADER = "open_time,open,high,low,close,volume\n"
MAKER_FEE, TAKER_FEE, HEADROOM = 0.00015, 0.00045, 0.995   # headroom: use 99.5% of the leverage, like ladder.py


# ---------------------------------------------------------------- fetching
def http_json(url, tries=6):
    err = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (ladder_plan)"})
            with urllib.request.urlopen(req, timeout=30) as h:
                return json.load(h)
        except urllib.error.HTTPError as e:
            err = e
            if e.code in (451, 403) and "binance" in url:
                raise                                   # geo block: caller switches host
            time.sleep(min(60, 2 ** k * (5 if e.code in (418, 429) else 1)))
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            err = e
            time.sleep(min(60, 2 ** k))
    raise RuntimeError("request failed: %s (%s)" % (url, err))


def csv_path(source, symbol, interval):
    os.makedirs(DATA, exist_ok=True)
    return os.path.join(DATA, "%s_%s_%s.csv" % (symbol, source, interval))


def last_time(path):
    try:
        with open(path, "rb") as h:
            h.seek(0, 2)
            h.seek(max(0, h.tell() - 400))
            line = h.read().decode().strip().splitlines()[-1]
        return int(line.split(",")[0])
    except (OSError, ValueError, IndexError):
        return None


def stamp(ms):
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M")


def fetch_binance(symbol, interval, path):
    step = INTERVAL_SEC[interval] * 1000
    last = last_time(path)
    start = last + step if last else BINANCE_START
    now, host, total = int(time.time() * 1000), 0, 0
    with open(path, "a", newline="") as out:
        if not last:
            out.write(HEADER)
        while start < now:
            url = "%s/api/v3/klines?symbol=%s&interval=%s&startTime=%d&limit=1000" % (BINANCE_HOSTS[host], symbol, interval, start)
            try:
                raw = http_json(url)
            except urllib.error.HTTPError as e:
                if host + 1 < len(BINANCE_HOSTS):
                    host += 1
                    print("host blocked (%s), switching to %s" % (e.code, BINANCE_HOSTS[host]))
                    continue
                sys.exit("binance refused the request (%s). Binance.com blocks some countries: use a VPN-free mirror or Binance.US "
                         "(change BINANCE_HOSTS and the symbol, e.g. BTCUSD)." % e.code)
            rows = [r for r in raw if r[6] < now]       # closed candles only
            if not rows:
                break
            out.write("".join("%d,%s,%s,%s,%s,%s\n" % (r[0], r[1], r[2], r[3], r[4], r[5]) for r in rows))
            total += len(rows)
            start = rows[-1][0] + step
            if total % 50000 < 1000:
                print("  %s  (%d new rows)" % (stamp(rows[-1][0]), total), flush=True)
            if len(raw) < 1000:
                break
            time.sleep(0.12)                            # ~8 requests/s, far below the weight limit
    print("binance %s %s: %d new rows -> %s" % (symbol, interval, total, path))


def fetch_yahoo(symbol, path):
    now, j = int(time.time()), None
    for host in ("query1", "query2"):
        try:
            j = http_json("https://%s.finance.yahoo.com/v8/finance/chart/%s?period1=0&period2=%d&interval=1d&events=history" % (host, symbol, now))
            break
        except RuntimeError as e:
            print(e)
    if not j or not j["chart"].get("result"):
        sys.exit("yahoo returned no data for %s: %s" % (symbol, (j or {}).get("chart", {}).get("error")))
    res = j["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    rows = []
    for k, t in enumerate(res["timestamp"]):
        vals = [q[c][k] for c in ("open", "high", "low", "close", "volume")]
        if None in vals or (t + 86400) * 1000 > now * 1000:   # skip holes and the unfinished candle of today
            continue
        rows.append("%d,%s,%s,%s,%s,%s\n" % ((t * 1000,) + tuple(vals)))
    with open(path, "w", newline="") as out:
        out.write(HEADER)
        out.writelines(rows)
    print("yahoo %s 1d: %d rows -> %s" % (symbol, len(rows), path))


def cmd_fetch(a):
    if a.source == "yahoo":
        symbol = a.symbol or "BTC-USD"
        fetch_yahoo(symbol, csv_path("yahoo", symbol, "1d"))
    else:
        symbol = a.symbol or "BTCUSDT"
        fetch_binance(symbol, a.interval, csv_path("binance", symbol, a.interval))


# ---------------------------------------------------------------- data
class Bars:
    def __init__(s, path):
        a = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
        s.t = a[:, 0].astype(np.int64)
        s.o, s.h, s.l, s.c = a[:, 1], a[:, 2], a[:, 3], a[:, 4]
        if len(s.t) < 100:
            sys.exit("too little data in %s" % path)
        s.sec = float(np.median(np.diff(s.t))) / 1000
        gaps = int((np.diff(s.t) > 1.5 * s.sec * 1000).sum())
        print("%s: %d bars of %gs, %s .. %s%s" % (os.path.basename(path), len(s.t), s.sec, stamp(s.t[0]), stamp(s.t[-1]),
                                                   ", %d gaps (treated as adjacent bars)" % gaps if gaps else ""))


def dur(text):
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([smhdwy])", text.strip().lower())
    if not m:
        sys.exit("bad duration %r, use e.g. 90d, 6h, 30m, 2y" % text)
    return float(m.group(1)) * {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800, "y": 365 * 86400}[m.group(2)]


def to_bars(text, sec):
    return max(1, int(round(dur(text) / sec)))


def roll_fwd(a, w, fn):
    """out[i] = fn over a[i:i+w], O(n log w)."""
    cur, span = a, 1
    while span * 2 <= w:
        cur = fn(cur[:-span], cur[span:])
        span *= 2
    k = len(a) - w + 1
    return fn(cur[:k], cur[w - span:w - span + k])


def excursions(b, H):
    """For every start bar i (price = close_i): largest drop and largest rise reached by the lows/highs of bars i+1 .. i+H."""
    n = len(b.c)
    m = n - H
    if m < 50:
        sys.exit("history (%d bars) is too short for a horizon of %d bars" % (n, H))
    lo = roll_fwd(b.l, H, np.minimum)
    hi = roll_fwd(b.h, H, np.maximum)
    dn = np.maximum(0.0, (b.c[:m] - lo[1:m + 1]) / b.c[:m])
    up = np.maximum(0.0, (hi[1:m + 1] - b.c[:m]) / b.c[:m])
    return dn, up


def ewma_var(c, hl):
    """v[k] = EWMA variance per bar including the return from bar k to k+1; known at bar k+1."""
    r = np.diff(np.log(c))
    lam = 0.5 ** (1.0 / hl)
    v, prev = np.empty(len(r)), float(np.mean(r[:max(30, int(hl))] ** 2))
    for k, x in enumerate(r.tolist()):
        prev = lam * prev + (1 - lam) * x * x
        v[k] = prev
    return v


# ---------------------------------------------------------------- probability models
class Emp:
    """Weighted empirical distribution of excursions. dist(p): level touched with probability p, prob(d): inverse."""

    def __init__(s, x, w):
        o = np.argsort(-x)
        s.x = x[o]
        cw = np.cumsum(w[o])
        s.cw = cw / cw[-1] if cw[-1] > 0 else np.linspace(1 / len(x), 1, len(x))

    def dist(s, p):
        return float(s.x[min(len(s.x) - 1, int(np.searchsorted(s.cw, p)))])

    def prob(s, d):
        k = int(np.searchsorted(-s.x, -d, side="right"))
        return float(s.cw[k - 1]) if k else 0.0


def gbm_prob(y, s, m):
    """P(touch) of a barrier at log distance y > 0 on the adverse side; s = sigma sqrt(T), m = log drift over T towards the barrier."""
    if s <= 0:
        return 0.0
    e = min(700.0, -2 * m * y / (s * s))
    return min(1.0, ND.cdf((-y - m) / s) + math.exp(e) * ND.cdf((-y + m) / s))


class Fit:
    """Everything a model knows at one time t. Down = drop below the price (rescue), up = rise above it (take-profit)."""

    def __init__(s, emp=None, sig=None, m=0.0):
        s.emp, s.sig, s.m = emp, sig, m

    def dist(s, p, down=True):
        if s.emp:
            return s.emp[0 if down else 1].dist(p)
        m = s.m if down else -s.m
        lo, hi = 1e-9, 8.0
        for _ in range(80):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if gbm_prob(mid, s.sig, m) > p else (lo, mid)
        y = (lo + hi) / 2
        return 1 - math.exp(-y) if down else math.exp(y) - 1

    def prob(s, d, down=True):
        if s.emp:
            return s.emp[0 if down else 1].prob(d)
        y = -math.log(1 - d) if down else math.log(1 + d)
        return gbm_prob(y, s.sig, s.m if down else -s.m)


class Models:
    def __init__(s, b, H, lookback, hl_vol, hl_decay, nu):
        s.b, s.H, s.lb, s.hl_decay = b, H, lookback, hl_decay
        s.dn, s.up = excursions(b, H)
        s.v = ewma_var(b.c, hl_vol)
        s.m = nu * H * b.sec / (365 * 86400)           # log drift over the horizon

    def weights(s, kind, age):
        if kind == "flat":
            return np.ones_like(age)
        if kind == "linear":
            return np.clip((s.lb - age) / s.lb, 1e-12, None)
        if kind == "inverse":
            return 1.0 / age
        return 0.5 ** (age / s.hl_decay)

    def fit(s, name, t, up=False):
        if name == "ewma-gbm":
            return Fit(sig=math.sqrt(s.v[t - 1] * s.H), m=s.m)
        hi_i, lo_i = t - s.H, max(0, t - s.lb)          # only windows that were complete at t
        if hi_i - lo_i < 20:
            return None
        idx = np.arange(lo_i, hi_i + 1)
        w = s.weights(name[4:], (t - idx).astype(float))
        return Fit(emp=(Emp(s.dn[lo_i:hi_i + 1], w), Emp(s.up[lo_i:hi_i + 1], w) if up else None))


# ---------------------------------------------------------------- stop / rescue maths
def build_ladder(P0, E0, L, d, rescues, min_stop, maker=MAKER_FEE, taker=TAKER_FEE):
    """Level 0 = the initial long, then `rescues` rescue buys. Each stop is the tightest one with (stop - rescue)/stop >= d."""
    Lp = L * HEADROOM
    entry, Ein, pos, out = P0, E0, Lp * E0 / P0, []
    for k in range(rescues + 1):
        def at(s):
            E1 = Ein + pos * (s - entry) - taker * pos * s
            if E1 <= 0.1 * E0:
                return None
            r = Lp * P0 / (E0 / E1 - 1 + Lp * (1 + maker))
            S2 = Lp * E1 / r
            return {"stop": s, "E1": E1, "r": r, "S2": S2, "gap": (s - r) / s,
                    "back": E1 - maker * S2 * r + S2 * (P0 - r)}      # equity when price is back at P0: must be E0
        hi, lo = entry * (1 - min_stop), entry * (1 - 0.8 / L)
        grid = [at(hi + (lo - hi) * j / 400) for j in range(401)]
        good = [j for j, c in enumerate(grid) if c and c["gap"] >= d]
        if good:
            j = good[0]
            c = grid[j]
            if j > 0:
                a, b = hi + (lo - hi) * (j - 1) / 400, c["stop"]
                for _ in range(40):
                    mid = (a + b) / 2
                    cm = at(mid)
                    if cm and cm["gap"] >= d:
                        b, c = mid, cm
                    else:
                        a = mid
            weak = False
        else:
            valid = [c for c in grid if c]
            if not valid:
                break
            c, weak = max(valid, key=lambda x: x["gap"]), True        # deepest affordable stop, rescue gap still too small
        out.append({**c, "level": k, "entry": entry, "pos": pos, "weak": weak, "stop_drop": 1 - c["stop"] / entry})
        entry, Ein, pos = c["r"], c["E1"] - maker * c["S2"] * c["r"], c["S2"]
    return out


# ---------------------------------------------------------------- commands
def setup(a):
    b = Bars(a.csv)
    H = to_bars(a.horizon, b.sec)
    lb = to_bars(a.lookback, b.sec) if a.lookback else max(12 * H, to_bars("30d", b.sec))
    lb = min(lb, len(b.c) - H - 2)
    hl_vol = to_bars(a.vol_halflife, b.sec)
    hl_dec = to_bars(a.decay_halflife, b.sec) if a.decay_halflife else max(1, lb // 3)
    print("horizon %d bars | lookback %d bars | vol halflife %d bars | decay halflife %d bars" % (H, lb, hl_vol, hl_dec))
    return b, H, Models(b, H, lb, hl_vol, hl_dec, a.nu)


def cmd_plan(a):
    b, H, M = setup(a)
    t = len(b.c) - 1
    price = a.entry or float(b.c[-1])
    print("last close %.2f | entry P0 %.2f | E0 %.2f | leverage %gx | probability %g%% within %s\n" % (b.c[-1], price, a.equity, a.lev, a.prob * 100, a.horizon))
    fits = {}
    for name in MODELS:
        f = M.fit(name, t, up=True)
        if f:
            fits[name] = f
    for name, f in fits.items():
        d = f.dist(a.prob, True)
        lad = build_ladder(price, a.equity, a.lev, d, a.levels, a.min_stop)
        print("== %s: rescue must lie %.2f%% below its stop" % (name, d * 100))
        print("  lvl   entry      stop    drop   P(stop)  equity@stop   rescue    gap  P(fill)   size   back@P0")
        for r in lad:
            ps = f.prob(r["stop_drop"], True)
            print("  %3d %9.2f %9.2f %6.2f%% %7.1f%% %11.2f %9.2f %6.2f%% %7.1f%% %7.4f %9.2f%s" % (
                r["level"], r["entry"], r["stop"], r["stop_drop"] * 100, ps * 100, r["E1"], r["r"], r["gap"] * 100,
                f.prob(r["gap"], True) * 100, r["S2"], r["back"], "  (weak: gap < wanted)" if r["weak"] else ""))
        if not lad:
            print("  no affordable stop at this leverage")
        u = f.dist(a.tp_prob, False)
        tp = price * (1 + u)
        Ep = a.equity + (a.lev * HEADROOM * a.equity / price) * (tp - price)
        print("  take-profit (touched with %g%%): %.2f (+%.2f%%) -> equity %.2f (%+.1f%%), then cut to 1x spot-like long\n" % (
            a.tp_prob * 100, tp, u * 100, Ep, (Ep / a.equity - 1) * 100))
    print("Cross-check: P(fill) of the rescue gap chosen by one model, as seen by every other model (level 0)")
    names = list(fits)
    print("  chosen by \\ judged by " + "".join("%12s" % n for n in names))
    for n1 in names:
        d = fits[n1].dist(a.prob, True)
        print("  %-21s" % n1 + "".join("%11.1f%%" % (fits[n2].prob(d, True) * 100) for n2 in names))


def cmd_compare(a):
    b, H, M = setup(a)
    n, m = len(b.c), len(b.c) - H
    start = min(m - 10, max(M.lb + H, 10 * H, 200)) if m > M.lb + H + 10 else H + 30
    ts = np.unique(np.linspace(start, m - 1, min(a.tests, m - start)).astype(int))
    grid = [float(x) for x in a.grid.split(",")]
    indep = (m - start) / H
    print("%d test times between %s and %s (about %.0f independent horizons: overlapping tests are strongly correlated)\n" % (
        len(ts), stamp(b.t[start]), stamp(b.t[m - 1]), indep))
    print("hit rate = share of tests where the low really reached the predicted level; it should equal the target P.")
    print("below target = the model is too optimistic (rescue fills less often than planned); above = conservative.\n")
    print("%-12s" % "model" + "".join("   P=%2d%% hit / d" % (p * 100) for p in grid) + "   mean|hit-P|")
    for name in MODELS:
        hits, ds, cnt = np.zeros(len(grid)), np.zeros(len(grid)), 0
        for t in ts:
            f = M.fit(name, int(t))
            if not f:
                continue
            cnt += 1
            for j, p in enumerate(grid):
                d = f.dist(p, True)
                ds[j] += d
                hits[j] += M.dn[t] >= d
        if not cnt:
            print("%-12s not enough history" % name)
            continue
        hits, ds = hits / cnt, ds / cnt
        print("%-12s" % name + "".join("   %5.1f%% / %5.2f%%" % (h * 100, d * 100) for h, d in zip(hits, ds)) +
              "   %6.1f pts" % (np.mean(np.abs(hits - np.array(grid))) * 100))
    print("\nAt equal calibration, a smaller d (tighter rescue gap) means a tighter stop, so sharper is better.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--source", choices=["yahoo", "binance"], required=True)
    f.add_argument("--symbol")
    f.add_argument("--interval", default="1h", choices=list(INTERVAL_SEC), help="binance only (yahoo is always 1d)")
    for name in ("plan", "compare"):
        p = sub.add_parser(name)
        p.add_argument("--csv", required=True)
        p.add_argument("--horizon", default="90d", help="how long the rescue order may wait, e.g. 90d, 3d, 6h")
        p.add_argument("--lookback", help="history used by the empirical models (default max(12 x horizon, 30d))")
        p.add_argument("--vol-halflife", default="11d", help="EWMA halflife, 11d is RiskMetrics 0.94 on daily data")
        p.add_argument("--decay-halflife", help="halflife of emp-exp (default lookback/3)")
        p.add_argument("--nu", type=float, default=0.0, help="annual log drift for ewma-gbm, 0 = plain 2*Phi(x/s)")
        if name == "plan":
            p.add_argument("--prob", type=float, default=0.7)
            p.add_argument("--lev", type=float, default=2.0)
            p.add_argument("--equity", type=float, default=100.0)
            p.add_argument("--entry", type=float, help="P0, default last close")
            p.add_argument("--levels", type=int, default=3, help="number of rescues")
            p.add_argument("--min-stop", type=float, default=0.005, help="closest stop, fraction of entry")
            p.add_argument("--tp-prob", type=float, default=0.5)
        else:
            p.add_argument("--grid", default="0.3,0.5,0.7,0.9")
            p.add_argument("--tests", type=int, default=400)
    a = ap.parse_args()
    {"fetch": cmd_fetch, "plan": cmd_plan, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
