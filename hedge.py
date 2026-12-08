"""Hedge - BTC perp on Hyperliquid, stdlib only (signing comes from ht.py).
Usage: python hedge.py test    place a ~$11 order, close it again, exit 0 only if it worked
       python hedge.py         run: every STEP s update the ideal position and trade the hedge to it, serve the web panel
       python hedge.py --adopt like run, but accept an already open BTC position (it will be traded to the hedge target)
Env:   HL_KEY    funded account key or approved API wallet (orders)
       WEB_PASS  password for the web panel (required when running; user name is ignored)
       DATA_DIR  where hedge.json lives (default ~/myloc), HTTP_PORT (default 8000)

Model
  The perp account's equity (margin + unrealised pnl) is always fully deployed in a virtual "ideal" long:
      S* = equity x LEV / price.
  Equity above the ideal: S grows to S*, entry becomes the size-weighted average of the old entry and the price now.
  Equity below the ideal: S shrinks to S*, entry stays.
  Mode ramp (default): hedge = S x ramp(r), r = price / entry - 1, 0 at r <= -BAND/2, 1 at r >= +BAND/2, linear between;
  BAND 0 is all or nothing around the entry.
  Mode whipsaw: the exchange position (the hedge) is S x f(z), a whipsaw on z = (price - entry) / sigma, sigma = std of the price
  over the last WINDOW seconds (default 5 min). Knots (z, f): (-3,0) (-1,1) (0,0.5) (+1,0) (+3,1), constant beyond
  +-3, linear or cosine-smoothed in between. Few trades inside the range, so little spread and slippage paid.
  No trading until WARMUP seconds of price history exist.

Orders (maker first)
  A hedge change is worked as a post-only limit order on the favourable side of the mid (buy below, sell above), at
  offset d. d is the distance price has reached within FILL_WAIT (2 min) in FILL_PROB of the recent 2-minute windows
  (empirical quantile of the last hour of prices; before 20 min of history exist: Gaussian touch probability
  P = 2 x Phi(-d / (sigma x sqrt(T))) solved for d). d is never below MIN_OFFSET (maker fee plus a margin), so a fill is
  better than the mid by more than the fee. When the needed order changes (side, or size by more than REPRICE_TOL) the old order is cancelled and a new one placed;
  price drift alone does not reprice it, that would only throw away its queue position.
  If the need is still open after FILL_WAIT seconds, the order is cancelled and the remainder is taken with an IOC order.
  Ledger: every exchange fill is stored in fills.jsonl with the mid at the moment the need began (shortfall in bp vs that
  mid, fee, maker or taker, seconds to fill) next to what an IOC order at that moment would have cost (half the spread
  plus the taker fee). The panel shows both, so the maker rule can be judged on real fills.
  Touch is not fill (queue position), and a maker fill can be adverse selection: the offset is an estimate, not a promise."""
import base64, hmac, json, logging, math, os, sys, threading, time
from collections import deque
from statistics import NormalDist
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ht import address, post, send, secret, statuses, wire

COIN = "BTC"
DEFAULTS = {"lev": 10.0, "step": 5, "mode": "ramp", "band": 0.002, "shape": "linear", "window": 300, "fill_prob": 0.7}   # leverage, seconds per tick, linear|smooth, sigma window s
FILL_WAIT = 120                                      # seconds a maker order may work before crossing the spread
MAKER_FEE = 0.00015                                  # 0.015%: base maker fee, check your tier
MIN_OFFSET = MAKER_FEE + 0.00005                     # never rest closer to the mid than fee + 0.005%
MAX_OFFSET = 0.003                                   # nor further than 0.3%
REPRICE_TOL = 0.05                                   # a resting order is replaced when the need changes side or size by more than 5% (0 = any change)
EMP_MIN = 1200                                       # seconds of history before the empirical quantile is used
LONG_SPAN = 3600                                     # seconds of price history kept for the offset
LONG = deque()                                       # (time, price)
TAKER_FEE = 0.00045                                  # 0.045%: base taker fee, only used for the IOC benchmark
EP = {"ref": None, "since": None, "bench": None}     # current/last episode: mid when the need began, when, IOC benchmark cost in bp
ORD = {}                                             # oid -> the need (ref, since, bench) it was placed for
FILLS, SEEN, LEDGER = [], set(), {"ms": 0}           # fills (this bot only), their ids, where to resume the fill query
WORK = {"side": None, "since": None, "off": None}    # current need: side, when it began, last offset
KNOTS = [(-3, 0.0), (-1, 1.0), (0, 0.5), (1, 0.0), (3, 1.0)]   # (z, fraction of the ideal position hedged)
SIGMA_FLOOR = 0.0002                                 # sigma is at least 0.02% of price, so a dead-flat market cannot flip the hedge
WARMUP = 60                                          # seconds of history needed before any trading
HIST = deque()                                       # (time, price) over the last WINDOW seconds
SLIP = 0.01                                          # IOC limit 1% through mid
MIN_ORDER = 10.0                                     # usd, exchange minimum (reduce-only closes are exempt)
DIR = os.environ.get("DATA_DIR", os.path.expanduser("~/myloc")).rstrip("/")
STATE = os.path.join(DIR, "hedge.json")
FILLS_FILE = os.path.join(DIR, "fills.jsonl")
PORT = int(os.environ.get("HTTP_PORT", "8000"))
log = logging.getLogger("hedge")
LOCK = threading.Lock()
VIEW = {}                                            # latest numbers for the web panel
X = {}                                               # exchange constants: idx, dec, maxlev


# ---- state: {"S": float|None, "entry": float|None, "cfg": {lev, step, shape, window}} ----
def load():
    try:
        with open(STATE) as h:
            st = json.load(h)
    except (OSError, ValueError):
        st = {}
    st.setdefault("S", None)
    st.setdefault("entry", None)
    st["cfg"] = {**DEFAULTS, **st.get("cfg", {})}
    return st


def store(st):
    os.makedirs(DIR, exist_ok=True)
    with open(STATE + ".tmp", "w") as h:
        json.dump(st, h, indent=1)
    os.replace(STATE + ".tmp", STATE)


# ---- exchange ----
def meta():
    u = post("/info", {"type": "meta"})["universe"]
    i = next(i for i, m in enumerate(u) if m["name"] == COIN)
    X.update(idx=i, dec=u[i]["szDecimals"], maxlev=float(u[i]["maxLeverage"]))


def snapshot(me):
    """price, signed BTC position size, account equity."""
    price = float(post("/info", {"type": "allMids"})[COIN])
    acct = post("/info", {"type": "clearinghouseState", "user": me})
    pos = sum(float(p["position"]["szi"]) for p in acct["assetPositions"] if p["position"]["coin"] == COIN)
    return price, pos, float(acct["marginSummary"]["accountValue"])


def order(price, size, buy, reduce_only):
    px = wire(float("%.5g" % (price * (1 + SLIP if buy else 1 - SLIP))))
    o = {"a": X["idx"], "b": buy, "p": px, "s": wire(size), "r": reduce_only, "t": {"limit": {"tif": "Ioc"}}}
    log.info("order %s %s size %s limit %s reduce-only %s", COIN, "BUY" if buy else "SELL", o["s"], px, reduce_only)
    res = send({"type": "order", "orders": [o], "grouping": "na"}, KEY)
    for s in statuses(res) or [{"error": json.dumps(res)}]:
        if "filled" in s:
            log.info("FILLED size %s avg %s", s["filled"].get("totalSz"), s["filled"].get("avgPx"))
            track(s["filled"].get("oid"), "taker")
        else:
            log.error("order: %s", json.dumps(s))
    return res


def ok(res):
    sts = statuses(res)
    return bool(sts) and all("filled" in s for s in sts)


def set_leverage(lev):
    lev = int(min(lev, X["maxlev"]))
    for cross in (True, False):                       # cross first, isolated if refused
        res = send({"type": "updateLeverage", "asset": X["idx"], "isCross": cross, "leverage": lev}, KEY)
        if res.get("status") == "ok":
            log.info("leverage %dx %s", lev, "cross" if cross else "isolated")
            return True
    log.error("leverage not set: %s", json.dumps(res))
    return False


def track(oid, kind):
    """Remember which need an order belongs to, so its fills are judged against the right decision mid."""
    if oid is None:
        return
    ORD[oid] = {"ref": EP["ref"], "since": EP["since"], "bench": EP["bench"], "placed": time.time(), "kind": kind}
    while len(ORD) > 500:
        ORD.pop(next(iter(ORD)))


def maker(px, size, buy, reduce_only):
    """One post-only limit order. Returns its oid when it rests, else None (it would have crossed, or was refused)."""
    pxs = wire(float("%.5g" % px))
    o = {"a": X["idx"], "b": buy, "p": pxs, "s": wire(size), "r": reduce_only, "t": {"limit": {"tif": "Alo"}}}
    log.info("maker %s %s size %s limit %s reduce-only %s", COIN, "BUY" if buy else "SELL", o["s"], pxs, reduce_only)
    res = send({"type": "order", "orders": [o], "grouping": "na"}, KEY)
    for s in statuses(res) or [{"error": json.dumps(res)}]:
        if "resting" in s:
            log.info("RESTING oid %s", s["resting"]["oid"])
            track(s["resting"]["oid"], "maker")
            return s["resting"]["oid"]
        if "filled" in s:
            log.info("FILLED size %s avg %s", s["filled"].get("totalSz"), s["filled"].get("avgPx"))
            track(s["filled"].get("oid"), "maker")
        else:
            log.warning("maker order not placed: %s", json.dumps(s))
    return None


def cancel(orders):
    """Cancel these orders. False if any failed (usually: it filled meanwhile), then the caller waits for the next tick."""
    res = send({"type": "cancel", "cancels": [{"a": X["idx"], "o": o["oid"]} for o in orders]}, KEY)
    sts = statuses(res)
    good = bool(sts) and all(s == "success" for s in sts)
    if not good:
        log.info("cancel not confirmed (%s): re-evaluating next tick", json.dumps(res))
    return good


def offset(buy, cfg):
    """Distance below (buy) or above (sell) the mid, as a fraction of price, at which a resting order has been reached
    within FILL_WAIT in cfg['fill_prob'] of recent windows. None until enough history exists."""
    pts, p = list(LONG), cfg["fill_prob"]
    if len(pts) < 10:
        return None
    d = None
    if pts[-1][0] - pts[0][0] >= EMP_MIN:
        exc = []
        for i, (t0, p0) in enumerate(pts):
            if t0 + FILL_WAIT > pts[-1][0]:
                break
            lo = hi = p0
            for t, q in pts[i:]:
                if t > t0 + FILL_WAIT:
                    break
                lo, hi = min(lo, q), max(hi, q)
            exc.append((p0 - lo) / p0 if buy else (hi - p0) / p0)
        if len(exc) >= 100:
            exc.sort()
            d = exc[min(len(exc) - 1, int((1 - p) * len(exc)))]      # exceeded in a fraction p of the windows
    if d is None:                                                      # Gaussian: P(touch) = 2 Phi(-d / sigma_T)
        r2 = [((b / a - 1) ** 2) / max(tb - ta, 1e-9) for (ta, a), (tb, b) in zip(pts, pts[1:])]
        sigma_t = math.sqrt(sum(r2) / len(r2) * FILL_WAIT)
        d = -sigma_t * NormalDist().inv_cdf(p / 2)
    return max(MIN_OFFSET, min(MAX_OFFSET, d))


# ---- execution ledger ----
def load_fills():
    try:
        with open(FILLS_FILE) as h:
            for line in h:
                try:
                    FILLS.append(json.loads(line))
                    SEEN.add(FILLS[-1]["tid"])
                except (ValueError, KeyError):
                    pass
    except OSError:
        pass
    LEDGER["ms"] = int(((FILLS[-1]["t"] - 120) if FILLS else time.time()) * 1000)
    del FILLS[:-5000]


def ledger_update(me):
    """Pull new fills from the exchange and file them against the current episode (the need that is, or last was, open)."""
    new = []
    for f in post("/info", {"type": "userFillsByTime", "user": me, "startTime": LEDGER["ms"]}):
        tid = str(f.get("tid") or f.get("hash"))
        if f["coin"] != COIN or tid in SEEN:
            continue
        SEEN.add(tid)
        o = ORD.get(f.get("oid")) or {}                  # exact attribution: the need this very order was placed for
        if not o:
            log.warning("fill of oid %s is not one of this bot's orders (manual or test order, or placed before a restart): "
                        "stored, left out of the statistics", f.get("oid"))
        new.append({"t": f["time"] / 1000, "side": f["side"], "sz": float(f["sz"]), "px": float(f["px"]),
                    "fee": float(f.get("fee", 0)), "taker": bool(f.get("crossed")), "ref": o.get("ref"),
                    "since": o.get("since"), "bench": o.get("bench"), "placed": o.get("placed"), "oid": f.get("oid"),
                    "tid": tid})
    if new:
        os.makedirs(DIR, exist_ok=True)
        with open(FILLS_FILE, "a") as h:
            h.writelines(json.dumps(r) + "\n" for r in new)
        FILLS.extend(new)
        del FILLS[:-5000]
        LEDGER["ms"] = int(max(r["t"] for r in new) * 1000) - 120000
        for r in new:
            log.info("ledger %s %s %.5f @ %.1f %s shortfall %+.2f bp fee %.2f bp", COIN, "BUY" if r["side"] == "B" else "SELL",
                     r["sz"], r["px"], "TAKER" if r["taker"] else "maker",
                     (1 if r["side"] == "B" else -1) * (r["px"] / r["ref"] - 1) * 1e4 if r["ref"] else 0.0,
                     r["fee"] / (r["px"] * r["sz"]) * 1e4)


def bench_bps(price):
    """What an IOC order right now would cost vs the mid: half the spread plus the taker fee, in bp."""
    try:
        b = post("/info", {"type": "l2Book", "coin": COIN})["levels"]
        half = (float(b[1][0]["px"]) - float(b[0][0]["px"])) / 2 / price
    except Exception:
        half = 0.0
    return (half + TAKER_FEE) * 1e4


def stats(cut):
    """Size-weighted shortfall, fee, net cost (bp of notional), seconds to fill, for all / maker / taker fills since cut."""
    rows = [r for r in FILLS if r["t"] >= cut and r.get("ref")]
    out = {}
    for k, sel in (("all", lambda r: True), ("maker", lambda r: not r["taker"]), ("taker", lambda r: r["taker"])):
        N = sh = fe = tt = tw = 0.0
        c = 0
        for r in rows:
            if not sel(r):
                continue
            n = r["px"] * r["sz"]
            N, c = N + n, c + 1
            sh += (1 if r["side"] == "B" else -1) * (r["px"] / r["ref"] - 1) * 1e4 * n
            fe += r["fee"] * 1e4
            if r.get("since"):
                tt, tw = tt + (r["t"] - r["since"]) * n, tw + n
        out[k] = {"n": N, "cnt": c, "short": sh / N if N else 0, "fee": fe / N if N else 0,
                  "net": (sh + fe) / N if N else 0, "ttf": tt / tw if tw else 0}
    out["foreign"] = sum(1 for r in FILLS if r["t"] >= cut and not r.get("ref"))
    N = out["all"]["n"]
    out["bench"] = sum(r["px"] * r["sz"] * (r.get("bench") or 0) for r in rows) / N if N else 0
    out["saved"] = (out["bench"] - out["all"]["net"]) * N / 1e4
    return out


def work(me, price, have, want, cfg, now):
    """Move the exchange position from have to want: resting post-only order, replaced when stale, taker after FILL_WAIT."""
    gap = round(want - have, X["dec"])
    closing = want == 0 and have != 0                  # a full close may be under the minimum
    need = bool(gap) and (abs(gap) * price >= MIN_ORDER or (closing and abs(have) * price < MIN_ORDER))
    orders = [o for o in post("/info", {"type": "openOrders", "user": me}) if o["coin"] == COIN]
    buy = gap > 0
    if need and len(orders) == 1 and WORK["since"] is not None and now - WORK["since"] < FILL_WAIT:
        o = orders[0]
        if (o["side"] == "B") == buy and abs(float(o["sz"]) - abs(gap)) <= REPRICE_TOL * abs(gap):
            return                                     # still a good resting order: leave it in the queue
    if orders and not cancel(orders):
        return
    if not need:
        WORK.update(side=None, since=None)
        return
    if WORK["side"] != buy or WORK["since"] is None:
        WORK.update(side=buy, since=now)
        EP.update(ref=price, since=now, bench=bench_bps(price))
    reduce_only = have * gap < 0 and abs(gap) <= abs(have)
    if now - WORK["since"] >= FILL_WAIT:
        log.info("need began %.0f s ago and is not filled, crossing the spread", now - WORK["since"])
        order(price, abs(gap), buy, reduce_only)
        return
    d = offset(buy, cfg)
    if d is not None:
        WORK["off"] = d
        maker(price * (1 - d if buy else 1 + d), abs(gap), buy, reduce_only)


# ---- strategy ----
def ramp(r, band):
    """0 at r <= -band/2, 1 at r >= +band/2, linear between. band 0: all or nothing around the entry (0.5 exactly at it)."""
    if band <= 0:
        return 1.0 if r > 0 else 0.0 if r < 0 else 0.5
    return min(1.0, max(0.0, (r + band / 2) / band))


def whipsaw(z, shape):
    """Fraction of the ideal position to hold: piecewise through KNOTS, constant outside +-3 sigma."""
    if z <= KNOTS[0][0]:
        return KNOTS[0][1]
    for (z0, f0), (z1, f1) in zip(KNOTS, KNOTS[1:]):
        if z <= z1:
            t = (z - z0) / (z1 - z0)
            if shape == "smooth":
                t = (1 - math.cos(math.pi * t)) / 2
            return f0 + (f1 - f0) * t
    return KNOTS[-1][1]


def update_ideal(st, price, equity, lev):
    """Deploy all equity: grow S (averaging the entry) or shrink S (entry unchanged)."""
    target = max(0.0, equity) * lev / price
    S, entry = st["S"], st["entry"]
    if S is None or entry is None:
        st["S"], st["entry"] = target, price
    elif target > S:
        st["entry"] = (S * entry + (target - S) * price) / target
        st["S"] = target
    else:
        st["S"] = target


def tick(st, me):
    cfg = st["cfg"]
    price, have, equity = snapshot(me)
    now = time.time()
    try:
        ledger_update(me)
    except Exception as e:
        log.warning("ledger update failed: %s", e)
    HIST.append((now, price))
    LONG.append((now, price))
    while LONG[0][0] < now - LONG_SPAN:
        LONG.popleft()
    while HIST[0][0] < now - cfg["window"]:
        HIST.popleft()
    update_ideal(st, price, equity, min(cfg["lev"], X["maxlev"]))
    S, entry = st["S"], st["entry"]
    ps = [p for _, p in HIST]
    mean = sum(ps) / len(ps)
    sigma = max(math.sqrt(sum((p - mean) ** 2 for p in ps) / len(ps)), SIGMA_FLOOR * price)
    z = (price - entry) / sigma
    frac = ramp(price / entry - 1, cfg["band"]) if cfg["mode"] == "ramp" else whipsaw(z, cfg["shape"])
    ready = now - HIST[0][0] >= WARMUP
    want = round(S * frac, X["dec"]) if ready else have      # warming up: hold what we have
    log.debug("mid %.1f equity %.4f S %.6f entry %.1f sigma %.1f z %+.2f f %.2f want %.6f have %.6f", price, equity, S, entry, sigma, z, frac, want, have)
    work(me, price, have, want, cfg, now)
    store(st)
    with LOCK:
        VIEW.update(ts=time.time(), price=price, entry=entry, equity=equity, ideal=S, hedge=have, want=want,
                    frac=frac, z=z, offset=WORK["off"], work_side=WORK["side"], work_age=None if WORK["since"] is None else now - WORK["since"], sigma=sigma, ready=ready, leverage=abs(have) * price / equity if equity > 0 else 0.0,
                    ideal_lev=S * price / equity if equity > 0 else 0.0, cfg=dict(cfg), maxlev=X["maxlev"], error=None,
                    ledger={"day": stats(now - 86400), "all": stats(0)})


def test(me):
    price, _, _ = snapshot(me)
    size = math.ceil(11.0 / price * 10 ** X["dec"]) / 10 ** X["dec"]
    buy_ok = ok(order(price, size, True, False))
    time.sleep(2)
    price, held, _ = snapshot(me)
    sell_ok = held == 0 or ok(order(price, abs(held), held < 0, True))
    price, _, _ = snapshot(me)
    size = math.ceil(11.0 / (price * 0.95) * 10 ** X["dec"]) / 10 ** X["dec"]
    oid = maker(price * 0.95, size, True, False)       # far below the market: must rest, then cancel
    rest_ok = oid is not None and cancel([{"oid": oid}])
    log.info("test: open %s close %s maker rest+cancel %s", buy_ok, sell_ok, rest_ok)
    return buy_ok and sell_ok and rest_ok


# ---- web ----
PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Hedge</title><style>
:root{--bg:#fff;--fg:#111;--mut:#666;--card:#f3f3f3}@media(prefers-color-scheme:dark){:root{--bg:#161616;--fg:#eee;--mut:#999;--card:#242424}}
body{font:15px system-ui,sans-serif;background:var(--bg);color:var(--fg);max-width:620px;margin:1.5rem auto;padding:0 1rem}
.g{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:.6rem}.c{background:var(--card);border-radius:8px;padding:.7rem}
.c b{display:block;font-size:1.25rem;margin-top:.2rem}.m{color:var(--mut);font-size:.8rem}
label{display:block;margin:.6rem 0 .2rem}input,button{font:inherit;padding:.4rem;border-radius:6px;border:1px solid var(--mut);background:var(--bg);color:var(--fg)}
button{margin-top:.8rem;cursor:pointer}table{width:100%;border-collapse:collapse}td,th{text-align:right;padding:.2rem}td:first-child,th:first-child{text-align:left}</style>
<h2>BTC hedge</h2><div class=g id=g></div><p class=m id=u></p>
<h3>Execution ledger</h3><div id=lg></div>
<h3>Configuration</h3><form id=f onsubmit="return save(event)">
<label>Rule</label><select id=mode><option value=ramp>ramp</option><option value=whipsaw>whipsaw</option></select>
<label>Ramp band in % of price (0 = all or nothing at the entry)</label><input id=band type=number step=any min=0 max=5>
<label>Whipsaw curve between the knots</label><select id=shape><option value=linear>linear</option><option value=smooth>sinusoidal</option></select>
<label>Std window, seconds</label><input id=window type=number step=1 min=60 max=1800>
<label>Fill probability within 2 min, % (higher = rests closer to the mid, fills sooner, saves less)</label><input id=fp type=number step=any min=30 max=95>
<label>Leverage</label><input id=lev type=number step=any min=1>
<label>Frequency, seconds per update</label><input id=step type=number step=1 min=1 max=60>
<br><button>Save</button> <span id=s class=m></span></form>
<script>
let first=true;const $=i=>document.getElementById(i),n=(x,d)=>Number(x).toFixed(d);
function card(t,v,s){return '<div class=c><span class=m>'+t+'</span><b>'+v+'</b><span class=m>'+(s||'')+'</span></div>'}
function row(k,x,t){return '<tr><td>'+k+'</td>'+(x.n?'<td>'+n(x.n/t*100,0)+'%</td><td>'+n(x.short,2)+'</td><td>'+n(x.fee,2)+'</td><td>'+n(x.net,2)+'</td><td>'+n(x.ttf,0)+'</td>':'<td colspan=5>-</td>')+'</tr>'}
function led(t,s){if(!s||!s.all.n)return '<p class=m>'+t+': no fills yet</p>';return '<p><b>'+t+'</b> - '+s.all.cnt+' fills, $'+n(s.all.n,0)+' traded</p><table><tr><th></th><th>share</th><th>shortfall bp</th><th>fee bp</th><th>net bp</th><th>fill s</th></tr>'+row('all',s.all,s.all.n)+row('maker',s.maker,s.all.n)+row('taker',s.taker,s.all.n)+'</table><p class=m>IOC at the decision would have cost '+n(s.bench,2)+' bp; saved $'+n(s.saved,4)+(s.foreign?' - '+s.foreign+' fill(s) not from this bot, left out':'')+'</p>'}
async function poll(){try{const d=await (await fetch('/api/state')).json();if(!d.price){$('u').textContent='waiting for first update';return}
$('g').innerHTML=card('Price',n(d.price,1))+card('Average entry (ideal)',n(d.entry,1),'z '+n(d.z,2)+' - sd '+n(d.sigma,1))
+card('Margin (equity)','$'+n(d.equity,4))+card('Effective leverage',n(d.leverage,2)+'x','ideal '+n(d.ideal_lev,2)+'x')
+card('Working order',d.work_side===null?'none':(d.work_side?'buy':'sell')+' '+n(d.work_age||0,0)+'s','offset '+(d.offset==null?'-':n(d.offset*100,3)+'%'))+card('Hedged position',n(d.hedge,5)+' BTC','$'+n(d.hedge*d.price,2)+' - target '+n(d.want,5))
+card('Ideal position',n(d.ideal,5)+' BTC','$'+n(d.ideal*d.price,2)+' - hedged '+n(d.frac*100,1)+'%');
if(d.ledger)$('lg').innerHTML=led('Last 24 h',d.ledger.day)+led('All time',d.ledger.all);
$('u').textContent='updated '+new Date(d.ts*1000).toLocaleTimeString()+(d.ready?'':' - warming up, not trading yet')+(d.error?' - ERROR: '+d.error:'');
if(first){$('mode').value=d.cfg.mode;$('band').value=n(d.cfg.band*100,4);$('shape').value=d.cfg.shape;$('window').value=d.cfg.window;$('fp').value=n(d.cfg.fill_prob*100,0);$('lev').value=d.cfg.lev;$('step').value=d.cfg.step;first=false}}catch(e){$('u').textContent='connection lost'}}
async function save(e){e.preventDefault();const r=await fetch('/api/config',{method:'POST',body:JSON.stringify({mode:$('mode').value,band:$('band').value/100,shape:$('shape').value,window:+$('window').value,fill_prob:$('fp').value/100,lev:+$('lev').value,step:+$('step').value})});
$('s').textContent=r.ok?'saved':(await r.text());return false}
poll();setInterval(poll,5000);
</script>"""


class Web(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def authed(self):
        try:
            got = base64.b64decode(self.headers.get("Authorization", "")[6:]).decode().partition(":")[2]
        except Exception:
            got = ""
        if hmac.compare_digest(got.encode(), PASSWORD.encode()):
            return True
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="hedge"')
        self.end_headers()
        return False

    def reply(self, code, body, kind="application/json"):
        b = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if not self.authed():
            return
        if self.path == "/api/state":
            with LOCK:
                self.reply(200, json.dumps(VIEW))
        else:
            self.reply(200, PAGE, "text/html")

    def do_POST(self):
        if not self.authed() or self.path != "/api/config":
            return
        try:
            d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            mode, band = d["mode"], float(d["band"])
            shape, window, lev, step, fp = d["shape"], int(d["window"]), float(d["lev"]), int(d["step"]), float(d["fill_prob"])
            assert shape in ("linear", "smooth"), "curve must be linear or smooth"
            assert mode in ("ramp", "whipsaw"), "rule must be ramp or whipsaw"
            assert 0 <= band <= 0.05, "band must be 0 .. 5%"
            assert 0.3 <= fp <= 0.95, "fill probability must be 30 .. 95%"
            assert 60 <= window <= 1800, "window must be 60 .. 1800 s"
            assert 1 <= lev <= X["maxlev"], "leverage must be 1 .. %g" % X["maxlev"]
            assert 1 <= step <= 60, "frequency must be 1 .. 60 s"
        except (AssertionError, KeyError, ValueError, TypeError) as e:
            return self.reply(400, "rejected: %s" % e, "text/plain")
        with LOCK:
            PENDING.update(mode=mode, band=band, shape=shape, window=window, lev=lev, step=step, fill_prob=fp)
        log.info("config change requested: %s", json.dumps(PENDING))
        self.reply(200, "ok", "text/plain")


PENDING = {}


# ---- main ----
def run():
    global KEY, PASSWORD
    fmt = logging.Formatter("%(asctime)sZ %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S")
    fmt.converter = time.gmtime
    h = logging.StreamHandler()
    h.setFormatter(fmt)
    logging.basicConfig(level=logging.INFO, handlers=[h])
    KEY = int(secret("HL_KEY"), 16)
    me = address(KEY)
    role = post("/info", {"type": "userRole", "user": me})
    if role.get("role") == "missing":
        sys.exit("%s is unknown to Hyperliquid: use the funded wallet key or an approved API wallet" % me)
    if role.get("role") == "agent":
        me = role["data"]["user"]
    meta()
    log.info("start account %s %s asset %d maxlev %.0fx", me, COIN, X["idx"], X["maxlev"])
    if "test" in sys.argv:
        sys.exit(0 if test(me) else 1)
    PASSWORD = secret("WEB_PASS")
    st = load()
    load_fills()
    if st["S"] is None and "--adopt" not in sys.argv:
        _, have, _ = snapshot(me)
        if have:
            sys.exit("open %s position %s found and no state file: close it, or start with --adopt" % (COIN, have))
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Web)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    log.info("web panel on port %d", PORT)
    applied, fails = None, 0
    while True:
        try:
            with LOCK:
                if PENDING:
                    st["cfg"].update(PENDING)
                    PENDING.clear()
                    store(st)
            if applied != st["cfg"]["lev"]:
                set_leverage(st["cfg"]["lev"])
                applied = st["cfg"]["lev"]
            tick(st, me)
            fails = 0
        except Exception as e:
            fails += 1
            log.exception("tick failed (%d in a row), positions unchanged", fails)
            with LOCK:
                VIEW["error"] = "%s (%d in a row)" % (e, fails)
        step = st["cfg"]["step"]
        time.sleep(step - time.time() % step)


if __name__ == "__main__":
    run()
