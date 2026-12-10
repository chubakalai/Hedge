"""BOT - Hyperliquid BTC long engine. Needs ht.py and sp.py next to it.
Usage: python bot.py
Keys (environment or .env): HL_MAIN_KEY=0x.. key of the funded account (transfers need it), HL_KEY=0x.. optional API wallet for orders.

Probability of a price = 1/d**0.1, d = hours since it last traded. Binance 1h candles since 2017: last candle d=2, the one
k before it d=k+2, lows for buys, highs for sells. Ticks of the last hour: d=1+s/3600. The price of a probability q is the
lowest low (highest high) inside d <= q**-10, which is where sliding away from the current price first breaches q.

Chain: P* = initial price, E* = equity the position has at P*, D = debt = U*price - equity, U = units, L = LEV.
  rescue buy at r (probability RESCUE_PROB) needs equity  Er = E*/(L*P*/r - (L-1))  to give E* back at P*
  stop at the price where the position equity is Er:       s = (Er + D)/U
  stop fills -> rescue buy with all equity at L -> fills -> same again one level deeper. Equity is read from the account
  after every fill, so slippage and fees move the rescue price, not the plan.
Take profit = max(price of TP_PROB from the highs, price where equity = TP_MULT * E*). Filled -> all perp equity goes to spot
and buys SPOT. A waiting rescue whose probability drops below RESCUE_MIN is cancelled and its equity goes to spot instead.
The perp account is fed by sp.py. This bot never sells spot BTC."""
import contextlib, csv, io, json, math, os, sys, threading, time, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import Request, urlopen

import ht
import sp
from ht import address, post, secret, send, statuses, wire

# ---- configuration ----
DATA = "/data"
COIN, SPOT = "BTC", "UBTC"
LEV = 3.0                  # leverage of every position, rescues included
ENTRY_PROB = 0.8           # fill probability (lows) of the entry / increase buy, re-priced every hour
RESCUE_PROB = 0.6          # fill probability (lows) of the rescue buy the stop is built around
RESCUE_MIN = 0.5           # waiting rescue below this probability: cancel, equity to spot
TP_PROB = 0.5              # probability (highs) of the take profit price
TP_MULT = 2.0              # take profit never below equity = TP_MULT x E*
STOP_GAP = 0.002           # stop at least this far below the price
ADD_MIN, ADD_FRAC = 11.0, 0.05    # increase if free notional >= max(ADD_MIN, ADD_FRAC x position notional)
SPOT_MIN, SPOT_SLIP = 10.5, 0.003  # spot buys: min usd, ioc limit this far above mid
PORT, WEB_KEY = 8080, ""   # web display; WEB_KEY set -> open /?k=<WEB_KEY>
LOOP, STATUS_EVERY = 5, 60  # seconds

LOG, STATE, CSV = DATA + "/bot.log", DATA + "/state.json", DATA + "/btc_1h.csv"
BN = ["https://api.binance.com", "https://data-api.binance.vision"]
START, H = 1502942400000, 3600000    # first BTCUSDT 1h candle, ms per hour
ALO, GTC, IOC = ({"limit": {"tif": t}} for t in ("Alo", "Gtc", "Ioc"))

C = []                     # closed 1h candles (open ms, high, low)
TICKS = []                 # (unix s, price) last hour
BAL = {"t": 0.0, "usdc": 0.0, "btc": 0.0}
RETRY = {"candles": 0, "spot": 0.0, "report": 0.0}
STATUS = "starting"
SAVED = [None]
st = {"depth": 0, "pstar": None, "estar": None, "rpx": None, "plan": None, "spot_usd": 0.0, "hour": None, "miss": 0}


def log(*a):
    line = time.strftime("%m-%d %H:%M:%S", time.gmtime()) + " " + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def save():
    s = json.dumps(st, sort_keys=True)
    if s != SAVED[0]:
        with open(STATE + ".tmp", "w") as f:
            f.write(s)
        os.replace(STATE + ".tmp", STATE)
        SAVED[0] = s


def load():
    try:
        with open(STATE) as f:
            st.update(json.load(f))
        log("state loaded", json.dumps(st))
    except FileNotFoundError:
        log("no state file, starting clean")
    SAVED[0] = json.dumps(st, sort_keys=True)


# ---- market data ----
def klines(interval, start, limit):
    q = "/api/v3/klines?symbol=BTCUSDT&interval=%s&startTime=%d&limit=%d" % (interval, start, limit)
    for i, b in enumerate(BN):
        try:
            with urlopen(Request(b + q, headers={"User-Agent": "bot"}), timeout=30) as r:
                return json.load(r)
        except Exception:
            if i == len(BN) - 1:
                raise


def update_candles():
    now, n = int(time.time() * 1000), 0
    start = C[-1][0] + H if C else START
    while start + H <= now:
        rows = [k for k in klines("1h", start, 1000) if start <= k[0] and k[0] + H <= now]
        if not rows:
            break
        with open(CSV, "a", newline="") as f:
            csv.writer(f).writerows(k[:5] for k in rows)
        C.extend((k[0], float(k[2]), float(k[3])) for k in rows)
        start, n = rows[-1][0] + H, n + len(rows)
        if len(C) % 10000 < len(rows):
            log("candles", len(C))
    return n


def load_candles():
    try:
        with open(CSV) as f:
            for r in csv.reader(f):
                if r and (not C or int(r[0]) > C[-1][0]):
                    C.append((int(r[0]), float(r[2]), float(r[3])))
    except FileNotFoundError:
        pass
    log("candles on disk", len(C))
    update_candles()
    log("candles", len(C), "last open", time.strftime("%Y-%m-%d %H:%M", time.gmtime(C[-1][0] / 1000)))


def backfill():
    """Ticks of the current hour from 1m candles, so a restart does not blind the last hour."""
    now = time.time()
    for k in klines("1m", int((now - 3600) * 1000), 70):
        t = k[6] / 1000
        if t < now:
            TICKS.extend([(t, float(k[3])), (t, float(k[2]))])
    log("ticks backfilled", len(TICKS))


def hourly():
    now = int(time.time() * 1000)
    if now < RETRY["candles"] or C[-1][0] >= (now - 5000) // H * H - H:
        return
    try:
        n = update_candles()
        log("candles +%d total %d" % (n, len(C)))
        if not n:
            RETRY["candles"] = now + 30000
    except Exception as e:
        log("candle update failed", repr(e))
        RETRY["candles"] = now + 30000


def tick(px):
    now = time.time()
    TICKS.append((now, px))
    while TICKS[0][0] < now - 3600:
        TICKS.pop(0)


def prob(px, buy):
    now = time.time()
    for t, p in reversed(TICKS):
        if (p <= px) if buy else (p >= px):
            return (1 + (now - t) / 3600) ** -0.1
    for i in range(len(C) - 1, -1, -1):
        if (C[i][2] <= px) if buy else (C[i][1] >= px):
            return (len(C) - i + 1) ** -0.1
    return (len(C) + 2) ** -0.1


def price_for(q, buy, ref):
    dmax, now = q ** -10, time.time()
    v = [p for t, p in TICKS if 1 + (now - t) / 3600 <= dmax]
    n = int(dmax - 2) + 1 if dmax >= 2 else 0
    if n:
        v += [c[2] if buy else c[1] for c in C[-n:]]
    return min(v + [ref]) if buy else max(v + [ref])


# ---- exchange ----
def oid(s):
    return (s.get("resting") or s.get("filled") or {}).get("oid")


def qty(x):
    return math.floor(x * 10 ** DEC + 1e-9) / 10 ** DEC


def trig(px):
    return {"trigger": {"isMarket": True, "triggerPx": wire(px), "tpsl": "sl"}}


def place(asset, buy, px, size, t, reduce=False):
    res = send({"type": "order", "orders": [{"a": asset, "b": buy, "p": wire(px), "s": size, "r": reduce, "t": t}],
                "grouping": "na"}, KEY)
    s = (statuses(res) or [{"error": json.dumps(res)}])[0]
    log("order", "buy" if buy else "sell", size, "@", wire(px), "reduce" if reduce else "", json.dumps(s))
    return s


def cancel(orders):
    if orders:
        r = send({"type": "cancel", "cancels": [{"a": IDX, "o": o["oid"]} for o in orders]}, KEY)
        log("cancel", [o["oid"] for o in orders], json.dumps(statuses(r) or r))


def snap():
    cs = post("/info", {"type": "clearinghouseState", "user": ME})
    oo = [o for o in post("/info", {"type": "frontendOpenOrders", "user": ME}) if o["coin"] == COIN]
    mids = post("/info", {"type": "allMids"})
    pos = next((a["position"] for a in cs["assetPositions"] if a["position"]["coin"] == COIN), None)
    U = float(pos["szi"]) if pos else 0.0
    mid = float(mids[COIN])
    return {"av": float(cs["marginSummary"]["accountValue"]), "U": U, "mid": mid, "mids": mids, "orders": oo,
            "entry": float(pos["entryPx"]) if U else 0.0, "upnl": float(pos["unrealizedPnl"]) if U else 0.0,
            "mark": float(pos["positionValue"]) / abs(U) if U else mid,
            "buys": [o for o in oo if o["side"] == "B" and not o["isTrigger"]],
            "stops": [o for o in oo if o["isTrigger"] and o.get("reduceOnly")],
            "tps": [o for o in oo if not o["isTrigger"] and o.get("reduceOnly")]}


def reset():
    st.update(depth=0, pstar=None, estar=None, rpx=None, plan=None, miss=0)


def to_spot(S, why):
    log("to spot:", why)
    cancel([o for o in post("/info", {"type": "frontendOpenOrders", "user": ME}) if o["coin"] == COIN])
    time.sleep(1)
    w = float(post("/info", {"type": "clearinghouseState", "user": ME})["withdrawable"])
    amt = math.floor(w * 100) / 100
    if amt >= 1:
        r = sp.transfer(wire(amt), MAIN, to_perp=False)
        log("transfer perp->spot", amt, json.dumps(r))
        if r.get("status") == "ok":
            st["spot_usd"] += amt
    reset()


def spot_buy(S):
    if st["spot_usd"] < SPOT_MIN or time.time() < RETRY["spot"]:
        return
    bal = post("/info", {"type": "spotClearinghouseState", "user": ME})["balances"]
    free = sum(float(b["total"]) - float(b["hold"]) for b in bal if b["coin"] == "USDC")
    st["spot_usd"] = min(st["spot_usd"], free)
    if st["spot_usd"] < SPOT_MIN:
        return
    px = math.ceil(float(S["mids"][SN]) * (1 + SPOT_SLIP))
    sz = math.floor(st["spot_usd"] / px * 10 ** SD) / 10 ** SD
    s = place(SA, True, px, wire(sz), IOC)
    if "filled" in s:
        f = s["filled"]
        st["spot_usd"] = max(0.0, st["spot_usd"] - float(f["totalSz"]) * float(f["avgPx"]))
        log("spot buy", f["totalSz"], SPOT, "@", f["avgPx"], "left to invest %.2f" % st["spot_usd"])
    else:
        RETRY["spot"] = time.time() + 60


# ---- position management ----
def manage_buy(S):
    """One resting buy sized to the free margin: opens a position or increases it."""
    U, mark, mid = S["U"], S["mark"], S["mid"]
    free = LEV * S["av"] - U * mark
    need = max(ADD_MIN, ADD_FRAC * U * mark)
    hour = int(time.time() // 3600)
    resting = sum(float(o["sz"]) * float(o["limitPx"]) for o in S["buys"])
    if S["buys"]:
        if hour == st["hour"] and 0.9 * free <= resting <= 1.02 * free:
            return
        log("buy replaced: resting %.2f free %.2f" % (resting, free))
        cancel(S["buys"])
    if free < need:
        return
    px = math.floor(min(price_for(ENTRY_PROB, True, mid), mid - 1))
    s = place(IDX, True, px, wire(qty(free / px)), ALO)
    if oid(s):
        st["hour"] = hour
        log("buy %.2f usd at %d, p=%.3f" % (free, px, prob(px, True)))


def replan(S):
    U, av, mark = S["U"], S["av"], S["mark"]
    D = U * mark - av
    pstar = st["pstar"] if st["depth"] and st["pstar"] else S["entry"]
    estar = U * pstar - D
    es = max(U * mark * (1 - STOP_GAP) - D, 1e-9)                 # equity at the nearest allowed stop
    rpx = min(price_for(RESCUE_PROB, True, mark), LEV * pstar / (estar / es + LEV - 1), pstar)
    er = estar / (LEV * pstar / rpx - LEV + 1)
    sl = math.floor((er + D) / U)
    tp = math.ceil(max(price_for(TP_PROB, False, mark), (TP_MULT * estar + D) / U))
    size = wire(U)
    a = place(IDX, False, math.floor(sl * 0.9), size, trig(sl), True)    # market stop, 10% slippage floor
    if not oid(a):
        log("STOP NOT PLACED, retrying")
        return
    b = place(IDX, False, tp, size, GTC, True)
    cancel(S["stops"] + S["tps"])
    st["plan"] = {"u": U, "pstar": pstar, "estar": estar, "rpx": rpx, "er": er, "sl": sl, "tp": tp,
                  "m": (U * tp - D) / estar, "sl_oid": oid(a), "tp_oid": oid(b)}
    log("plan depth %d: P* %.0f E* %.2f | stop %d equity %.2f | rescue %.0f p=%.3f | tp %d p=%.3f x%.2f" % (
        st["depth"], pstar, estar, sl, er, rpx, prob(rpx, True), tp, prob(tp, False), st["plan"]["m"]))


def held(S):
    plan = st["plan"]
    live = {o["oid"] for o in S["stops"] + S["tps"]}
    if not (plan and abs(plan["u"] - S["U"]) < 0.5 * 10 ** -DEC and plan["sl_oid"] in live and plan["tp_oid"] in live):
        replan(S)
    st["miss"] = 0
    manage_buy(S)


def rescue(S):
    """Rebuy at the planned rescue price with all equity at LEV. The price stays the probability price (it is the
    stop's partner); slippage only shows up as a slightly smaller recovery at P*, logged below."""
    av = S["av"]
    if av * LEV < ADD_MIN:
        return to_spot(S, "equity %.2f too small to rescue" % av)
    bpx = math.floor(min(st["rpx"] or LEV * st["pstar"] / (st["estar"] / av + LEV - 1), S["mid"] - 1))
    s = place(IDX, True, bpx, wire(qty(LEV * av / bpx)), ALO)
    log("rescue depth %d: equity %.2f, buy at %d p=%.3f, equity at P* %.0f would be %.2f of E* %.2f" % (
        st["depth"], av, bpx, prob(bpx, True), st["pstar"], av * (LEV * st["pstar"] / bpx - LEV + 1), st["estar"]),
        "placed" if oid(s) else "FAILED")


def flat(S):
    cancel(S["stops"] + S["tps"])
    plan = st["plan"]
    if plan:
        sold = {f["oid"] for f in post("/info", {"type": "userFills", "user": ME})}
        if plan["tp_oid"] in sold:
            out = "tp"
        elif plan["sl_oid"] in sold:
            out = "stop"
        elif st["miss"] < 3:
            st["miss"] += 1
            return
        else:
            out = "lost"
        st["plan"], st["miss"] = None, 0
        if out == "tp":
            return to_spot(S, "take profit filled")
        if out == "lost":
            log("position vanished without a stop or tp fill, chain reset")
            return reset()
        st.update(depth=st["depth"] + 1, pstar=plan["pstar"], estar=plan["estar"], rpx=plan["rpx"])
        log("stopped out, depth %d, equity %.2f of E* %.2f" % (st["depth"], S["av"], plan["estar"]))
    if not st["depth"]:
        return manage_buy(S)
    if S["buys"]:
        p = prob(float(S["buys"][0]["limitPx"]), True)
        if p < RESCUE_MIN:
            to_spot(S, "rescue fill probability %.3f < %.2f" % (p, RESCUE_MIN))
        return
    rescue(S)


def step(S):
    if S["U"] < 0:
        return log("short position found, not managed")
    held(S) if S["U"] else flat(S)


# ---- status and web ----
def balances():
    if time.time() - BAL["t"] < STATUS_EVERY:
        return
    b = post("/info", {"type": "spotClearinghouseState", "user": ME})["balances"]
    BAL.update(t=time.time(), usdc=sum(float(x["total"]) for x in b if x["coin"] == "USDC"),
               btc=sum(float(x["total"]) for x in b if x["coin"] == SPOT))


def report(S):
    global STATUS
    pl, now = st["plan"], time.time()
    L = ["mid %.1f | perp %.2f | chain depth %d" % (S["mid"], S["av"], st["depth"]) +
         (" P* %.0f E* %.2f" % (st["pstar"], st["estar"]) if st["depth"] and st["pstar"] else "")]
    if S["U"]:
        L.append("pos %s @ %.1f | lev %.2f | upnl %+.2f" % (wire(S["U"]), S["entry"], S["U"] * S["mark"] / S["av"], S["upnl"]))
    if pl and S["U"]:
        L.append("stop %d (%+.1f%%) | rescue %.0f p=%.2f | tp %d (%+.1f%%) p=%.2f x%.2f" % (
            pl["sl"], 100 * (pl["sl"] / S["mid"] - 1), pl["rpx"], prob(pl["rpx"], True),
            pl["tp"], 100 * (pl["tp"] / S["mid"] - 1), prob(pl["tp"], False), pl["m"]))
    for o in S["buys"]:
        L.append("buy %s @ %s | p=%.2f" % (o["sz"], o["limitPx"], prob(float(o["limitPx"]), True)))
    L.append("spot %s %.5f | usdc %.2f | to invest %.2f" % (SPOT, BAL["btc"], BAL["usdc"], st["spot_usd"]))
    L.append("data %d candles to %s | ticks %d" % (len(C), time.strftime("%m-%d %H:00", time.gmtime(C[-1][0] / 1000 + 3600)), len(TICKS)))
    STATUS = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()) + "\n" + "\n".join(L)
    if now - RETRY["report"] >= STATUS_EVERY:
        RETRY["report"] = now
        log("status |", " | ".join(L))


PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>bot</title><style>body{margin:8px;font:13px/1.4 monospace;background:#fff;color:#000}
@media(prefers-color-scheme:dark){body{background:#000;color:#ddd}}pre{white-space:pre-wrap;word-break:break-word;margin:0}</style>
<pre id=p>loading</pre><script>
async function f(){try{p.textContent=await(await fetch('log'+location.search)).text()}catch(e){}}f();setInterval(f,5000)
</script>"""


def tail():
    try:
        with open(LOG, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 60000))
            lines = f.read().decode(errors="replace").splitlines()[-300:]
    except FileNotFoundError:
        lines = []
    return STATUS + "\n\n" + "\n".join(reversed(lines))


class Web(BaseHTTPRequestHandler):
    def do_GET(self):
        path, _, q = self.path.partition("?")
        if WEB_KEY and "k=" + WEB_KEY not in q:
            return self.send_error(403)
        body = (tail() if path == "/log" else PAGE).encode()
        self.send_response(200)
        self.send_header("Content-Type", ("text/plain" if path == "/log" else "text/html") + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


# ---- startup ----
def init():
    global ME, MAIN, KEY, IDX, DEC, SA, SN, SD
    mk = secret("HL_MAIN_KEY")
    try:
        ok = secret("HL_KEY")
    except SystemExit:
        ok = mk
    os.environ["HL_KEY"] = ok                    # ht.run() reads it
    MAIN, KEY = int(mk, 16), int(ok, 16)
    ME = address(MAIN)
    meta = post("/info", {"type": "meta"})["universe"]
    IDX = next(i for i, u in enumerate(meta) if u["name"] == COIN)
    DEC = meta[IDX]["szDecimals"]
    sm = post("/info", {"type": "spotMeta"})
    tok = next(t for t in sm["tokens"] if t["name"] == SPOT)
    pair = next(p for p in sm["universe"] if p["tokens"] == [tok["index"], 0])
    SA, SN, SD = 10000 + pair["index"], pair["name"], tok["szDecimals"]
    lev = min(meta[IDX]["maxLeverage"], math.ceil(LEV) + 1)      # exchange cap above LEV: sizing is ours
    log("account", ME, "| perp", COIN, IDX, "szDecimals", DEC, "| spot", SPOT, SN, SA, "szDecimals", SD)
    log("leverage cap", lev, "cross", json.dumps(send({"type": "updateLeverage", "asset": IDX, "isCross": True, "leverage": lev}, KEY)))


def testorder():
    buf, code = io.StringIO(), 0
    with contextlib.redirect_stdout(buf):
        try:
            ht.run()
        except SystemExit as e:
            code = e.code
    for line in buf.getvalue().splitlines():
        log("test", line)
    if code:
        sys.exit("startup test order failed: %s" % code)
    log("test order ok")


def main():
    os.makedirs(DATA, exist_ok=True)
    threading.Thread(target=ThreadingHTTPServer(("", PORT), Web).serve_forever, daemon=True).start()
    log("web on port", PORT)
    init()
    testorder()
    load()
    load_candles()
    try:
        backfill()
    except Exception as e:
        log("tick backfill failed", repr(e))
    while True:
        t0 = time.time()
        try:
            hourly()
            S = snap()
            tick(S["mid"])
            step(S)
            spot_buy(S)
            balances()
            report(S)
            save()
        except Exception as e:
            f = traceback.extract_tb(e.__traceback__)[-1]
            log("error", repr(e), "line", f.lineno, f.name)
        time.sleep(max(0.0, LOOP - (time.time() - t0)))


if __name__ == "__main__":
    main()
