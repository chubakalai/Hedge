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
  The exchange position (the hedge) follows the ideal along a ramp on r = price / entry - 1:
      0 at r <= -BAND/2, S at r >= +BAND/2, linear between.   hedge = S x ramp(r)
  Because a gain raises equity, which raises S and the entry, the hedge never quite reaches 100% on the way up."""
import base64, hmac, json, logging, math, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ht import address, post, send, secret, statuses, wire

COIN = "BTC"
DEFAULTS = {"band": 0.002, "lev": 10.0, "step": 5}   # band = full ramp width (0.2% = -0.1% .. +0.1%), lev, seconds per tick
SLIP = 0.01                                          # IOC limit 1% through mid
MIN_ORDER = 10.0                                     # usd, exchange minimum (reduce-only closes are exempt)
DIR = os.environ.get("DATA_DIR", os.path.expanduser("~/myloc")).rstrip("/")
STATE = os.path.join(DIR, "hedge.json")
PORT = int(os.environ.get("HTTP_PORT", "8000"))
log = logging.getLogger("hedge")
LOCK = threading.Lock()
VIEW = {}                                            # latest numbers for the web panel
X = {}                                               # exchange constants: idx, dec, maxlev


# ---- state: {"S": float|None, "entry": float|None, "cfg": {band, lev, step}} ----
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


# ---- strategy ----
def ramp(r, band):
    """0 at r <= -band/2, 1 at r >= +band/2, linear between."""
    return min(1.0, max(0.0, (r + band / 2) / band))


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
    update_ideal(st, price, equity, min(cfg["lev"], X["maxlev"]))
    S, entry = st["S"], st["entry"]
    r = price / entry - 1
    want = round(S * ramp(r, cfg["band"]), X["dec"])
    gap = round(want - have, X["dec"])
    usd = abs(gap) * price
    closing = want == 0 and have != 0                  # a full close may be under the minimum
    log.debug("mid %.1f equity %.4f S %.6f entry %.1f r %+.4f%% want %.6f have %.6f", price, equity, S, entry, r * 100, want, have)
    if gap and (usd >= MIN_ORDER or (closing and abs(have) * price < MIN_ORDER)):
        order(price, abs(gap), gap > 0, have * gap < 0 and abs(gap) <= abs(have))
    store(st)
    with LOCK:
        VIEW.update(ts=time.time(), price=price, entry=entry, equity=equity, ideal=S, hedge=have, want=want,
                    ramp=ramp(r, cfg["band"]), r=r, leverage=abs(have) * price / equity if equity > 0 else 0.0,
                    ideal_lev=S * price / equity if equity > 0 else 0.0, cfg=dict(cfg), maxlev=X["maxlev"], error=None)


def test(me):
    price, _, _ = snapshot(me)
    size = math.ceil(11.0 / price * 10 ** X["dec"]) / 10 ** X["dec"]
    buy_ok = ok(order(price, size, True, False))
    time.sleep(2)
    price, held, _ = snapshot(me)
    sell_ok = held == 0 or ok(order(price, abs(held), held < 0, True))
    log.info("test: open %s close %s", buy_ok, sell_ok)
    return buy_ok and sell_ok


# ---- web ----
PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Hedge</title><style>
:root{--bg:#fff;--fg:#111;--mut:#666;--card:#f3f3f3}@media(prefers-color-scheme:dark){:root{--bg:#161616;--fg:#eee;--mut:#999;--card:#242424}}
body{font:15px system-ui,sans-serif;background:var(--bg);color:var(--fg);max-width:620px;margin:1.5rem auto;padding:0 1rem}
.g{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:.6rem}.c{background:var(--card);border-radius:8px;padding:.7rem}
.c b{display:block;font-size:1.25rem;margin-top:.2rem}.m{color:var(--mut);font-size:.8rem}
label{display:block;margin:.6rem 0 .2rem}input,button{font:inherit;padding:.4rem;border-radius:6px;border:1px solid var(--mut);background:var(--bg);color:var(--fg)}
button{margin-top:.8rem;cursor:pointer}</style>
<h2>BTC hedge</h2><div class=g id=g></div><p class=m id=u></p>
<h3>Configuration</h3><form id=f onsubmit="return save(event)">
<label>Band, full ramp width in % (ramp runs from -band/2 to +band/2)</label><input id=band type=number step=any min=0.01 max=5>
<label>Leverage</label><input id=lev type=number step=any min=1>
<label>Frequency, seconds per update</label><input id=step type=number step=1 min=1 max=60>
<br><button>Save</button> <span id=s class=m></span></form>
<script>
let first=true;const $=i=>document.getElementById(i),n=(x,d)=>Number(x).toFixed(d);
function card(t,v,s){return '<div class=c><span class=m>'+t+'</span><b>'+v+'</b><span class=m>'+(s||'')+'</span></div>'}
async function poll(){try{const d=await (await fetch('/api/state')).json();if(!d.price){$('u').textContent='waiting for first update';return}
$('g').innerHTML=card('Price',n(d.price,1))+card('Average entry (ideal)',n(d.entry,1),'move '+n(d.r*100,3)+'%')
+card('Margin (equity)','$'+n(d.equity,4))+card('Effective leverage',n(d.leverage,2)+'x','ideal '+n(d.ideal_lev,2)+'x')
+card('Hedged position',n(d.hedge,5)+' BTC','$'+n(d.hedge*d.price,2)+' - target '+n(d.want,5))
+card('Ideal position',n(d.ideal,5)+' BTC','$'+n(d.ideal*d.price,2)+' - hedged '+n(d.ramp*100,1)+'%');
$('u').textContent='updated '+new Date(d.ts*1000).toLocaleTimeString()+(d.error?' - ERROR: '+d.error:'');
if(first){$('band').value=n(d.cfg.band*100,4);$('lev').value=d.cfg.lev;$('step').value=d.cfg.step;first=false}}catch(e){$('u').textContent='connection lost'}}
async function save(e){e.preventDefault();const r=await fetch('/api/config',{method:'POST',body:JSON.stringify({band:$('band').value/100,lev:+$('lev').value,step:+$('step').value})});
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
            band, lev, step = float(d["band"]), float(d["lev"]), int(d["step"])
            assert 0.0001 <= band <= 0.05, "band must be 0.01% .. 5%"
            assert 1 <= lev <= X["maxlev"], "leverage must be 1 .. %g" % X["maxlev"]
            assert 1 <= step <= 60, "frequency must be 1 .. 60 s"
        except (AssertionError, KeyError, ValueError, TypeError) as e:
            return self.reply(400, "rejected: %s" % e, "text/plain")
        with LOCK:
            PENDING.update(band=band, lev=lev, step=step)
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
