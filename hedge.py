"""Hedge - BTC and xyz:MSTR on Hyperliquid, one file, stdlib only (signing and transfers come from ht.py and sp.py).
Usage: python Hedge.py test      place a ~$11 order on each market and close it again, exit 0 only if all worked
       python Hedge.py           run: every 5 s update the hedge, top up at 00:00 UTC
       python Hedge.py --now     same, but also top up right away instead of waiting for midnight
Keys: HL_KEY = funded account or an approved API wallet (orders); HL_MAIN_KEY = the funded account itself (transfers).

Strategy
  Every day at 00:00 UTC (and only then; skipped if spot holds less than TOPUP): move TOPUP / len(MARKETS) usd from spot
  to each market's own collateral (main perp for BTC, the xyz dex for xyz:MSTR), then add a tranche. A tranche is LEV x TOPUP / len(MARKETS)
  usd of notional per market (each market locks TOPUP / len(MARKETS) of margin at LEV), with the mid price at that moment recorded as its entry. The entry is stored here, never read from the
  exchange, because closing and reopening a position moves the exchange's entry price.
  Each tranche is a long that follows a ramp on price / entry - 1: at or below -BAND it is fully closed, at or above
  +BAND it is fully open, linear in between. The ideal position is the sum of all tranches; each tick the account is
  traded to it. Whatever you already held when the state file was created is left alone (state['base']).
Both markets split the margin equally, so the account is 20x in total: $2.5 each at 20x = $50 notional each.
RISK: xyz:MSTR is thinly traded and volatile, 20x aggregate leverage can be liquidated by a small move."""
import json, logging, math, os, sys, time
from ht import address, keccak, post, send, secret, sign_hash, statuses, wire
from sp import CHAIN, available, transfer

MARKETS = ["BTC", "xyz:MSTR"]          # coin names as the exchange spells them; "dex:COIN" = builder-deployed perp
TOPUP = 5.0                            # usd moved from spot to perp every midnight
LEV = 20.0                             # per market: margin is TOPUP / len(MARKETS), notional = LEV x that
BAND = 0.005                           # 0.1%: ramp runs from -BAND (closed) to +BAND (fully open)
STEP = 5                               # seconds between updates
SLIP = 0.01                           # IOC limit 2% through mid
MIN_ORDER = 10.0                       # usd, exchange minimum (reduce-only closes are exempt)
WINDOW = 60                            # seconds after 00:00 UTC in which the top-up may happen (retried every tick)
DIR = os.environ.get("DATA_DIR", os.path.expanduser("~/myloc")).rstrip("/")
STATE = os.path.join(DIR, "hedge.json")
USDC = "USDC:0x6d1e7cde53ba9467b783cb7c530ce054"      # mainnet USDC token id
SEND = b"HyperliquidTransaction:SendAsset(string hyperliquidChain,string destination,string sourceDex,string destinationDex,string token,string amount,string fromSubAccount,uint64 nonce)"
FORCE = [False]                        # --now: top up at the first opportunity instead of waiting for midnight
log = logging.getLogger("hedge")
MAXLEV, LEVS = {}, {}                  # exchange leverage limit and the leverage actually used, by coin


# ---- state: {"day": int, "tranches": [{"day": int, "entry": {coin: px}, "units": {coin: size}}]} ----
def load():
    try:
        with open(STATE) as h:
            return json.load(h)
    except (OSError, ValueError):
        return {"day": None, "tranches": []}


def store(st):
    os.makedirs(DIR, exist_ok=True)
    with open(STATE + ".tmp", "w") as h:
        json.dump(st, h, indent=1)
    os.replace(STATE + ".tmp", STATE)       # atomic: a crash never leaves half a file


# ---- exchange data ----
def markets():
    """coin -> (asset id, szDecimals, dex). Builder perps: 100000 + perp_dex_index * 10000 + index in that dex's meta."""
    dexs = post("/info", {"type": "perpDexs"})            # [null, {"name": "xyz", ...}, ...]; position = dex index
    out = {}
    for coin in MARKETS:
        dex = coin.split(":")[0] if ":" in coin else ""
        meta = post("/info", {"type": "meta", "dex": dex} if dex else {"type": "meta"})["universe"]
        i = next(i for i, u in enumerate(meta) if u["name"] == coin)
        base = 100000 + next(k for k, d in enumerate(dexs) if d and d["name"] == dex) * 10000 if dex else 0
        out[coin] = (base + i, meta[i]["szDecimals"], dex)
        MAXLEV[coin] = float(meta[i]["maxLeverage"])
    return out


def snapshot(mk, me):
    """Mid prices and signed position sizes for every market, across the default dex and each builder dex."""
    mids, pos = {}, {}
    for dex in sorted({m[2] for m in mk.values()}):
        mids.update(post("/info", {"type": "allMids", "dex": dex} if dex else {"type": "allMids"}))
        acct = post("/info", {"type": "clearinghouseState", "user": me, **({"dex": dex} if dex else {})})
        for p in acct["assetPositions"]:
            pos[p["position"]["coin"]] = float(p["position"]["szi"])
    return {c: float(mids[c]) for c in mk}, pos


def order(coin, mk, mid, size, buy, reduce_only):
    """One IOC order, 5 significant figures on the price. Returns the raw response."""
    idx = mk[coin][0]
    px = wire(float("%.5g" % (mid * (1 + SLIP if buy else 1 - SLIP))))
    o = {"a": idx, "b": buy, "p": px, "s": wire(size), "r": reduce_only, "t": {"limit": {"tif": "Ioc"}}}
    log.info("order %s %s size %s limit %s reduce-only %s", coin, "BUY" if buy else "SELL", o["s"], px, reduce_only)
    res = send({"type": "order", "orders": [o], "grouping": "na"}, KEY)
    log.debug("raw %s", json.dumps(res))
    sts = statuses(res)
    for s in sts or [{"error": json.dumps(res)}]:
        if "filled" in s:
            log.info("FILLED %s size %s avg %s", coin, s["filled"].get("totalSz"), s["filled"].get("avgPx"))
        else:
            log.error("order %s: %s", coin, json.dumps(s))
    return res


def ok(res):
    sts = statuses(res)
    return bool(sts) and all("filled" in s for s in sts)


# ---- strategy ----
def ramp(r):
    """0 at r <= -BAND, 1 at r >= +BAND, linear between."""
    return min(1.0, max(0.0, (r + BAND) / (2 * BAND)))


def ideal(coin, price, st):
    """Sum over all tranches of their size times the ramp at the current price."""
    return sum(t["units"][coin] * ramp(price / t["entry"][coin] - 1) for t in st["tranches"])


def send_asset(amount, dex, main):
    """Spot -> a builder dex's collateral, for the account itself. User-signed like sp.py's transfer."""
    nonce = int(time.time() * 1000)
    me = address(main)
    action = {"type": "sendAsset", "hyperliquidChain": "Mainnet", "signatureChainId": hex(CHAIN), "destination": me,
              "sourceDex": "spot", "destinationDex": dex, "token": USDC, "amount": amount, "fromSubAccount": "",
              "nonce": nonce}
    word = lambda n: int(n).to_bytes(32, "big")
    domain = keccak(keccak(b"EIP712Domain(string name,string version,uint256 chainId,address verifyingContract)")
                    + keccak(b"HyperliquidSignTransaction") + keccak(b"1") + word(CHAIN) + word(0))
    fields = ("hyperliquidChain", "destination", "sourceDex", "destinationDex", "token", "amount", "fromSubAccount")
    body = keccak(keccak(SEND) + b"".join(keccak(action[k].encode()) for k in fields) + word(nonce))
    r, s, v = sign_hash(keccak(b"\x19\x01" + domain + body), main)
    return post("/exchange", {"action": action, "nonce": nonce, "signature": {"r": hex(r), "s": hex(s), "v": v}})


def midnight(st, mk, mids, main, me):
    """First WINDOW seconds after 00:00 UTC (or at once with --now): if spot holds at least TOPUP, give every market
    TOPUP / len(mk) of margin from spot, to its own dex, then record a tranche at the current mids. Less in spot: skip.
    Started or recovered at any other time: wait for the next midnight. A half-finished top-up is completed first."""
    now = time.time()
    today = int(now // 86400)
    if not st.get("todo"):
        if not FORCE[0]:
            if st["day"] == today:
                return
            if now % 86400 > WINDOW:                              # not midnight: no top-up today
                st["day"] = today
                store(st)
                log.info("outside the midnight window, no top-up today")
                return
        free = available(address(main))
        if free < TOPUP:
            FORCE[0] = False
            st["day"] = today
            store(st)
            log.warning("spot has %.2f usd, less than %.2f: no top-up, no tranche", free, TOPUP)
            return
        todo = {}
        for coin, m in mk.items():                                # "" = main perp, "xyz" = that builder dex
            todo[m[2]] = todo.get(m[2], 0) + TOPUP / len(mk)
        st["todo"] = todo
        store(st)
    for dex, amt in list(st["todo"].items()):
        res = send_asset(wire(amt), dex, main) if dex else transfer(wire(amt), main)
        if res.get("status") != "ok":                             # retried next tick; the rest waits
            log.error("transfer of %.2f usd to %s failed: %s", amt, dex or "perp", json.dumps(res))
            return
        del st["todo"][dex]
        store(st)
        log.info("moved %.2f usd from spot to %s", amt, dex or "perp")
    st["tranches"].append({"day": today, "entry": dict(mids),
                           "units": {c: LEVS[c] * TOPUP / len(mk) / mids[c] for c in mk}})
    st["day"] = today
    FORCE[0] = False
    store(st)
    log.info("tranche %d entries %s", len(st["tranches"]), json.dumps(mids))


def tick(st, mk, main, me):
    mids, pos = snapshot(mk, me)
    if "base" not in st:                                          # what was held before this strategy's tranches
        st["base"] = {c: pos.get(c, 0.0) - ideal(c, mids[c], st) for c in mk}
        store(st)
        log.info("existing positions left alone: %s", json.dumps(st["base"]))
    midnight(st, mk, mids, main, me)
    for coin, (idx, dec, _) in mk.items():
        have = pos.get(coin, 0.0)
        want = st["base"][coin] + ideal(coin, mids[coin], st)
        gap = round(want - have, dec)
        usd = abs(gap) * mids[coin]
        closing = want == 0 and have != 0                       # a full close may be under the minimum
        log.debug("%s mid %.2f want %.6f have %.6f gap %.6f (%.2f usd)", coin, mids[coin], want, have, gap, usd)
        if gap and (usd >= MIN_ORDER or (closing and abs(have) * mids[coin] < MIN_ORDER)):
            order(coin, mk, mids[coin], abs(gap), gap > 0, have * gap < 0 and abs(gap) <= abs(have))


def test(mk, me):
    """Buy ~$11 of each market, then sell exactly what the exchange reports back, reduce-only."""
    good = True
    mids, _ = snapshot(mk, me)
    for coin, (idx, dec, _) in mk.items():
        size = math.ceil(11.0 / mids[coin] * 10 ** dec) / 10 ** dec
        buy_ok = ok(order(coin, mk, mids[coin], size, True, False))
        time.sleep(2)
        mids, pos = snapshot(mk, me)
        held = pos.get(coin, 0.0)
        sell_ok = held == 0 or ok(order(coin, mk, mids[coin], abs(held), held < 0, True))
        good &= buy_ok and sell_ok
        log.info("test %s: open %s close %s", coin, buy_ok, sell_ok)
    return good


def run():
    global KEY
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
    mk = markets()
    for c in mk:
        LEVS[c] = min(LEV, MAXLEV[c])
        if LEVS[c] < LEV:
            log.warning("%s allows only %.0fx, using it instead of %.0fx", c, LEVS[c], LEV)
    log.info("start account %s markets %s", me, {c: m[0] for c, m in mk.items()})
    if "test" in sys.argv:
        sys.exit(0 if test(mk, me) else 1)
    main = int(secret("HL_MAIN_KEY"), 16)
    for coin, (idx, _, _) in mk.items():                          # leverage: cross first, isolated if refused
        for cross in (True, False):
            res = send({"type": "updateLeverage", "asset": idx, "isCross": cross, "leverage": int(LEVS[coin])}, KEY)
            if res.get("status") == "ok":
                log.info("%s leverage %dx %s", coin, LEVS[coin], "cross" if cross else "isolated")
                break
        else:
            log.error("%s leverage not set: %s", coin, json.dumps(res))
    FORCE[0] = "--now" in sys.argv
    st, fails = load(), 0
    while True:
        try:
            tick(st, mk, main, me)
            fails = 0
        except Exception:
            fails += 1
            log.exception("tick failed (%d in a row), positions unchanged", fails)
        time.sleep(STEP - time.time() % STEP)


if __name__ == "__main__":
    run()
