"""Probability Ladder Bot built around ladder2.py OHLC models.

Usage:
  python ladder_v2.py --simulated
  python ladder_v2.py --hyperliquid --test
  python ladder_v2.py --hyperliquid [--adopt]

Env:
  HL_KEY (live only), WEB_PASS (default 'changeme' if unset),
  DATA_DIR (default ./data), HTTP_PORT (default 8000)
"""
from __future__ import annotations

import base64
import hmac
import json
import logging
import math
import os
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from statistics import NormalDist
from typing import Any

import numpy as np

from ht import address, post, secret, send, statuses, wire
from ladder2 import (
    Bars,
    Emp,
    HEADROOM,
    MAKER_FEE,
    MODELS,
    TAKER_FEE,
    build_ladder,
    csv_path,
    excursions,
    ewma_var,
    fetch_binance,
    fetch_yahoo,
    to_bars,
)

COIN = "BTC"
ND = NormalDist()

DEFAULTS: dict[str, Any] = {
    "lev": 10.0,
    "prob": 0.70,
    "horizon": "6h",
    "lookback": "14d",
    "decay_halflife": "3d",
    "vol_halflife": "11d",
    "model": "emp-exp",
    "giveup": 0.15,
    "min_stop": 0.005,
    "tp_gain": 1.0,
    "tp_margin": 0.002,
    "step": 5,
    "auto_start": True,
    "recalc_on_ohlc": True,
}

SIM_START = 100.0
SIM_SLIP = 0.0002
SLIP = 0.01
MIN_ORDER = 10.0
REPRICE_TOL = 0.05
MAX_TICKS = 10000

DIR = os.environ.get("DATA_DIR", "data").rstrip("/")
PORT = int(os.environ.get("HTTP_PORT", "8000"))

log = logging.getLogger("ladder2_bot")
LOCK = threading.Lock()

X: dict[str, Any] = {"idx": 0, "dec": 4, "maxlev": 40.0}
ST: dict[str, Any] = {}
TRADES: list[dict[str, Any]] = []
TICKS: deque[tuple[float, float]] = deque(maxlen=MAX_TICKS)
OHLC_CACHE: dict[str, Any] = {"ts": 0.0, "bars": None, "sec": 3600.0, "dn": None, "up": None, "v": None}
NAMES: dict[Any, str] = {}
OPEN: set[Any] = set()
PENDING: dict[str, Any] = {}
VIEW: dict[str, Any] = {}

EX: Any = None
MODE: str = "sim"
PASSWORD: str = ""
STATE_FILE: str = ""
TRADES_FILE: str = ""
TICKS_FILE: str = ""


def floor_dec(x: float) -> float:
    f = 10 ** int(X["dec"])
    return max(0.0, math.floor(x * f + 1e-9) / f)


def fresh_state(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "initialized": False,
        "phase": "idle",        # idle | enter | long | rescue | one_x
        "E0": None,
        "P0": None,
        "level": 0,
        "plan": None,
        "projected_ladder": [],
        "rescue_pending_stop": False,
        "orders": {},           # name -> {oid, kind, buy, px, sz, ro, t}
        "enter_ctx": None,      # {lev, target_eq, then}
        "pos": 0.0,
        "avg": 0.0,
        "realised": 0.0,
        "note": "",
        "cfg": {**DEFAULTS, **(cfg or {})},
    }


def load_state(path: str) -> dict[str, Any]:
    base = fresh_state()
    try:
        with open(path, "r", encoding="utf-8") as h:
            raw = json.load(h)
        if isinstance(raw, dict):
            for k, v in base.items():
                if k not in raw:
                    raw[k] = v
            raw["cfg"] = {**DEFAULTS, **(raw.get("cfg") or {})}
            return raw
    except (OSError, ValueError):
        pass
    return base


def save_state() -> None:
    os.makedirs(DIR, exist_ok=True)
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as h:
        json.dump(ST, h, indent=2)
    os.replace(tmp, STATE_FILE)


def load_ticks() -> None:
    if not os.path.exists(TICKS_FILE):
        return
    try:
        with open(TICKS_FILE, "r", encoding="utf-8") as h:
            for line in h:
                parts = line.strip().split()
                if len(parts) == 2:
                    TICKS.append((float(parts[0]), float(parts[1])))
    except (OSError, ValueError):
        pass


def append_tick(now: float, px: float) -> None:
    TICKS.append((now, px))
    os.makedirs(DIR, exist_ok=True)
    with open(TICKS_FILE, "a", encoding="utf-8") as h:
        h.write(f"{now:.1f} {px}\n")


def load_trades() -> None:
    if not os.path.exists(TRADES_FILE):
        return
    try:
        with open(TRADES_FILE, "r", encoding="utf-8") as h:
            for line in h:
                line = line.strip()
                if line:
                    TRADES.append(json.loads(line))
    except (OSError, ValueError):
        pass
    del TRADES[:-2000]


def append_trade(row: dict[str, Any]) -> None:
    TRADES.append(row)
    del TRADES[:-2000]
    os.makedirs(DIR, exist_ok=True)
    with open(TRADES_FILE, "a", encoding="utf-8") as h:
        h.write(json.dumps(row) + "\n")


# ---- OHLC fetching & empirical probability engine (ladder2.py) ----
def find_or_fetch_ohlc(force_fetch: bool = False) -> Bars | None:
    """Locate existing Binance/Yahoo OHLC CSV or fetch fresh data."""
    binance_csv = csv_path("binance", COIN + "USDT", "1h")
    yahoo_csv = csv_path("yahoo", COIN + "-USD", "1d")

    if force_fetch:
        try:
            fetch_binance(COIN + "USDT", "1h", binance_csv)
        except Exception as e:
            log.warning("binance fetch skipped/failed: %s", e)
        try:
            fetch_yahoo(COIN + "-USD", yahoo_csv)
        except Exception as e:
            log.warning("yahoo fetch skipped/failed: %s", e)

    chosen = None
    if os.path.exists(binance_csv):
        chosen = binance_csv
    elif os.path.exists(yahoo_csv):
        chosen = yahoo_csv
    else:
        try:
            fetch_binance(COIN + "USDT", "1h", binance_csv)
            if os.path.exists(binance_csv):
                chosen = binance_csv
        except Exception as e:
            log.warning("initial binance fetch failed: %s", e)
        if not chosen:
            try:
                fetch_yahoo(COIN + "-USD", yahoo_csv)
                if os.path.exists(yahoo_csv):
                    chosen = yahoo_csv
            except Exception as e:
                log.warning("initial yahoo fetch failed: %s", e)

    if not chosen:
        return None
    try:
        return Bars(chosen)
    except SystemExit as e:
        log.warning("OHLC bars unusable (%s): %s", chosen, e)
        return None


def refresh_ohlc_cache(force_fetch: bool = False) -> dict[str, Any]:
    now = time.time()
    if not force_fetch and OHLC_CACHE["dn"] is not None and (now - OHLC_CACHE["ts"]) < 60:
        return OHLC_CACHE
    b = find_or_fetch_ohlc(force_fetch=force_fetch)
    if b is None:
        return OHLC_CACHE
    cfg = ST.get("cfg", DEFAULTS)
    H = to_bars(str(cfg.get("horizon", "6h")), b.sec)
    hl_vol = to_bars(str(cfg.get("vol_halflife", "11d")), b.sec)
    if len(b.c) <= H + 55:
        return OHLC_CACHE
    dn, up = excursions(b, H)
    v = ewma_var(b.c, hl_vol)
    OHLC_CACHE.update(ts=now, bars=b, sec=b.sec, H=H, dn=dn, up=up, v=v)
    return OHLC_CACHE


def _weighted_emp(vals: np.ndarray, ages: np.ndarray, model: str, lb_bars: int, hl_dec_bars: float) -> Emp:
    if model == "emp-flat":
        w = np.ones_like(ages, dtype=float)
    elif model == "emp-linear":
        w = np.clip((max(1.0, float(lb_bars)) - ages) / max(1.0, float(lb_bars)), 1e-12, None)
    elif model == "emp-inverse":
        w = 1.0 / np.maximum(1.0, ages)
    else:
        w = 0.5 ** (ages / max(1.0, float(hl_dec_bars)))
    return Emp(vals, w)


def get_empirical_dist(prob: float, down: bool = True, force_fetch: bool = False) -> float | None:
    """Return drop/rise fraction touched with target probability `prob` using empirical OHLC."""
    cache = refresh_ohlc_cache(force_fetch=force_fetch)
    dn = cache.get("dn")
    if dn is None:
        # Fallback from recent ticks if no OHLC CSV yet
        if len(TICKS) < 15:
            return None
        pts = list(TICKS)
        r2 = sum(math.log(b / a) ** 2 for (_, a), (_, b) in zip(pts, pts[1:]))
        dt = max(pts[-1][0] - pts[0][0], 1.0)
        sig = math.sqrt(r2 / dt * 3600.0)
        return max(0.001, min(0.25, -sig * ND.inv_cdf(prob / 2.0)))

    cfg = ST.get("cfg", DEFAULTS)
    b: Bars = cache["bars"]
    H: int = cache["H"]
    model = str(cfg.get("model", "emp-exp"))
    lb_bars = min(len(dn), max(30, to_bars(str(cfg.get("lookback", "14d")), b.sec)))
    hl_dec_bars = max(1.0, float(to_bars(str(cfg.get("decay_halflife", "3d")), b.sec)))

    end_i = len(dn)
    start_i = max(0, end_i - lb_bars)
    vals = dn[start_i:end_i] if down else cache["up"][start_i:end_i]
    if len(vals) < 10:
        return None
    ages = (end_i - np.arange(start_i, end_i)).astype(float)
    emp = _weighted_emp(vals, ages, model, lb_bars, hl_dec_bars)
    d = emp.dist(prob)
    return max(0.0005, min(0.35, float(d)))


def get_touch_probability(drop_frac: float, force_fetch: bool = False) -> float:
    """Estimate probability that `drop_frac` is touched over horizon using empirical OHLC."""
    if drop_frac <= 0:
        return 1.0
    cache = refresh_ohlc_cache(force_fetch=force_fetch)
    dn = cache.get("dn")
    if dn is None:
        return 0.5
    cfg = ST.get("cfg", DEFAULTS)
    b: Bars = cache["bars"]
    model = str(cfg.get("model", "emp-exp"))
    lb_bars = min(len(dn), max(30, to_bars(str(cfg.get("lookback", "14d")), b.sec)))
    hl_dec_bars = max(1.0, float(to_bars(str(cfg.get("decay_halflife", "3d")), b.sec)))

    end_i = len(dn)
    start_i = max(0, end_i - lb_bars)
    vals = dn[start_i:end_i]
    if len(vals) < 10:
        return 0.5
    ages = (end_i - np.arange(start_i, end_i)).astype(float)
    emp = _weighted_emp(vals, ages, model, lb_bars, hl_dec_bars)
    return float(emp.prob(drop_frac))


# ---- ladder & rescue mathematics ----
def solve_rescue(E1: float, S1: float, stop_px: float, lev: float, E0: float, P0: float) -> tuple[float, float] | None:
    """Compute (rescue_price, rescue_size) so returning to P0 restores E0 (fees included)."""
    lp = lev * HEADROOM

    def eq_at_p0(r: float) -> tuple[float, float]:
        er = E1 + S1 * (r - stop_px)
        s2 = max(0.0, lp * er / max(r, 1e-9) - S1)
        back = er - MAKER_FEE * s2 * r + (S1 + s2) * (P0 - r)
        return s2, back

    hi, lo = stop_px, stop_px * 0.25
    if eq_at_p0(hi)[1] >= E0:
        return hi, eq_at_p0(hi)[0]
    if eq_at_p0(lo)[1] < E0:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if eq_at_p0(mid)[1] >= E0:
            lo = mid
        else:
            hi = mid
    s2, back = eq_at_p0(lo)
    if s2 <= 0 or back < 0.98 * E0:
        return None
    return lo, s2


def make_plan(price: float, eq: float, pos: float, force_fetch: bool = False) -> dict[str, Any] | None:
    """Choose tightest stop whose rescue gap >= 70% empirical drop distance, plus TP."""
    cfg = ST["cfg"]
    lev = min(float(cfg["lev"]), float(X["maxlev"]))
    entry = float(ST["avg"] or price)
    E0 = float(ST["E0"] or eq)
    P0 = float(ST["P0"] or entry)
    dp = get_empirical_dist(float(cfg["prob"]), down=True, force_fetch=force_fetch)
    if dp is None or pos <= 0:
        return None

    D = eq - pos * (price - entry)
    hi = min(entry, price) * (1.0 - float(cfg["min_stop"]))
    lo = entry * (1.0 - 0.8 / max(lev, 1.0))
    if lo >= hi:
        lo = hi * 0.9

    def at(s: float) -> dict[str, Any] | None:
        e1 = D + pos * (s - entry) - TAKER_FEE * pos * s
        if e1 <= 0.1 * E0:
            return None
        res = solve_rescue(e1, 0.0, s, lev, E0, P0)
        if not res:
            return None
        r_px, r_sz = res
        gap = (s - r_px) / max(s, 1e-9)
        return {"stop": s, "E1": e1, "r": r_px, "S2": r_sz, "gap": gap}

    cands = [at(hi + (lo - hi) * k / 80.0) for k in range(81)]
    good = [k for k, c in enumerate(cands) if c and c["gap"] >= dp]
    weak = False
    if good:
        k = good[0]
        c = cands[k]
        assert c is not None
        if k > 0:
            a, b = hi + (lo - hi) * (k - 1) / 80.0, c["stop"]
            for _ in range(30):
                m = (a + b) / 2.0
                cm = at(m)
                if cm and cm["gap"] >= dp:
                    b, c = m, cm
                else:
                    a = m
    else:
        valid = [c for c in cands if c]
        weak = True
        if valid:
            c = max(valid, key=lambda x: x["gap"])
        else:
            c = {"stop": lo, "E1": None, "r": None, "S2": 0.0, "gap": 0.0}

    tp_px, tp_sz = None, 0.0
    if int(ST.get("level", 0)) > 0 or float(cfg.get("tp_gain", 0.0)) > 0:
        gain_mult = float(cfg["tp_margin"]) if int(ST.get("level", 0)) > 0 else float(cfg["tp_gain"])
        target_eq = E0 * (1.0 + gain_mult)
        raw_tp = entry + (target_eq - D) / pos
        tp_px = max(raw_tp, price * 1.001)
        et = D + pos * (tp_px - entry)
        tp_sz = floor_dec(max(0.0, pos - et / tp_px))

    return {
        **c,
        "weak": weak,
        "dp": dp,
        "stop_sz": floor_dec(pos),
        "S2": floor_dec(c["S2"]) if c.get("r") else 0.0,
        "tp": tp_px,
        "tp_sz": tp_sz,
    }


# ---- exchanges ----
def load_exchange_meta() -> None:
    u = post("/info", {"type": "meta"})["universe"]
    i = next(idx for idx, m in enumerate(u) if m["name"] == COIN)
    X.update(idx=i, dec=int(u[i]["szDecimals"]), maxlev=float(u[i]["maxLeverage"]))


class SimExchange:
    live = False

    def __init__(self, st: dict[str, Any]) -> None:
        self.d = st.setdefault("sim", {"cash": SIM_START, "pos": 0.0, "avg": 0.0, "orders": {}, "n": 1})
        self.px: float = 0.0

    def price(self) -> float:
        self.px = float(post("/info", {"type": "allMids"})[COIN])
        return self.px

    def account(self) -> tuple[float, float, float, float]:
        d = self.d
        eq = (d["cash"] + d["pos"] * (self.px - d["avg"])) if d["pos"] else d["cash"]
        used_margin = (d["pos"] * d["avg"]) / max(float(ST["cfg"]["lev"]), 1.0)
        avail = max(0.0, eq - used_margin)
        return eq, d["pos"], d["avg"], avail

    def _add(self, o: dict[str, Any]) -> str:
        oid = f"sim-{self.d['n']}"
        self.d["n"] += 1
        self.d["orders"][oid] = o
        return oid

    def limit(self, buy: bool, px: float, size: float, ro: bool) -> str | None:
        if size <= 0:
            return None
        if buy:
            _, _, _, avail = self.account()
            req_margin = (size * px) / max(float(ST["cfg"]["lev"]), 1.0)
            if req_margin > avail * 1.001:
                raise RuntimeError("insufficient margin for simulated limit buy")
        return self._add({"kind": "limit", "buy": buy, "px": px, "sz": size, "ro": ro})

    def stop(self, trigger: float, size: float) -> str | None:
        if size <= 0:
            return None
        return self._add({"kind": "stop", "buy": False, "px": trigger, "sz": size, "ro": True})

    def cancel(self, oid: Any) -> bool:
        return self.d["orders"].pop(oid, None) is not None

    def close_all(self) -> None:
        d = self.d
        if d["pos"] > 0:
            fee = TAKER_FEE * d["pos"] * self.px
            d["cash"] += (self.px - d["avg"]) * d["pos"] - fee
            d["pos"], d["avg"] = 0.0, 0.0
        d["orders"].clear()

    def poll(self) -> tuple[list[dict[str, Any]], set[Any]]:
        d, p, out = self.d, self.px, []
        for oid, o in list(d["orders"].items()):
            sz = min(o["sz"], d["pos"]) if o["ro"] else o["sz"]
            if o["kind"] == "limit":
                touched = (p <= o["px"] * 1.0002) if o["buy"] else (p >= o["px"] * 0.9998)
                if touched and sz > 0:
                    fill_px = p if o["buy"] else max(o["px"], p)
                    fee = MAKER_FEE * sz * fill_px
                    del d["orders"][oid]
                    if o["buy"]:
                        new_pos = d["pos"] + sz
                        d["avg"] = (d["pos"] * d["avg"] + sz * fill_px) / new_pos
                        d["pos"] = new_pos
                        d["cash"] -= fee
                    else:
                        d["cash"] += (fill_px - d["avg"]) * sz - fee
                        d["pos"] = max(0.0, d["pos"] - sz)
                        if d["pos"] < 1e-12:
                            d["pos"], d["avg"] = 0.0, 0.0
                    out.append({"oid": oid, "buy": o["buy"], "sz": sz, "px": fill_px, "fee": fee, "taker": False, "t": time.time()})
            elif o["kind"] == "stop" and p <= o["px"] and sz > 0:
                fill_px = p * (1.0 - SIM_SLIP)
                fee = TAKER_FEE * sz * fill_px
                del d["orders"][oid]
                d["cash"] += (fill_px - d["avg"]) * sz - fee
                d["pos"] = max(0.0, d["pos"] - sz)
                if d["pos"] < 1e-12:
                    d["pos"], d["avg"] = 0.0, 0.0
                out.append({"oid": oid, "buy": False, "sz": sz, "px": fill_px, "fee": fee, "taker": True, "t": time.time()})
        return out, set(d["orders"])

    def reset(self) -> None:
        self.d.clear()
        self.d.update(cash=SIM_START, pos=0.0, avg=0.0, orders={}, n=1)


class HLExchange:
    live = True

    def __init__(self, me: str, key_int: int, st: dict[str, Any]) -> None:
        self.me, self.key, self.st = me, key_int, st
        self.seen: set[str] = set(st.setdefault("tids", []))
        self.ms: int = int(st.get("fill_ms") or (time.time() * 1000 - 60000))

    def price(self) -> float:
        return float(post("/info", {"type": "allMids"})[COIN])

    def account(self) -> tuple[float, float, float, float]:
        a = post("/info", {"type": "clearinghouseState", "user": self.me})
        pos, avg = 0.0, 0.0
        for p in a.get("assetPositions", []):
            item = p.get("position", {})
            if item.get("coin") == COIN:
                pos += float(item.get("szi") or 0.0)
                avg = float(item.get("entryPx") or 0.0)
        ms = a.get("marginSummary", {})
        eq = float(ms.get("accountValue") or 0.0)
        margin_used = float(ms.get("totalMarginUsed") or 0.0)
        avail = max(0.0, eq - margin_used)
        return eq, pos, avg, avail

    def _place(self, o: dict[str, Any]) -> Any:
        res = send({"type": "order", "orders": [o], "grouping": "na"}, self.key)
        for x in statuses(res) or [{"error": json.dumps(res)}]:
            if "resting" in x:
                return x["resting"]["oid"]
            if "filled" in x:
                return x["filled"]["oid"]
            msg = json.dumps(x)
            if "margin" in msg.lower() or "insufficient" in msg.lower():
                raise RuntimeError(f"margin rejected order: {msg}")
            log.warning("order not placed: %s", msg)
        return None

    def limit(self, buy: bool, px: float, size: float, ro: bool) -> Any:
        o = {
            "a": X["idx"],
            "b": buy,
            "p": wire(float(f"{px:.5g}")),
            "s": wire(size),
            "r": ro,
            "t": {"limit": {"tif": "Gtc" if buy and not ro else "Alo"}},
        }
        return self._place(o)

    def stop(self, trigger: float, size: float) -> Any:
        o = {
            "a": X["idx"],
            "b": False,
            "p": wire(float(f"{trigger * (1.0 - SLIP):.5g}")),
            "s": wire(size),
            "r": True,
            "t": {"trigger": {"isMarket": True, "triggerPx": wire(float(f"{trigger:.5g}")), "tpsl": "sl"}},
        }
        return self._place(o)

    def ioc(self, buy: bool, size: float, ro: bool) -> bool:
        px = wire(float(f"{self.price() * (1.0 + SLIP if buy else 1.0 - SLIP):.5g}"))
        o = {"a": X["idx"], "b": buy, "p": px, "s": wire(size), "r": ro, "t": {"limit": {"tif": "Ioc"}}}
        res = send({"type": "order", "orders": [o], "grouping": "na"}, self.key)
        return bool(statuses(res)) and all("filled" in x for x in statuses(res))

    def cancel(self, oid: Any) -> bool:
        sts = statuses(send({"type": "cancel", "cancels": [{"a": X["idx"], "o": oid}]}, self.key))
        return bool(sts) and all(x == "success" for x in sts)

    def close_all(self) -> None:
        _, pos, _, _ = self.account()
        if pos > 0:
            self.ioc(False, floor_dec(pos), True)
        for o in list(ST.get("orders", {}).values()):
            if o.get("oid") is not None:
                self.cancel(o["oid"])
        ST["orders"].clear()

    def poll(self) -> tuple[list[dict[str, Any]], set[Any]]:
        out: list[dict[str, Any]] = []
        for f in post("/info", {"type": "userFillsByTime", "user": self.me, "startTime": self.ms}):
            tid = str(f.get("tid") or f.get("hash"))
            if f.get("coin") != COIN or tid in self.seen:
                continue
            self.seen.add(tid)
            self.st["tids"] = (self.st.get("tids", []) + [tid])[-300:]
            out.append({
                "oid": f.get("oid"),
                "buy": f.get("side") == "B",
                "sz": float(f.get("sz") or 0.0),
                "px": float(f.get("px") or 0.0),
                "fee": float(f.get("fee") or 0.0),
                "taker": bool(f.get("crossed")),
                "t": float(f.get("time") or time.time() * 1000) / 1000.0,
            })
        if out:
            self.ms = self.st["fill_ms"] = int(max(x["t"] for x in out) * 1000) - 120000
        opened = {
            o.get("oid")
            for o in post("/info", {"type": "frontendOpenOrders", "user": self.me})
            if o.get("coin") == COIN
        }
        return sorted(out, key=lambda x: x["t"]), opened


def set_leverage(lev: float) -> bool:
    if not EX.live:
        return True
    lev_i = max(1, int(min(lev, float(X["maxlev"]))))
    for cross in (True, False):
        res = send({"type": "updateLeverage", "asset": X["idx"], "isCross": cross, "leverage": lev_i}, EX.key)
        if res.get("status") == "ok":
            log.info("set leverage %dx (%s)", lev_i, "cross" if cross else "isolated")
            return True
    log.warning("failed to set leverage %dx", lev_i)
    return False


# ---- order management & fills ----
def sync_order(name: str, want: dict[str, Any] | None, force: bool = False) -> bool:
    cur = ST["orders"].get(name)
    if want is None:
        if cur:
            if EX.cancel(cur["oid"]):
                ST["orders"].pop(name, None)
        return True
    if cur and not force and cur["kind"] == want["kind"] and abs(cur["px"] / max(want["px"], 1e-9) - 1.0) < 1e-6:
        if abs(cur["sz"] - want["sz"]) <= REPRICE_TOL * max(want["sz"], 1e-9):
            return True
    if cur:
        if not EX.cancel(cur["oid"]):
            return False
        ST["orders"].pop(name, None)
    if want["kind"] == "stop":
        oid = EX.stop(want["px"], want["sz"])
    else:
        oid = EX.limit(want["buy"], want["px"], want["sz"], want["ro"])
    if oid is None:
        return False
    ST["orders"][name] = {**want, "oid": oid, "t": time.time()}
    NAMES[oid] = name
    return True


def place_stop_and_rescue(plan: dict[str, Any], eq: float, pos: float) -> None:
    """Place the stop order and attempt to place the rescue order (deferring if margin blocks it)."""
    stop_ok = sync_order("stop", {"kind": "stop", "buy": False, "px": plan["stop"], "sz": plan["stop_sz"], "ro": True})
    if not stop_ok:
        return
    if plan.get("r") and plan.get("S2", 0.0) > 0 and plan["S2"] * plan["r"] >= MIN_ORDER:
        try:
            placed = sync_order("rescue", {"kind": "limit", "buy": True, "px": plan["r"], "sz": plan["S2"], "ro": False})
            ST["rescue_pending_stop"] = not placed
        except RuntimeError as e:
            if "margin" in str(e).lower():
                ST["rescue_pending_stop"] = True
                ST["note"] = "rescue deferred until stop triggers (margin tight)"
                log.info("rescue order deferred until stop triggers: %s", e)
            else:
                raise
    else:
        ST["rescue_pending_stop"] = False


def book_fill(f: dict[str, Any]) -> float:
    pnl = 0.0
    if f["buy"]:
        n_pos = ST["pos"] + f["sz"]
        ST["avg"] = (ST["pos"] * ST["avg"] + f["sz"] * f["px"]) / n_pos if n_pos > 0 else 0.0
        ST["pos"] = n_pos
    else:
        pnl = (f["px"] - ST["avg"]) * min(f["sz"], ST["pos"])
        ST["pos"] = max(0.0, ST["pos"] - f["sz"])
        if ST["pos"] < 1e-12:
            ST["pos"], ST["avg"] = 0.0, 0.0
    pnl -= f["fee"]
    ST["realised"] += pnl
    return pnl


def switch_to_one_x(price: float, eq: float, pos: float, reason: str) -> None:
    sync_order("rescue", None)
    sync_order("stop", None)
    sync_order("tp", None)
    ST["rescue_pending_stop"] = False
    target_1x = floor_dec(eq / max(price, 1e-9))
    if pos > target_1x + (10 ** (-int(X["dec"]))):
        trim_sz = floor_dec(pos - target_1x)
        if trim_sz > 0 and trim_sz * price >= MIN_ORDER:
            if EX.live:
                EX.ioc(False, trim_sz, True)
            else:
                d = EX.d
                fee = TAKER_FEE * trim_sz * price
                d["cash"] += (price - d["avg"]) * trim_sz - fee
                d["pos"] = max(0.0, d["pos"] - trim_sz)
    ST.update(phase="one_x", plan=None, note=reason)
    log.info("switched to 1x mode: %s", reason)


def on_fill(f: dict[str, Any], eq: float, pos: float) -> None:
    name = NAMES.get(f["oid"]) or "fill"
    pnl = book_fill(f)
    append_trade({
        "t": f["t"],
        "name": name,
        "side": "B" if f["buy"] else "A",
        "sz": f["sz"],
        "px": f["px"],
        "fee": f["fee"],
        "pnl": pnl,
        "eq": eq,
        "level": ST.get("level", 0),
        "taker": f["taker"],
    })
    full = f["oid"] not in OPEN
    cfg = ST["cfg"]
    lev = min(float(cfg["lev"]), float(X["maxlev"]))

    if name == "entry" and full:
        ST["orders"].pop("entry", None)
        ctx = ST.get("enter_ctx") or {"then": "long"}
        if ctx.get("then") == "long":
            ST.update(
                phase="long",
                level=0,
                E0=eq,
                P0=f["px"],
                plan=None,
                projected_ladder=build_ladder(
                    f["px"], eq, lev,
                    get_empirical_dist(float(cfg["prob"]), True) or 0.03,
                    rescues=4,
                    min_stop=float(cfg["min_stop"]),
                ),
                note="initial long filled; computing 70% rescue stop",
            )
        else:
            switch_to_one_x(f["px"], eq, pos, "1x entry complete")

    elif name == "stop" and full:
        ST["orders"].pop("stop", None)
        sync_order("tp", None)
        E0 = float(ST.get("E0") or eq)
        P0 = float(ST.get("P0") or f["px"])
        res = solve_rescue(eq, pos, f["px"], lev, E0, P0)
        if not res:
            switch_to_one_x(f["px"], eq, pos, "give up: no viable rescue back to E0")
            return
        r_px, r_sz = res
        r_sz = floor_dec(r_sz)
        drop_now = max(0.0, (f["px"] - r_px) / max(f["px"], 1e-9))
        p_fill = get_touch_probability(drop_now)
        if p_fill < float(cfg["giveup"]) or r_sz * r_px < MIN_ORDER:
            switch_to_one_x(f["px"], eq, pos, f"give up: rescue P(fill) {p_fill:.1%} < giveup")
            return
        ST.update(
            phase="rescue",
            rescue_pending_stop=False,
            plan={"stop": f["px"], "r": r_px, "S2": r_sz, "gap": drop_now, "p_fill": p_fill},
            note=f"stop triggered; rescue placed at {r_px:.1f} (P={p_fill:.0%})",
        )
        sync_order("rescue", {"kind": "limit", "buy": True, "px": r_px, "sz": r_sz, "ro": False}, force=True)

    elif name == "rescue" and full:
        ST["orders"].pop("rescue", None)
        new_lvl = int(ST.get("level", 0)) + 1
        ST.update(phase="long", level=new_lvl, plan=None, rescue_pending_stop=False, note=f"rescue filled (level {new_lvl})")

    elif name == "tp" and full:
        ST["orders"].pop("tp", None)
        switch_to_one_x(f["px"], eq, pos, "take-profit reached; locked at 1x")


def start_ladder_cycle(price: float, eq: float, pos: float, force_first_start: bool = False) -> None:
    cfg = ST["cfg"]
    lev = min(float(cfg["lev"]), float(X["maxlev"]))
    set_leverage(lev)

    if not ST.get("initialized"):
        ST["initialized"] = True
        if EX.live:
            target_eq = eq
        else:
            target_eq = SIM_START
    else:
        target_eq = eq

    if pos > 0:
        ST.update(
            phase="long",
            level=int(ST.get("level", 0)),
            E0=float(ST.get("E0") or eq),
            P0=float(ST.get("P0") or ST.get("avg") or price),
            plan=None,
            note="active position attached to ladder",
        )
        return

    if target_eq * lev < MIN_ORDER:
        ST["note"] = "equity too small for minimum order"
        return

    ST.update(
        phase="enter",
        level=0,
        E0=target_eq,
        P0=price,
        plan=None,
        enter_ctx={"lev": lev, "target_eq": target_eq, "then": "long"},
        note=f"entering at {lev:.0f}x on ${target_eq:.2f}",
    )


def apply_pending_actions(price: float, eq: float, pos: float) -> None:
    with LOCK:
        pend = dict(PENDING)
        PENDING.clear()

    if pend.get("reset") and not EX.live:
        EX.reset()
        ST.clear()
        ST.update(fresh_state())
        EX.d = ST.setdefault("sim", EX.d)
        TRADES.clear()
        start_ladder_cycle(price, SIM_START, 0.0, force_first_start=True)
        return

    if "cfg" in pend:
        old_cfg = dict(ST["cfg"])
        new_cfg = {**old_cfg, **pend["cfg"]}
        lev_changed = abs(float(new_cfg["lev"]) - float(old_cfg["lev"])) > 1e-9
        strategy_changed = any(
            new_cfg[k] != old_cfg[k]
            for k in ("prob", "horizon", "lookback", "decay_halflife", "vol_halflife", "model", "giveup", "min_stop", "tp_gain", "tp_margin")
        )
        ST["cfg"] = new_cfg
        OHLC_CACHE["ts"] = 0.0

        if lev_changed:
            log.info("leverage changed from %sx to %sx: closing position and reopening", old_cfg["lev"], new_cfg["lev"])
            EX.close_all()
            ST.update(phase="idle", plan=None, pos=0.0, avg=0.0, note="leverage changed; reopening")
            start_ladder_cycle(price, EX.account()[0], 0.0)
        elif strategy_changed:
            log.info("strategy config changed: cancelling stop/rescue and replanning")
            sync_order("stop", None)
            sync_order("rescue", None)
            sync_order("tp", None)
            ST["plan"] = None
            if ST["phase"] == "long":
                ST["note"] = "config changed; recalculating stop and rescue"

    if pend.get("start_ladder"):
        start_ladder_cycle(price, eq, pos)


def step_machine(price: float, eq: float, pos: float, now: float) -> None:
    cfg = ST["cfg"]
    lev = min(float(cfg["lev"]), float(X["maxlev"]))

    if not ST.get("initialized") and (cfg.get("auto_start") or not EX.live):
        start_ladder_cycle(price, eq, pos, force_first_start=True)

    ph = ST.get("phase", "idle")
    if ph == "idle":
        return

    if ph == "enter":
        ctx = ST.get("enter_ctx") or {"lev": lev, "target_eq": eq, "then": "long"}
        use_eq = float(ctx.get("target_eq") or eq)
        use_lev = min(float(ctx.get("lev") or lev), float(X["maxlev"]))
        notional = use_lev * HEADROOM * use_eq
        sz = floor_dec(max(0.0, (notional / max(price, 1e-9)) - pos))
        if sz * price < MIN_ORDER:
            if pos > 0:
                ST.update(phase="long", level=0, E0=eq, P0=price, plan=None)
            else:
                ST["note"] = "order size below exchange minimum ($10)"
            return
        cur = ST["orders"].get("entry")
        if not cur or (now - cur.get("t", 0.0)) > 60.0 or abs(cur.get("px", price) / price - 1.0) > 0.002:
            sync_order("entry", {"kind": "limit", "buy": True, "px": price * 0.9995, "sz": sz, "ro": False}, force=True)

    elif ph == "long":
        if pos <= 0:
            ST.update(phase="idle", plan=None, note="position closed")
            return
        if ST.get("plan") is None or cfg.get("recalc_on_ohlc", True):
            new_plan = make_plan(price, eq, pos)
            if new_plan is not None:
                ST["plan"] = new_plan
                if not ST.get("projected_ladder"):
                    ST["projected_ladder"] = build_ladder(
                        float(ST.get("P0") or price),
                        float(ST.get("E0") or eq),
                        lev,
                        new_plan["dp"],
                        rescues=4,
                        min_stop=float(cfg["min_stop"]),
                    )
        p = ST.get("plan")
        if p:
            ST["note"] = "widest affordable stop used (70% gap not reached)" if p.get("weak") else f"70% rescue gap {p['gap']*100:.2f}%"
            place_stop_and_rescue(p, eq, pos)
            if p.get("tp") and p.get("tp_sz", 0.0) * p["tp"] >= MIN_ORDER:
                sync_order("tp", {"kind": "limit", "buy": False, "px": p["tp"], "sz": p["tp_sz"], "ro": True})
            else:
                sync_order("tp", None)

    elif ph == "rescue":
        p = ST.get("plan") or {}
        r_px = p.get("r")
        if not r_px:
            switch_to_one_x(price, eq, pos, "give up: missing rescue price")
            return
        drop_now = max(0.0, (price - r_px) / max(price, 1e-9)) if price > r_px else 0.0
        p_fill = get_touch_probability(drop_now) if cfg.get("recalc_on_ohlc", True) else float(p.get("p_fill", 1.0))
        p["p_fill"] = p_fill
        if p_fill < float(cfg["giveup"]):
            switch_to_one_x(price, eq, pos, f"give up: rescue fill prob {p_fill:.1%} < {float(cfg['giveup'])*100:.0f}%")
            return
        r_sz = floor_dec(float(p.get("S2") or 0.0))
        if r_sz * r_px < MIN_ORDER:
            switch_to_one_x(price, eq, pos, "give up: rescue order below minimum size")
            return
        sync_order("rescue", {"kind": "limit", "buy": True, "px": r_px, "sz": r_sz, "ro": False})

    elif ph == "one_x":
        for k in list(ST["orders"].keys()):
            sync_order(k, None)


def tick() -> None:
    now = time.time()
    price = EX.price()
    append_tick(now, price)
    refresh_ohlc_cache(force_fetch=False)

    fills, opened = EX.poll()
    OPEN.clear()
    OPEN.update(opened)

    eq, pos, avg, avail = EX.account()
    ST["pos"], ST["avg"] = pos, avg

    apply_pending_actions(price, eq, pos)
    eq, pos, avg, avail = EX.account()
    ST["pos"], ST["avg"] = pos, avg

    for f in fills:
        on_fill(f, eq, pos)
        eq, pos, avg, avail = EX.account()
        ST["pos"], ST["avg"] = pos, avg

    for name, o in list(ST["orders"].items()):
        if o.get("oid") not in OPEN:
            ST["orders"].pop(name, None)

    step_machine(price, eq, pos, now)
    save_state()

    p = ST.get("plan") or {}
    ph = ST.get("phase")
    lines = {
        "stop": p.get("stop") if ph == "long" else None,
        "rescue": p.get("r") if ph in ("long", "rescue") else None,
        "tp": p.get("tp") if ph == "long" else None,
        "P0": ST.get("P0"),
        "avg": ST.get("avg") or None,
    }
    pts = list(TICKS)[-500:]
    with LOCK:
        VIEW.update({
            "ts": now,
            "mode": MODE,
            "price": price,
            "equity": eq,
            "avail": avail,
            "pos": pos,
            "avg": avg,
            "phase": ph,
            "level": ST.get("level", 0),
            "E0": ST.get("E0"),
            "P0": ST.get("P0"),
            "realised": ST.get("realised", 0.0),
            "note": ST.get("note", ""),
            "rescue_pending_stop": ST.get("rescue_pending_stop", False),
            "cfg": dict(ST["cfg"]),
            "plan": p,
            "projected_ladder": ST.get("projected_ladder", []),
            "orders": {k: {"px": v["px"], "sz": v["sz"], "kind": v["kind"]} for k, v in ST["orders"].items()},
            "lines": lines,
            "pts": pts,
            "marks": [r for r in TRADES if r["t"] >= (pts[0][0] if pts else 0)],
            "trades": list(reversed(TRADES[-30:])),
        })


def selftest_live() -> bool:
    px = EX.price()
    sz = max(10 ** (-int(X["dec"])), floor_dec(11.0 / max(px, 1.0)))
    ok_buy = EX.ioc(True, sz, False)
    time.sleep(1.5)
    stop_oid = EX.stop(px * 0.9, sz)
    ok_stop = stop_oid is not None and EX.cancel(stop_oid)
    lim_oid = EX.limit(True, px * 0.95, sz, False)
    ok_lim = lim_oid is not None and EX.cancel(lim_oid)
    _, held, _, _ = EX.account()
    ok_close = held <= 0 or EX.ioc(False, floor_dec(held), True)
    log.info("selftest result: buy=%s stop=%s lim=%s close=%s", ok_buy, ok_stop, ok_lim, ok_close)
    return ok_buy and ok_stop and ok_lim and ok_close


# ---- dashboard HTML & HTTP server ----
DASHBOARD_HTML = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Probability Ladder v2</title><style>
:root{--bg:#fff;--fg:#111;--mut:#666;--card:#f3f3f3}@media(prefers-color-scheme:dark){:root{--bg:#161616;--fg:#eee;--mut:#999;--card:#242424}}
body{font:15px system-ui,sans-serif;background:var(--bg);color:var(--fg);max-width:860px;margin:1.5rem auto;padding:0 1rem}
.g{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:.6rem}.c{background:var(--card);border-radius:8px;padding:.7rem}
.c b{display:block;font-size:1.15rem;margin-top:.2rem}.m{color:var(--mut);font-size:.8rem}
label{display:block;margin:.55rem 0 .2rem}input,select,button{font:inherit;padding:.4rem;border-radius:6px;border:1px solid var(--mut);background:var(--bg);color:var(--fg)}
button{margin-top:.7rem;cursor:pointer}table{width:100%;border-collapse:collapse;font-size:.84rem}td,th{text-align:right;padding:.24rem}td:first-child,th:first-child{text-align:left}
canvas{width:100%;height:260px;background:var(--card);border-radius:8px}.ban{padding:.3rem .6rem;border-radius:6px;font-weight:600}
.sim{background:#cfe8ff;color:#000}.live{background:#ffb3b3;color:#000}.row{display:flex;gap:.5rem;flex-wrap:wrap;align-items:center}
</style>
<h2>BTC Probability Ladder <span id=ban class=ban></span></h2>
<div class=row><button type=button onclick="startLadder()">Start Ladder</button>
<button type=button id=rst style="display:none" onclick="resetSim()">Reset Sim ($100)</button>
<span id=msg class=m></span></div>
<div class=g id=cards style="margin-top:.8rem"></div><p class=m id=status></p>
<canvas id=cv></canvas>
<h3>Active Orders & Recent Trades</h3><div id=orders></div><div id=trades style="margin-top:.6rem"></div>
<h3>Configuration</h3>
<form id=cfgForm onsubmit="return saveCfg(event)">
<label>Leverage (changing closes & reopens)</label><input id=lev type=number step=any min=1 max=50>
<label>Target Rescue Fill Probability (%)</label><input id=prob type=number step=any min=20 max=95>
<label>Horizon (e.g. 6h, 3d, 90m)</label><input id=horizon type=text>
<label>Lookback (e.g. 14d, 30d)</label><input id=lookback type=text>
<label>Decay Halflife (e.g. 3d, 11d)</label><input id=decay type=text>
<label>Empirical Model</label><select id=model><option value=emp-exp>emp-exp</option><option value=emp-linear>emp-linear</option><option value=emp-inverse>emp-inverse</option><option value=emp-flat>emp-flat</option></select>
<label>Give-Up Probability Threshold (%)</label><input id=giveup type=number step=any min=1 max=60>
<label>Min Stop Distance (%)</label><input id=min_stop type=number step=any min=0.1 max=20>
<label>Recalculate Next Stop/Rescue on Updated OHLC</label><select id=recalc><option value=1>yes (dynamic)</option><option value=0>no (fixed initial plan)</option></select>
<label>Tick Interval (seconds)</label><input id=step type=number step=1 min=1 max=60>
<br><button type=submit>Save & Replan</button>
</form>
<script>
let initForm=true;
const $=id=>document.getElementById(id), fmt=(x,d)=>x==null||Number.isNaN(Number(x))?'-':Number(x).toFixed(d);
const card=(t,v,s)=>'<div class=c><span class=m>'+t+'</span><b>'+v+'</b><span class=m>'+(s||'')+'</span></div>';
function drawChart(d){
  const c=$('cv'),r=devicePixelRatio||1,w=c.clientWidth,h=260;c.width=w*r;c.height=h*r;
  const ctx=c.getContext('2d');ctx.scale(r,r);const P=d.pts||[];if(!P.length)return;
  const fg=getComputedStyle(document.body).color;
  const ls=[['stop','#d33'],['rescue','#e90'],['tp','#2a2'],['P0','#27d'],['avg','#888']];
  const ys=P.map(p=>p[1]);ls.forEach(([k])=>{if(d.lines&&d.lines[k])ys.push(d.lines[k])});
  let lo=Math.min(...ys),hi=Math.max(...ys),pad=(hi-lo)*0.06||1;lo-=pad;hi+=pad;
  const t0=P[0][0],t1=P[P.length-1][0],X=t=>48+(t-t0)/(t1-t0||1)*(w-56),Y=v=>h-18-(v-lo)/(hi-lo)*(h-28);
  ctx.font='11px system-ui';ctx.fillStyle=fg;ctx.strokeStyle='#8885';
  for(let i=0;i<=4;i++){const v=lo+(hi-lo)*i/4;ctx.beginPath();ctx.moveTo(48,Y(v));ctx.lineTo(w-8,Y(v));ctx.stroke();ctx.fillText(v.toFixed(0),2,Y(v)+4)}
  ls.forEach(([k,col])=>{const v=d.lines&&d.lines[k];if(!v)return;ctx.strokeStyle=col;ctx.setLineDash([5,4]);ctx.beginPath();ctx.moveTo(48,Y(v));ctx.lineTo(w-8,Y(v));ctx.stroke();ctx.setLineDash([]);ctx.fillStyle=col;ctx.fillText(k+' '+v.toFixed(1),52,Y(v)-3)});
  ctx.fillStyle=fg;P.forEach(p=>{ctx.beginPath();ctx.arc(X(p[0]),Y(p[1]),1.6,0,7);ctx.fill()});
  (d.marks||[]).forEach(m=>{const a=X(m.t),b=Y(m.px),up=m.side==='B';ctx.fillStyle=up?'#2a2':'#d33';ctx.beginPath();ctx.moveTo(a,up?b-8:b+8);ctx.lineTo(a-5,up?b+3:b-3);ctx.lineTo(a+5,up?b+3:b-3);ctx.fill()});
}
async function poll(){
  try{
    const d=await(await fetch('/api/state')).json();if(!d.price)return;
    $('ban').textContent=d.mode==='live'?'LIVE - Hyperliquid':'SIMULATED';
    $('ban').className='ban '+(d.mode==='live'?'live':'sim');
    $('rst').style.display=d.mode==='live'?'none':'';
    const p=d.plan||{},l=d.lines||{};
    $('cards').innerHTML=
      card('Price',fmt(d.price,1),'')+
      card('Phase / Lvl',(d.phase||'-')+' / L'+(d.level||0),d.note||'')+
      card('Equity','$'+fmt(d.equity,2),'Avail $'+fmt(d.avail,2))+
      card('Position',fmt(d.pos,5)+' BTC','$'+fmt((d.pos||0)*(d.price||0),2))+
      card('Stop',l.stop?fmt(l.stop,1):'-',l.stop?fmt((l.stop/d.price-1)*100,2)+'%':'')+
      card('Rescue',l.rescue?fmt(l.rescue,1):'-',p.gap?fmt(p.gap*100,2)+'% gap'+(d.rescue_pending_stop?' (on stop)':''):'');
    $('status').textContent='Updated '+new Date(d.ts*1000).toLocaleTimeString()+' | Model: '+(d.cfg&&d.cfg.model);
    drawChart(d);
    const ordRows=Object.entries(d.orders||{}).map(([k,o])=>'<tr><td>'+k+'</td><td>'+o.kind+'</td><td>'+fmt(o.sz,5)+'</td><td>'+fmt(o.px,1)+'</td></tr>').join('');
    $('orders').innerHTML='<table><tr><th>name</th><th>kind</th><th>size</th><th>price</th></tr>'+(ordRows||'<tr><td colspan=4>no open orders</td></tr>')+'</table>';
    const trRows=(d.trades||[]).map(t=>'<tr><td>'+new Date(t.t*1000).toLocaleTimeString()+'</td><td>'+(t.side==='B'?'BUY ':'SELL ')+t.name+'</td><td>'+fmt(t.sz,5)+'</td><td>'+fmt(t.px,1)+'</td><td>'+fmt(t.pnl,4)+'</td></tr>').join('');
    $('trades').innerHTML='<table><tr><th>time</th><th>side/name</th><th>size</th><th>price</th><th>pnl $</th></tr>'+(trRows||'<tr><td colspan=5>no fills yet</td></tr>')+'</table>';
    if(initForm&&d.cfg){
      $('lev').value=d.cfg.lev;$('prob').value=fmt(d.cfg.prob*100,0);$('horizon').value=d.cfg.horizon;
      $('lookback').value=d.cfg.lookback;$('decay').value=d.cfg.decay_halflife;$('model').value=d.cfg.model;
      $('giveup').value=fmt(d.cfg.giveup*100,0);$('min_stop').value=fmt(d.cfg.min_stop*100,2);
      $('recalc').value=d.cfg.recalc_on_ohlc?1:0;$('step').value=d.cfg.step;initForm=false;
    }
  }catch(e){$('status').textContent='waiting for server...'}
}
async function startLadder(){const r=await fetch('/api/start',{method:'POST'});$('msg').textContent=r.ok?'ladder started':(await r.text())}
async function resetSim(){if(!confirm('Reset simulation to $100?'))return;const r=await fetch('/api/reset',{method:'POST'});$('msg').textContent=r.ok?'reset':(await r.text())}
async function saveCfg(e){
  e.preventDefault();
  const body={lev:+$('lev').value,prob:+$('prob').value/100,horizon:$('horizon').value.trim(),lookback:$('lookback').value.trim(),decay_halflife:$('decay').value.trim(),model:$('model').value,giveup:+$('giveup').value/100,min_stop:+$('min_stop').value/100,recalc_on_ohlc:$('recalc').value==='1',step:+$('step').value};
  const r=await fetch('/api/config',{method:'POST',body:JSON.stringify(body)});
  $('msg').textContent=r.ok?'saved & replanned':(await r.text());return false;
}
poll();setInterval(poll,3000);
</script>"""


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, *args: Any) -> None:
        pass

    def authed(self) -> bool:
        auth = self.headers.get("Authorization", "")
        got = ""
        if auth.startswith("Basic "):
            try:
                got = base64.b64decode(auth[6:]).decode("utf-8", errors="ignore").partition(":")[2]
            except Exception:
                got = ""
        if hmac.compare_digest(got.encode("utf-8"), PASSWORD.encode("utf-8")):
            return True
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="ladder2"')
        self.end_headers()
        return False

    def send_bytes(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if not self.authed():
            return
        if self.path == "/api/state":
            with LOCK:
                payload = json.dumps(VIEW).encode("utf-8")
            self.send_bytes(200, payload, "application/json; charset=utf-8")
        else:
            self.send_bytes(200, DASHBOARD_HTML.encode("utf-8"), "text/html; charset=utf-8")

    def do_POST(self) -> None:
        if not self.authed():
            return
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        if self.path == "/api/start":
            with LOCK:
                PENDING["start_ladder"] = True
            self.send_bytes(200, b"ok", "text/plain")
            return
        if self.path == "/api/reset":
            if MODE != "sim":
                self.send_bytes(400, b"reset only available in simulated mode", "text/plain")
                return
            with LOCK:
                PENDING["reset"] = True
            self.send_bytes(200, b"ok", "text/plain")
            return
        if self.path == "/api/config":
            try:
                d = json.loads(raw.decode("utf-8"))
                c = {
                    "lev": float(d["lev"]),
                    "prob": float(d["prob"]),
                    "horizon": str(d["horizon"]),
                    "lookback": str(d["lookback"]),
                    "decay_halflife": str(d["decay_halflife"]),
                    "model": str(d["model"]),
                    "giveup": float(d["giveup"]),
                    "min_stop": float(d["min_stop"]),
                    "recalc_on_ohlc": bool(d["recalc_on_ohlc"]),
                    "step": int(d["step"]),
                }
                assert 1.0 <= c["lev"] <= float(X["maxlev"])
                assert 0.1 <= c["prob"] <= 0.99
                assert c["model"] in MODELS
                assert 0.005 <= c["giveup"] < c["prob"]
                assert 0.0005 <= c["min_stop"] <= 0.25
                assert 1 <= c["step"] <= 60
                to_bars(c["horizon"], 3600.0)
                to_bars(c["lookback"], 3600.0)
                to_bars(c["decay_halflife"], 3600.0)
            except Exception as e:
                self.send_bytes(400, f"invalid config: {e}".encode("utf-8"), "text/plain")
                return
            with LOCK:
                PENDING["cfg"] = c
            self.send_bytes(200, b"ok", "text/plain")


def main() -> None:
    global EX, MODE, PASSWORD, STATE_FILE, TRADES_FILE, TICKS_FILE

    live = "--hyperliquid" in sys.argv
    sim = "--simulated" in sys.argv
    if live == sim:
        sys.exit("Pass either --simulated or --hyperliquid")

    MODE = "live" if live else "sim"
    STATE_FILE = os.path.join(DIR, f"ladder2_state_{MODE}.json")
    TRADES_FILE = os.path.join(DIR, f"trades_{MODE}.jsonl")
    TICKS_FILE = os.path.join(DIR, "ticks.jsonl")

    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ %(levelname)-7s %(message)s")
    load_exchange_meta()

    ST.clear()
    ST.update(load_state(STATE_FILE))
    if live:
        key_int = int(secret("HL_KEY"), 16)
        me = address(key_int)
        role = post("/info", {"type": "userRole", "user": me})
        if role.get("role") == "agent":
            me = role["data"]["user"]
        EX = HLExchange(me, key_int, ST)
    else:
        EX = SimExchange(ST)
        EX.price()

    if live and "--test" in sys.argv:
        sys.exit(0 if selftest_live() else 1)

    PASSWORD = os.environ.get("WEB_PASS", "changeme")
    load_ticks()
    load_trades()
    for name, o in ST.get("orders", {}).items():
        if o.get("oid") is not None:
            NAMES[o["oid"]] = name

    refresh_ohlc_cache(force_fetch=True)

    srv = ThreadingHTTPServer(("0.0.0.0", PORT), DashboardHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    log.info("Dashboard listening on http://0.0.0.0:%d (%s)", PORT, MODE)

    while True:
        try:
            tick()
        except Exception as e:
            log.exception("tick error: %s", e)
            with LOCK:
                VIEW["error"] = str(e)
        step_s = int(ST.get("cfg", DEFAULTS).get("step", 5))
        time.sleep(step_s - (time.time() % step_s))


if __name__ == "__main__":
    main()
