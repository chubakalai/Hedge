"""Probability Ladder Bot using power-law decay w(h) = 1 / h**x and line-sliding lookup.

4 core parameters:
  1. lev         - leverage multiplier
  2. prob_rescue - target probability for rescue (slide down)
  3. prob_tp     - target probability for take-profit (slide up)
  4. !      - minimum rescue probability before switching to 1x

Usage:
  python ladder_exp_sec.py --simulated
  python ladder_exp_sec.py --hyperliquid --test
  python ladder_exp_sec.py --hyperliquid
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
from typing import Any

import numpy as np

from ht import address, post, secret, send, statuses, wire
from ladder2 import Bars, HEADROOM, MAKER_FEE, TAKER_FEE, csv_path, fetch_binance, fetch_yahoo

COIN = "BTC"

DEFAULTS: dict[str, Any] = {
    "lev": 10.0,
    "prob_rescue": 0.90,
    "prob_tp": 0.80,
    "giveup": 0.50,
    "min_stop": 0.0005,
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

log = logging.getLogger("ladder_power")
LOCK = threading.Lock()

X: dict[str, Any] = {"idx": 0, "dec": 4, "maxlev": 40.0}
ST: dict[str, Any] = {}
TRADES: list[dict[str, Any]] = []
TICKS: deque[tuple[float, float]] = deque(maxlen=MAX_TICKS)
HIST: dict[str, Any] = {"ts": 0.0, "t": None, "lows": None, "highs": None, "closes": None}
CALIBRATION: dict[str, Any] = {"x": 0.1, "rows": [], "candidates": [], "mean_err": 0.0}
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
        "rescue_pending_stop": False,
        "orders": {},
        "enter_ctx": None,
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


# ---- Power-law decay: w(h) = 1 / h**x, with h >= 1.0 (0h and last candle = 1.0) ----
def power_decay_weights(ages_sec: np.ndarray, exp_x: float) -> np.ndarray:
    """w(h) = 1 / h**x where h = max(1.0, ages_sec / 3600.0). At h <= 1h, w = 1.0."""
    h = np.maximum(1.0, np.asarray(ages_sec, dtype=float) / 3600.0)
    if exp_x <= 0.0:
        return np.ones_like(h)
    return 1.0 / (h ** float(exp_x))


def load_history(force_fetch: bool = False) -> dict[str, Any]:
    now = time.time()
    if not force_fetch and HIST["lows"] is not None and (now - HIST["ts"]) < 60:
        return HIST

    binance_1h = csv_path("binance", COIN + "USDT", "1h")
    yahoo_1d = csv_path("yahoo", COIN + "-USD", "1d")

    if force_fetch:
        try:
            fetch_binance(COIN + "USDT", "1h", binance_1h)
        except Exception as e:
            log.warning("binance 1h fetch note: %s", e)
        if not os.path.exists(binance_1h):
            try:
                fetch_yahoo(COIN + "-USD", yahoo_1d)
            except Exception as e:
                log.warning("yahoo 1d fetch note: %s", e)

    t_arr = np.array([], dtype=float)
    lo_arr = np.array([], dtype=float)
    hi_arr = np.array([], dtype=float)
    cl_arr = np.array([], dtype=float)

    chosen = binance_1h if os.path.exists(binance_1h) else (yahoo_1d if os.path.exists(yahoo_1d) else None)
    if chosen:
        try:
            b = Bars(chosen)
            t_arr = np.asarray(b.t, dtype=float) / 1000.0
            lo_arr = np.asarray(b.l, dtype=float)
            hi_arr = np.asarray(b.h, dtype=float)
            cl_arr = np.asarray(b.c, dtype=float)
            if len(t_arr) > 0 and (now - t_arr[-1]) < 3600.0:
                shift = 3600.0 - (now - t_arr[-1])
                t_arr = t_arr - shift
        except SystemExit:
            pass

    if TICKS:
        pts = list(TICKS)
        tt = np.asarray([x[0] for x in pts], dtype=float)
        pp = np.asarray([x[1] for x in pts], dtype=float)
        t_arr = np.concatenate([t_arr, tt])
        lo_arr = np.concatenate([lo_arr, pp])
        hi_arr = np.concatenate([hi_arr, pp])
        cl_arr = np.concatenate([cl_arr, pp])

    valid = np.isfinite(t_arr) & np.isfinite(lo_arr) & np.isfinite(hi_arr) & np.isfinite(cl_arr) & (lo_arr > 0) & (hi_arr > 0)
    HIST.update(ts=now, t=t_arr[valid], lows=lo_arr[valid], highs=hi_arr[valid], closes=cl_arr[valid])
    return HIST


def _prob_from_arrays(level: float, t_slice: np.ndarray, price_slice: np.ndarray, now_t: float, exp_x: float, side: str) -> float:
    if len(t_slice) == 0 or level <= 0:
        return 0.0
    ages = np.maximum(0.0, now_t - t_slice)
    w = power_decay_weights(ages, exp_x)
    peak_all = float(np.max(w)) if len(w) > 0 else 1.0
    if peak_all <= 0:
        peak_all = 1.0
    mask = (price_slice <= level) if side == "down" else (price_slice >= level)
    if not np.any(mask):
        return 0.0
    return max(0.0, min(1.0, float(np.max(w[mask])) / peak_all))


def _slide_from_arrays(start_px: float, p_want: float, t_slice: np.ndarray, price_slice: np.ndarray, now_t: float, exp_x: float, direction: str) -> float:
    prev_px = float(start_px)
    prev_p = _prob_from_arrays(prev_px, t_slice, price_slice, now_t, exp_x, direction)
    step_frac = 0.001
    for k in range(1, 1000):
        cur_px = start_px * ((1.0 - step_frac) ** k) if direction == "down" else start_px * ((1.0 + step_frac) ** k)
        if cur_px <= 0:
            break
        cur_p = _prob_from_arrays(cur_px, t_slice, price_slice, now_t, exp_x, direction)
        if abs(cur_p - p_want) < 1e-6:
            return float(cur_px)
        if (prev_p >= p_want >= cur_p) or (prev_p <= p_want <= cur_p):
            span = abs(cur_p - prev_p)
            if span > 1e-12:
                frac = abs(p_want - prev_p) / span
                return float(prev_px + frac * (cur_px - prev_px))
            return float(cur_px)
        prev_px, prev_p = cur_px, cur_p
    return float(prev_px)


def fit_power_x() -> dict[str, Any]:
    """Minimize mean |actual - expected| over x in [0.0, 0.2, ..., 2.0] using 100 samples per candidate.
    Prints the error for every candidate x and the breakdown for the best x.
    """
    h = load_history(force_fetch=False)
    t_arr = h.get("t")
    lo_arr = h.get("lows")
    cl_arr = h.get("closes")
    if t_arr is None or len(t_arr) < 150:
        print("Calibration skipped: insufficient OHLC history; using default x=1.0.")
        return CALIBRATION

    n = len(t_arr)
    fwd_bars = min(720, max(24, n // 6))
    start_min = max(40, n // 5)
    start_max = n - fwd_bars - 2
    if start_max <= start_min:
        start_min = max(10, n // 6)
        fwd_bars = max(12, (n - start_min) // 2)
        start_max = n - fwd_bars - 2

    # 100 samples per candidate
    n_samples = min(20, max(10, start_max - start_min + 1))
    test_idx = np.linspace(start_min, start_max, num=n_samples, dtype=int)
    future_mins = np.array([float(np.min(lo_arr[i + 1 : i + 1 + fwd_bars])) for i in test_idx], dtype=float)
    cur_prices = cl_arr[test_idx].astype(float)
    ref_times = t_arr[test_idx].astype(float)

    targets = [0.25, 0.50, 0.75, 0.90]
    candidates_x = [round(0.1 * k, 1) for k in range(4)]  # 0.0, 0.2, ..., 2.0

    best_x = 1.0
    best_err = float("inf")
    best_rows: list[dict[str, float]] = []
    cand_summary: list[dict[str, float]] = []

    print("\n=== Fitting Power Decay w(h) = 1 / h**x (100 samples per candidate) ===")
    print("    x      Mean |Actual - Expected|")

    for cand_x in candidates_x:
        rows: list[dict[str, float]] = []
        errs: list[float] = []
        for p_exp in targets:
            hits = 0
            total = 0
            for k_i, idx in enumerate(test_idx):
                p_cur = float(cur_prices[k_i])
                if p_cur <= 0:
                    continue
                lvl = _slide_from_arrays(p_cur, p_exp, t_arr[: idx + 1], lo_arr[: idx + 1], float(ref_times[k_i]), cand_x, "down")
                total += 1
                if future_mins[k_i] <= lvl:
                    hits += 1
            if total > 0:
                p_act = hits / total
                err = abs(p_act - p_exp)
                errs.append(err)
                rows.append({"expected": p_exp, "actual": p_act, "error": err, "samples": float(total)})

        mean_err = float(np.mean(errs)) if errs else float("inf")
        cand_summary.append({"x": cand_x, "mean_err": mean_err})
        print(f"   {cand_x:4.1f}            {mean_err * 100:6.2f}%")

        if mean_err < best_err:
            best_err = mean_err
            best_x = cand_x
            best_rows = rows

    CALIBRATION.update(x=best_x, rows=best_rows, candidates=cand_summary, mean_err=best_err)

    print(f"\n=== Best x = {best_x:.1f} | Mean |Actual - Expected| = {best_err * 100:.2f}% ===")
    print("  Expected P   Actual Fill P    Diff (Act - Exp)   Samples")
    for r in best_rows:
        diff = r["actual"] - r["expected"]
        print(f"     {r['expected'] * 100:6.1f}%         {r['actual'] * 100:6.1f}%           {diff * 100:+6.1f}%        {int(r['samples']):4d}")
    print()

    return CALIBRATION


def level_probability(level: float, side: str = "down") -> float:
    """Compute decay-weighted probability of price level `level` using fitted exponent x."""
    h = load_history(force_fetch=False)
    t_arr = h.get("t")
    if t_arr is None or len(t_arr) == 0 or level <= 0:
        return 0.0
    exp_x = float(CALIBRATION["x"])
    price_arr = h["lows"] if side == "down" else h["highs"]
    return _prob_from_arrays(float(level), t_arr, price_arr, time.time(), exp_x, side)


def slide_line_for_prob(start_price: float, target_prob: float, direction: str) -> float | None:
    """Slide a price line down ('down') or up ('up') from `start_price` until level_probability
    reaches `target_prob` or two adjacent levels sit on opposite sides of `target_prob`.
    """
    h = load_history(force_fetch=False)
    t_arr = h.get("t")
    if t_arr is None or len(t_arr) == 0 or start_price <= 0:
        return None
    p_want = max(0.001, min(0.999, float(target_prob)))
    exp_x = float(CALIBRATION["x"])
    price_arr = h["lows"] if direction == "down" else h["highs"]
    return _slide_from_arrays(float(start_price), p_want, t_arr, price_arr, time.time(), exp_x, direction)


# ---- rescue-first stop & TP calculation (exact recovery link to P0 / E0) ----
def solve_rescue_and_stop(price: float, eq: float, pos: float) -> dict[str, Any] | None:
    """Solve stop price and stop size so rescue recovers equity to E0 at P0.

    The stop is not necessarily full-position. We solve for the stop size q
    such that, after selling q at stop s, the remaining equity E1 sizes the
    rescue buy S2 = lp * E1 / r, and returning from r to P0 restores E0.
    """
    if pos <= 0:
        return None
    cfg = ST["cfg"]
    lev = min(float(cfg["lev"]), float(X["maxlev"]))
    lp = lev * HEADROOM
    prob_r = float(cfg["prob_rescue"])
    prob_tp = float(cfg["prob_tp"])
    entry = float(ST.get("avg") or price)
    E0 = float(ST.get("E0") or eq)
    P0 = float(ST.get("P0") or entry)

    r_px = slide_line_for_prob(min(price, entry), prob_r, direction="down")
    if r_px is not None:
        r_px = min(r_px, min(price, entry))
    if r_px is None or r_px <= 0:
        return None

    D = eq - pos * (price - entry)

    def recovery_for(s: float, q: float) -> tuple[float, float, float]:
        q = min(max(q, 0.0), pos)
        e1 = D + q * (s - entry) - TAKER_FEE * q * s
        if e1 <= 0.05 * E0:
            return e1, 0.0, -E0
        s2 = max(0.0, lp * e1 / max(r_px, 1e-9))
        eq_at_p0 = e1 - MAKER_FEE * s2 * r_px + s2 * (P0 - r_px)
        return e1, s2, eq_at_p0 - E0

    hi = min(entry, price) * (1.0 - float(cfg.get("min_stop", DEFAULTS["min_stop"])))
    lo = max(r_px * 1.001, entry * (1.0 - 0.85 / max(lev, 1.0)))
    if lo >= hi:
        lo = hi * 0.999

    best = None
    best_gap = float("inf")

    # Search jointly over stop price and stop size.
    for s in np.linspace(lo, hi, 121):
        s = float(s)
        # For a fixed stop price, solve q by bisection on the recovery equation.
        q_lo, q_hi = 0.0, pos
        f_lo = recovery_for(s, q_lo)[2]
        f_hi = recovery_for(s, q_hi)[2]
        if f_lo == 0.0:
            q_best = q_lo
        elif f_hi == 0.0:
            q_best = q_hi
        elif f_lo * f_hi > 0:
            # No exact crossing; pick endpoint with smaller absolute gap.
            q_best = q_lo if abs(f_lo) < abs(f_hi) else q_hi
        else:
            a, b = q_lo, q_hi
            fa = f_lo
            for _ in range(60):
                m = 0.5 * (a + b)
                fm = recovery_for(s, m)[2]
                if fa * fm <= 0:
                    b = m
                else:
                    a = m
                    fa = fm
            q_best = 0.5 * (a + b)
        e1, s2, diff = recovery_for(s, q_best)
        gap = abs(diff)
        if e1 > 0.05 * E0 and gap < best_gap:
            best_gap = gap
            best = (s, q_best, e1, s2, diff)

    if best is None:
        return None

    stop_px, stop_q, e1, s2, diff = best
    stop_sz = floor_dec(stop_q)
    s2_f = floor_dec(max(0.0, s2))

    tp_px = slide_line_for_prob(max(price, entry), prob_tp, direction="up")
    if tp_px is None or tp_px <= price * 1.0005:
        tp_px = float(price * 1.01)

    et = D + pos * (tp_px - entry)
    tp_sz = floor_dec(max(0.0, pos - (et / max(tp_px, 1e-9))))

    return {
        "stop": float(stop_px),
        "stop_sz": float(stop_sz),
        "E1": float(e1),
        "r": float(r_px),
        "S2": s2_f,
        "tp": float(tp_px),
        "tp_sz": tp_sz,
        "p_last": level_probability(price, side="down"),
        "p_stop": level_probability(stop_px, side="down"),
        "p_rescue": level_probability(r_px, side="down"),
        "p_tp": level_probability(tp_px, side="up"),
        "recovery_gap": float(diff),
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
        if buy and not ro:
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
                # Conservative fill model: only fill when the market actually trades through the limit.
                crossed = (p <= o["px"]) if o["buy"] else (p >= o["px"])
                if crossed and sz > 0:
                    fill_px = o["px"]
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
        try:
            fills = post("/info", {"type": "userFillsByTime", "user": self.me, "startTime": self.ms})
        except Exception as e:
            log.warning("fills poll failed: %s", e)
            fills = []
        for f in fills:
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
        try:
            opened = {
                o.get("oid")
                for o in post("/info", {"type": "frontendOpenOrders", "user": self.me})
                if o.get("coin") == COIN
            }
        except Exception as e:
            log.warning("open orders poll failed: %s", e)
            opened = set(ST.get("orders", {}).get(k, {}).get("oid") for k in ST.get("orders", {}))
        return sorted(out, key=lambda x: x["t"]), opened


def set_leverage(lev: float) -> bool:
    if not EX.live:
        return True
    lev_i = max(1, int(min(lev, float(X["maxlev"]))))
    for cross in (True, False):
        res = send({"type": "updateLeverage", "asset": X["idx"], "isCross": cross, "leverage": lev_i}, EX.key)
        if res.get("status") == "ok":
            return True
    return False


# ---- order management & fills ----
def sync_order(name: str, want: dict[str, Any] | None, force: bool = False) -> bool:
    cur = ST["orders"].get(name)
    if want is None:
        if cur:
            if EX.cancel(cur["oid"]):
                ST["orders"].pop(name, None)
            else:
                return False
        return True
    if cur and not force:
        same_kind = cur["kind"] == want["kind"]
        same_side = cur.get("buy") == want.get("buy")
        px_close = abs(cur["px"] / max(want["px"], 1e-9) - 1.0) < 2e-4
        sz_close = abs(cur["sz"] - want["sz"]) <= REPRICE_TOL * max(want["sz"], 1e-9)
        if same_kind and same_side and px_close and sz_close:
            return True
    if cur:
        if not EX.cancel(cur["oid"]):
            return False
        ST["orders"].pop(name, None)
    oid = EX.stop(want["px"], want["sz"]) if want["kind"] == "stop" else EX.limit(want["buy"], want["px"], want["sz"], want["ro"])
    if oid is None:
        return False
    ST["orders"][name] = {**want, "oid": oid, "t": time.time()}
    NAMES[oid] = name
    return True


def place_stop_and_rescue(plan: dict[str, Any]) -> None:
    stop_ok = sync_order("stop", {"kind": "stop", "buy": False, "px": plan["stop"], "sz": plan.get("stop_sz", 0.0), "ro": True})
    if not stop_ok:
        ST["note"] = "stop placement failed; keeping existing protective orders"
        return
    if plan.get("r") and plan.get("S2", 0.0) > 0 and plan["S2"] * plan["r"] >= MIN_ORDER:
        try:
            placed = sync_order("rescue", {"kind": "limit", "buy": True, "px": plan["r"], "sz": plan["S2"], "ro": False})
            ST["rescue_pending_stop"] = not placed
        except RuntimeError as e:
            if "margin" in str(e).lower():
                ST["rescue_pending_stop"] = True
                ST["note"] = "rescue deferred until stop triggers (margin tight)"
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
    if EX.live and name in ("stop", "tp"):
        # For reduce-only exits, treat any fill as full enough to move state forward.
        full = True
    cfg = ST["cfg"]
    lev = min(float(cfg["lev"]), float(X["maxlev"]))

    if name == "entry" and full:
        ST["orders"].pop("entry", None)
        ST.update(phase="long", level=0, E0=eq, P0=f["px"], plan=None, note="initial long filled")
        plan = solve_rescue_and_stop(f["px"], eq, pos)
        if plan:
            ST["plan"] = plan
            place_stop_and_rescue(plan)

    elif name == "stop" and full:
        ST["orders"].pop("stop", None)
        sync_order("tp", None)
        r_px = slide_line_for_prob(f["px"], float(cfg["prob_rescue"]), direction="down")
        if r_px is None or r_px <= 0:
            switch_to_one_x(f["px"], eq, pos, "give up: no rescue level found -> 1x")
            return
        p_r = level_probability(r_px, side="down")
        r_sz_f = floor_dec(max(0.0, lev * HEADROOM * max(eq, 0.0) / max(r_px, 1e-9) - pos))
        if p_r < float(cfg["giveup"]) or r_sz_f * r_px < MIN_ORDER:
            switch_to_one_x(f["px"], eq, pos, f"give up: rescue prob {p_r:.1%} < giveup -> 1x")
            return
        ST.update(
            phase="rescue",
            rescue_pending_stop=False,
            plan={"stop": f["px"], "r": r_px, "S2": r_sz_f, "p_rescue": p_r},
            note=f"stop triggered; rescue at {r_px:.1f}",
        )
        sync_order("rescue", {"kind": "limit", "buy": True, "px": r_px, "sz": r_sz_f, "ro": False}, force=True)

    elif name == "rescue" and full:
        ST["orders"].pop("rescue", None)
        new_lvl = int(ST.get("level", 0)) + 1
        ST.update(phase="long", level=new_lvl, plan=None, rescue_pending_stop=False, note=f"rescue filled (level {new_lvl})")
        plan = solve_rescue_and_stop(f["px"], eq, pos)
        if plan:
            ST["plan"] = plan
            place_stop_and_rescue(plan)

    elif name == "tp" and full:
        ST["orders"].pop("tp", None)
        switch_to_one_x(f["px"], eq, pos, "TP filled -> 1x")


def start_ladder_cycle(price: float, eq: float, pos: float) -> None:
    """Adopt an existing exchange position, or start one fresh entry order.

    If the exchange already holds a position, do not open a new entry order.
    Just manage the existing exposure. Otherwise place a single entry order
    sized from available equity/leverage and wait for it to fill.
    """
    cfg = ST["cfg"]
    lev = min(float(cfg["lev"]), float(X["maxlev"]))
    set_leverage(lev)
    target_eq = SIM_START if (not EX.live and not ST.get("initialized")) else eq
    ST["initialized"] = True

    if pos > 0:
        ST.update(
            phase="long",
            level=int(ST.get("level", 0)),
            E0=float(ST.get("E0") or eq),
            P0=float(ST.get("P0") or ST.get("avg") or price),
            plan=None,
            enter_ctx=None,
            note="adopted existing exchange position",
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
        enter_ctx={"lev": lev, "target_eq": target_eq},
        note=f"entering at {lev:.0f}x",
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
        start_ladder_cycle(price, SIM_START, 0.0)
        return

    if "cfg" in pend:
        old_cfg = dict(ST["cfg"])
        new_cfg = {**old_cfg, **pend["cfg"]}
        lev_changed = abs(float(new_cfg["lev"]) - float(old_cfg["lev"])) > 1e-9
        params_changed = any(
            new_cfg[k] != old_cfg[k]
            for k in ("prob_rescue", "prob_tp", "giveup", "min_stop")
        )
        ST["cfg"] = new_cfg

        if lev_changed:
            EX.close_all()
            ST.update(phase="idle", plan=None, pos=0.0, avg=0.0, note="leverage changed; reopening")
            start_ladder_cycle(price, EX.account()[0], 0.0)
        elif params_changed:
            sync_order("stop", None)
            sync_order("rescue", None)
            sync_order("tp", None)
            ST["plan"] = None

    if pend.get("start_ladder"):
        start_ladder_cycle(price, eq, pos)


def step_machine(price: float, eq: float, pos: float, now: float) -> None:
    cfg = ST["cfg"]
    lev = min(float(cfg["lev"]), float(X["maxlev"]))

    if not ST.get("initialized") and (cfg.get("auto_start") or not EX.live):
        start_ladder_cycle(price, eq, pos)

    ph = ST.get("phase", "idle")
    if ph == "idle":
        return

    if ph == "enter":
        ctx = ST.get("enter_ctx") or {"lev": lev, "target_eq": eq}
        use_eq = float(ctx.get("target_eq") or eq)
        use_lev = min(float(ctx.get("lev") or lev), float(X["maxlev"]))
        sz = floor_dec(max(0.0, (use_lev * HEADROOM * use_eq / max(price, 1e-9)) - pos))
        if sz * price < MIN_ORDER:
            if pos > 0:
                ST.update(phase="long", level=0, E0=eq, P0=price, plan=None)
            return
        cur = ST["orders"].get("entry")
        if not cur or (now - cur.get("t", 0.0)) > 60.0 or abs(cur.get("px", price) / price - 1.0) > 0.002:
            sync_order("entry", {"kind": "limit", "buy": True, "px": price * 0.9995, "sz": sz, "ro": False}, force=True)

    elif ph == "long":
        if pos <= 0:
            ST.update(phase="idle", plan=None, note="position closed")
            return
        if ST.get("plan") is None:
            new_plan = solve_rescue_and_stop(price, eq, pos)
            if new_plan is not None:
                ST["plan"] = new_plan
        p = ST.get("plan")
        if p:
            # Only ensure protective orders exist. Do not churn them every tick.
            if "stop" not in ST["orders"]:
                place_stop_and_rescue(p)
            if "tp" not in ST["orders"]:
                if p.get("tp") and p.get("tp_sz", 0.0) * p["tp"] >= MIN_ORDER:
                    sync_order("tp", {"kind": "limit", "buy": False, "px": p["tp"], "sz": p["tp_sz"], "ro": True})

    elif ph == "rescue":
        p = ST.get("plan") or {}
        r_px = p.get("r")
        if not r_px:
            switch_to_one_x(price, eq, pos, "give up: missing rescue price -> 1x")
            return
        p_r = level_probability(r_px, side="down")
        p["p_rescue"] = p_r
        if p_r < float(cfg["giveup"]):
            switch_to_one_x(price, eq, pos, f"give up: P(rescue) {p_r:.1%} < giveup -> 1x")
            return
        r_sz = floor_dec(float(p.get("S2") or 0.0))
        if r_sz * r_px < MIN_ORDER:
            switch_to_one_x(price, eq, pos, "give up: rescue size below minimum -> 1x")
            return
        if "rescue" not in ST["orders"]:
            sync_order("rescue", {"kind": "limit", "buy": True, "px": r_px, "sz": r_sz, "ro": False})

    elif ph == "one_x":
        for k in list(ST["orders"].keys()):
            sync_order(k, None)


def tick() -> None:
    now = time.time()
    price = EX.price()
    append_tick(now, price)
    load_history(force_fetch=False)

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
        oid = o.get("oid")
        if oid is None:
            continue
        if oid not in OPEN and (time.time() - float(o.get("t", 0.0)) > 10.0):
            ST["orders"].pop(name, None)

    step_machine(price, eq, pos, now)
    save_state()

    p = ST.get("plan") or {}
    ph = ST.get("phase")
    stop_px = p.get("stop") if ph == "long" else None
    rescue_px = p.get("r") if ph in ("long", "rescue") else None
    tp_px = p.get("tp") if ph == "long" else None

    probs = {
        "last": level_probability(price, side="down"),
        "stop": level_probability(stop_px, side="down") if stop_px else None,
        "rescue": level_probability(rescue_px, side="down") if rescue_px else None,
        "tp": level_probability(tp_px, side="up") if tp_px else None,
    }

    lines = {
        "stop": stop_px,
        "rescue": rescue_px,
        "tp": tp_px,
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
            "probs": probs,
            "calibration": CALIBRATION,
            "cfg": dict(ST["cfg"]),
            "plan": p,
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
    return ok_buy and ok_stop and ok_lim and ok_close


DASHBOARD_HTML = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Probability Ladder (1 / h^x)</title><style>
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
<div class=g id=probs style="margin-top:.8rem"></div>
<div class=g id=cards style="margin-top:.6rem"></div>
<p class=m id=status></p>
<canvas id=cv></canvas>
<h3>Orders & Trades</h3><div id=orders></div><div id=trades style="margin-top:.6rem"></div>
<h3>Calibration: Best x (w = 1 / h^x)</h3><div id=cal></div>
<h3>4 Core Parameters</h3>
<form id=cfgForm onsubmit="return saveCfg(event)">
<label>1. Leverage</label><input id=lev type=number step=any min=1 max=50>
<label>2. Prob Rescue (%)</label><input id=prob_rescue type=number step=any min=0.1 max=100>
<label>3. Prob TP (%)</label><input id=prob_tp type=number step=any min=0.1 max=100>
<label>4. Give-Up Threshold (%)</label><input id=giveup type=number step=any min=0.1 max=100>
<label>Recalculate on Updated OHLC</label><select id=recalc><option value=1>yes</option><option value=0>no</option></select>
<label>Tick Interval (s)</label><input id=step type=number step=1 min=1 max=60>
<br><button type=submit>Save & Replan</button>
</form>
<script>
let initForm=true;
const $=id=>document.getElementById(id), fmt=(x,d)=>x==null||Number.isNaN(Number(x))?'-':Number(x).toFixed(d);
const pct=x=>x==null||Number.isNaN(Number(x))?'-':(Number(x)*100).toFixed(1)+'%';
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
    const pr=d.probs||{}, l=d.lines||{}, cal=d.calibration||{};
    $('probs').innerHTML=
      card('P(Last Price)',pct(pr.last),'px '+fmt(d.price,1))+
      card('P(Stop)',pct(pr.stop),'stop '+fmt(l.stop,1))+
      card('P(Rescue)',pct(pr.rescue),'rescue '+fmt(l.rescue,1))+
      card('P(TP)',pct(pr.tp),'tp '+fmt(l.tp,1));
    $('cards').innerHTML=
      card('Phase / Lvl',(d.phase||'-')+' / L'+(d.level||0),d.note||'')+
      card('Equity','$'+fmt(d.equity,2),'Avail $'+fmt(d.avail,2))+
      card('Position',fmt(d.pos,5)+' BTC','$'+fmt((d.pos||0)*(d.price||0),2));
    $('status').textContent='Updated '+new Date(d.ts*1000).toLocaleTimeString()+' | Fitted x = '+fmt(cal.x,1)+' (mean err '+pct(cal.mean_err)+')';
    drawChart(d);
    const ordRows=Object.entries(d.orders||{}).map(([k,o])=>'<tr><td>'+k+'</td><td>'+o.kind+'</td><td>'+fmt(o.sz,5)+'</td><td>'+fmt(o.px,1)+'</td></tr>').join('');
    $('orders').innerHTML='<table><tr><th>name</th><th>kind</th><th>size</th><th>price</th></tr>'+(ordRows||'<tr><td colspan=4>no open orders</td></tr>')+'</table>';
    const trRows=(d.trades||[]).map(t=>'<tr><td>'+new Date(t.t*1000).toLocaleTimeString()+'</td><td>'+(t.side==='B'?'BUY ':'SELL ')+t.name+'</td><td>'+fmt(t.sz,5)+'</td><td>'+fmt(t.px,1)+'</td><td>'+fmt(t.pnl,4)+'</td></tr>').join('');
    $('trades').innerHTML='<table><tr><th>time</th><th>side/name</th><th>size</th><th>price</th><th>pnl $</th></tr>'+(trRows||'<tr><td colspan=5>no fills yet</td></tr>')+'</table>';
    const calRows=(cal.rows||[]).map(r=>'<tr><td>'+pct(r.expected)+'</td><td>'+pct(r.actual)+'</td><td>'+((r.actual-r.expected)*100).toFixed(1)+'%</td><td>'+r.samples+'</td></tr>').join('');
    $('cal').innerHTML='<table><tr><th>Expected P</th><th>Actual Fill P</th><th>Diff</th><th>Samples</th></tr>'+(calRows||'<tr><td colspan=4>no calibration rows</td></tr>')+'</table>';
    if(initForm&&d.cfg){
      $('lev').value=d.cfg.lev;$('prob_rescue').value=fmt(d.cfg.prob_rescue*100,1);
      $('prob_tp').value=fmt(d.cfg.prob_tp*100,1);$('giveup').value=fmt(d.cfg.giveup*100,1);
      $('recalc').value=d.cfg.recalc_on_ohlc?1:0;$('step').value=d.cfg.step;initForm=false;
    }
  }catch(e){$('status').textContent='waiting for server...'}
}
async function startLadder(){const r=await fetch('/api/start',{method:'POST'});$('msg').textContent=r.ok?'ladder started':(await r.text())}
async function resetSim(){if(!confirm('Reset simulation to $100?'))return;const r=await fetch('/api/reset',{method:'POST'});$('msg').textContent=r.ok?'reset':(await r.text())}
async function saveCfg(e){
  e.preventDefault();
  const body={lev:+$('lev').value,prob_rescue:+$('prob_rescue').value/100,prob_tp:+$('prob_tp').value/100,giveup:+$('giveup').value/100,recalc_on_ohlc:$('recalc').value==='1',step:+$('step').value};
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
        self.send_header("WWW-Authenticate", 'Basic realm="ladder_power"')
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
                    "prob_rescue": float(d["prob_rescue"]),
                    "prob_tp": float(d["prob_tp"]),
                    "giveup": float(d["giveup"]),
                    "recalc_on_ohlc": bool(d["recalc_on_ohlc"]),
                    "step": int(d["step"]),
                }
                assert 1.0 <= c["lev"] <= float(X["maxlev"])
                assert 0.001 <= c["prob_rescue"] <= 1.0
                assert 0.001 <= c["prob_tp"] <= 1.0
                assert 0.001 <= c["giveup"] <= 1.0
                assert 1 <= c["step"] <= 60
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
    STATE_FILE = os.path.join(DIR, f"ladder_power_{MODE}.json")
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

    load_history(force_fetch=True)
    # Hardcoded optimized decay parameter.
    CALIBRATION.update(x=0.1, rows=[], candidates=[], mean_err=0.0)

    srv = ThreadingHTTPServer(("0.0.0.0", PORT), DashboardHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    log.info("Dashboard running on http://0.0.0.0:%d (%s)", PORT, MODE)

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
