#!/usr/bin/env python3
"""Solana 1H cross-sectional momentum with a cash filter (bars-replay/v1).

Fresh single-file bot, standard library only, fully deterministic: no clock,
no environment, no randomness, sorted iteration everywhere.

Idea
----
The scored window is only 72 hourly bars with no warm-up, so the bot cannot
wait a day for history the way a 24h-lookback baseline does.  It builds a
short multi-horizon momentum score from the closes it has seen so far
(3h/6h/12h returns, using whatever history exists), ranks the 7-asset
universe, and holds at most the top 3 names whose score clears a small
positive hurdle and are not in a 12h downtrend (12h return above -1%: a
short bounce inside a falling trend is not bought).  Everything else stays
in cash: in a falling tape the bot
holds 0-2 names (25% weight cap each) instead of riding the whole universe
down like buy-and-hold, and in a rising tape it concentrates in the leaders
instead of diluting across all 7.  Rebalances every 6 bars; a held name that
falls 7% from its entry close is cut immediately (drawdown guard).

Wire protocol: JSON lines on stdin (hello / batch / done), exactly one reply
line per batch on stdout echoing its seq.  Orders decided on bar k fill at
bar k+1's open, and a sell's proceeds never fund a buy in the same reply, so
rotation buys are sent on the bar after the sells.
"""

import json
import sys

TOP_N = 3
REBALANCE_EVERY = 6
MIN_HISTORY = 6          # closes needed before the first decision
SCORE_HURDLE = 0.002     # blended momentum must beat +0.2% to hold a name
TREND_FLOOR = -0.01      # 12h return must stay above -1% (no falling knives)
STOP_LOSS = 0.07         # cut a position 7% below its entry close
TARGET_WEIGHT_BPS = 2400  # under the 2500 bps cap, room for price drift
MAX_SLIPPAGE_BPS = 300


class Bot:
    def __init__(self, hello):
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.caps = hello["caps"]
        self.fees = hello["fees"]
        self.warmup = int(hello.get("warmup_bars", 0))
        self.closes = {s: [] for s in self.symbols}   # latest close per batch
        self.entry_close = {}                          # symbol -> close at buy decision
        self.next_rebalance = None
        self.pending_buys = None                       # target list awaiting sell proceeds
        self.order_seq = 0

    # -- scoring ---------------------------------------------------------
    def _ret(self, symbol, lookback):
        hist = self.closes[symbol]
        if len(hist) < 2 or hist[-1] is None:
            return None
        back = min(lookback, len(hist) - 1)
        then = hist[-1 - back]
        if then is None or then <= 0:
            return None
        return hist[-1] / then - 1.0

    def score(self, symbol):
        parts = []
        for lookback, weight in ((3, 0.5), (6, 0.3), (12, 0.2)):
            r = self._ret(symbol, lookback)
            if r is not None:
                parts.append((r, weight))
        if not parts:
            return None
        total_w = sum(w for _, w in parts)
        return sum(r * w for r, w in parts) / total_w

    def ranked(self):
        scored = []
        for symbol in self.symbols:
            s = self.score(symbol)
            if s is not None:
                scored.append((symbol, s))
        # Best first; symbol name breaks ties so runs are byte-identical.
        scored.sort(key=lambda kv: (-kv[1], kv[0]))
        return scored

    def target(self):
        slots = min(TOP_N, self.caps["max_open_positions"],
                    self.caps["max_orders_per_bar"])
        # Scan the whole ranking: a top name failing the trend filter does
        # not block a lower-ranked name that passes both filters.
        want = []
        for symbol, sc in self.ranked():
            if sc <= SCORE_HURDLE:
                break
            trend = self._ret(symbol, 12)
            if trend is not None and trend <= TREND_FLOOR:
                continue
            want.append(symbol)
            if len(want) >= slots:
                break
        return want

    # -- orders ----------------------------------------------------------
    def _cid(self):
        self.order_seq += 1
        return "o%d" % self.order_seq

    def buys(self, state, want):
        room = min(TOP_N, self.caps["max_open_positions"]) - len(state["positions"])
        coming = [s for s in want
                  if s not in state["positions"] and self.closes[s][-1] is not None]
        coming = coming[:max(room, 0)]
        if not coming or state["cash"] <= 0:
            return []
        by_weight = TARGET_WEIGHT_BPS * state["equity"] // 10000
        slice_ = min(state["cash"] // len(coming), by_weight)
        if slice_ < int(self.fees["min_notional_quote_units"]):
            return []
        orders = []
        for symbol in coming:
            self.entry_close[symbol] = self.closes[symbol][-1]
            orders.append({"side": "buy", "client_id": self._cid(),
                           "symbol": symbol,
                           "notional_quote_units": str(slice_),
                           "max_slippage_bps": MAX_SLIPPAGE_BPS})
        return orders

    def sells(self, state, symbols):
        orders = []
        for symbol in symbols:
            held = state["positions"].get(symbol)
            if held:
                orders.append({"side": "sell", "client_id": self._cid(),
                               "symbol": symbol, "qty": str(held),
                               "max_slippage_bps": MAX_SLIPPAGE_BPS})
                self.entry_close.pop(symbol, None)
        return orders

    # -- per-batch decision ----------------------------------------------
    def on_batch(self, batch, state):
        latest = {b["symbol"]: int(b["c"]) for b in batch["bars"]}
        for symbol in self.symbols:
            prev = self.closes[symbol][-1] if self.closes[symbol] else None
            self.closes[symbol].append(latest.get(symbol, prev))
        seq = batch["seq"]
        if seq < self.warmup:
            return []
        if self.next_rebalance is None:
            self.next_rebalance = max(self.warmup, MIN_HISTORY - 1)

        # Rotation buys queued last bar: sell proceeds are in cash now.
        if self.pending_buys is not None:
            want, self.pending_buys = self.pending_buys, None
            return self.buys(state, want)

        # Drawdown guard between rebalances.
        stopped = []
        for symbol in sorted(state["positions"]):
            entry = self.entry_close.get(symbol)
            now = self.closes[symbol][-1]
            if entry and now is not None and now <= entry * (1.0 - STOP_LOSS):
                stopped.append(symbol)
        if stopped:
            return self.sells(state, stopped)

        if seq < self.next_rebalance:
            return []
        self.next_rebalance = seq + REBALANCE_EVERY
        want = self.target()
        leaving = sorted(s for s in state["positions"] if s not in want)
        if leaving:
            self.pending_buys = want
            return self.sells(state, leaving)
        return self.buys(state, want)


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            account = msg["account"]
            state = {
                "cash": int(account["cash_quote_units"]),
                "equity": int(account["equity_quote_units"]),
                "positions": {p["symbol"]: int(p["qty"])
                              for p in account["positions"]},
            }
            orders = bot.on_batch(msg, state)
            reply = {"type": "reply", "seq": msg["seq"], "orders": orders}
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
