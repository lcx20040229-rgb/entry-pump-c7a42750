"""Breadth-first flow rotator for a six-hour pump.fun paper replay.

Design notes from earlier replay windows: after roughly 1.25% fees on each
side plus a two-slot fill delay, chasing a coin that has already popped is
negative expectancy, and a handful of hand-picked momentum trades is too
concentrated for a short final window.  The pocket that kept paying was a
liquid bonding curve where recent flow is overwhelmingly buys and price is
climbing moderately -- not vertical, not flat.  This bot trades that pocket
at the curve's 1%-of-real-reserve cap, exits fast when flow reverses or the
trade stalls, and lets a trailing stop keep the occasional runner.

Because the guardrail needs round trips on at least twenty coins inside six
hours, a second sleeve places tiny probe round trips whenever the entry
pace falls behind schedule.  Probes use the best liquid flow available and
are sized just above the 0.01 SOL round-trip minimum, so their drag is
bounded while the guardrail stays satisfied even in a quiet window.

Everything is a pure function of the hello/batch stream: no clock, no
network, no files, no unseeded randomness, sorted iteration everywhere a
choice is made.  Two runs therefore emit byte-identical action logs.

Tuning note: tightening the flow share to 0.72 with a 0.35 momentum cap,
and separately raising size to 0.75 SOL with a 450-slot entry gap, both
scored below this configuration on the dev window, so the looser, smaller,
slower settings above are the ones that ship.
"""

import os
import sys
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bot  # noqa: E402

SOL = 1_000_000_000

# --- main sleeve: liquid curves with one-sided buy flow -------------------
MAIN_REAL_LO = 5 * SOL          # below this the curve is too thin to exit
MAIN_REAL_HI = 92 * SOL         # near completion the upside is mostly gone
MAIN_BUY_FLOW = 5.0             # decayed buy volume, in SOL
MAIN_SHARE = 0.70               # decayed buy share of recent flow
MAIN_MOM_LO = 0.02              # price change over roughly 300 slots
MAIN_MOM_HI = 0.40
MAIN_SIZE = 0.60 * SOL          # usually clipped by the 1% reserve cap
MAIN_STOP = 0.90                # sell-quote value / cost hard stop
MAIN_TAKE = 1.60
MAIN_TRAIL_ARM = 1.30
MAIN_TRAIL_KEEP = 0.85
MAIN_STALL_SLOTS = 600
MAIN_STALL_GAIN = 1.03
MAIN_MAX_HOLD = 6000
FLOW_REVERSAL_SHARE = 0.32

# --- probe sleeve: guardrail pace insurance -------------------------------
PROBE_REAL_LO = 3 * SOL
PROBE_BUY_FLOW = 2.0
PROBE_SHARE = 0.58
PROBE_MOM_LO = -0.05
PROBE_MOM_HI = 0.40
PROBE_SIZE = 0.025 * SOL
PROBE_STOP = 0.92
PROBE_TAKE = 1.18
PROBE_STALL_SLOTS = 500
PROBE_STALL_GAIN = 1.02
PROBE_MAX_HOLD = 2500
PACE_SLOTS_PER_ENTRY = 4200     # 6h is ~54k slots; pace targets ~25 entries

ENTRY_GAP = 600                 # minimum slots between main entries
PROBE_GAP = 500
COOLDOWN_SLOTS = 10000          # never re-enter a mint we just sold
MAX_ENTRIES_PER_MINT = 1
FLOW_HALF_LIFE = 300.0
HIST_STEP = 40
HIST_KEEP = 900


class MintState:
    __slots__ = ("price", "hist", "buy_flow", "sell_flow", "flow_slot",
                 "last_slot", "entries", "cooldown_until")

    def __init__(self):
        self.price = 0.0
        self.hist = deque()
        self.buy_flow = 0.0
        self.sell_flow = 0.0
        self.flow_slot = 0
        self.last_slot = 0
        self.entries = 0
        self.cooldown_until = 0


class Holding:
    __slots__ = ("entry_slot", "peak_ratio", "sleeve")

    def __init__(self, slot, sleeve):
        self.entry_slot = slot
        self.peak_ratio = 1.0
        self.sleeve = sleeve


class Rotator:
    def __init__(self):
        self.mints = {}
        self.holdings = {}
        self.pending_sleeve = {}
        self.peak_equity = 10 * SOL
        self.start_slot = None
        self.last_entry_slot = -10 ** 9
        self.last_probe_slot = -10 ** 9
        self.total_entries = 0

    # -- market state -------------------------------------------------------
    def _mint(self, mint):
        state = self.mints.get(mint)
        if state is None:
            state = MintState()
            self.mints[mint] = state
        return state

    def _decay(self, state, slot):
        dt = slot - state.flow_slot
        if dt > 0:
            factor = 0.5 ** (dt / FLOW_HALF_LIFE)
            state.buy_flow *= factor
            state.sell_flow *= factor
            state.flow_slot = slot

    def _ingest(self, batch):
        slot = batch["slot"]
        for event in batch["events"]:
            if event["event"] != "TradeEvent":
                continue
            state = self._mint(event["mint"])
            vtok = int(event["virtual_token_reserves"])
            vsol = int(event["virtual_sol_reserves"])
            if vtok > 0:
                state.price = vsol / vtok
            eslot = event["slot"]
            self._decay(state, eslot)
            amount = int(event["sol_amount"]) / SOL
            if event["is_buy"]:
                state.buy_flow += amount
            else:
                state.sell_flow += amount
            state.last_slot = eslot
            if not state.hist or eslot - state.hist[-1][0] >= HIST_STEP:
                state.hist.append((eslot, state.price))
                while len(state.hist) > 2 and state.hist[1][0] <= slot - HIST_KEEP:
                    state.hist.popleft()
        for fill in batch["fills"]:
            if fill["status"] == "filled" and fill["side"] == "sell":
                state = self.mints.get(fill["mint"])
                if state is not None:
                    state.cooldown_until = slot + COOLDOWN_SLOTS

    def _momentum(self, state, slot, lookback=300):
        if not state.hist or state.price <= 0:
            return 0.0
        target = slot - lookback
        ref = None
        for hist_slot, hist_price in state.hist:
            if hist_slot <= target:
                ref = hist_price
            else:
                break
        if ref is None or ref <= 0:
            return 0.0
        return state.price / ref - 1.0

    def _flow_share(self, state, slot):
        self._decay(state, slot)
        total = state.buy_flow + state.sell_flow
        if total <= 0:
            return 0.5, 0.0
        return state.buy_flow / total, total

    def _mark_ratio(self, state, mint):
        """Sell-quote value of the holding divided by what it cost."""
        hold = state.positions.get(mint)
        curve = state.curves.get(mint)
        if hold is None or curve is None or hold.cost_lamports <= 0:
            return 1.0
        vtok = curve.virtual_token_reserves
        vsol = curve.virtual_quote_reserves
        if vtok <= 0 or vsol <= 0:
            return 1.0
        gross = vsol - (vtok * vsol) // (vtok + hold.token_amount)
        net = gross * 9875 // 10000     # sell-side protocol + creator fees
        return net / hold.cost_lamports

    # -- decision -----------------------------------------------------------
    def on_batch(self, state, batch):
        slot = batch["slot"]
        if self.start_slot is None:
            self.start_slot = slot
        self._ingest(batch)
        orders = []

        pending_mints = {p.order["mint"] for p in state.pending.values()}
        for mint in list(self.holdings):
            if mint not in state.positions and mint not in pending_mints:
                del self.holdings[mint]
        for mint in state.positions:
            if mint not in self.holdings:
                self.holdings[mint] = Holding(
                    slot, self.pending_sleeve.pop(mint, "main"))

        equity = state.cash + sum(
            int(hold.cost_lamports * self._mark_ratio(state, mint))
            for mint, hold in state.positions.items())
        self.peak_equity = max(self.peak_equity, equity)
        drawdown = 1.0 - equity / self.peak_equity
        if drawdown < 0.10:
            size_scale = 1.0
        elif drawdown < 0.20:
            size_scale = 0.6
        else:
            size_scale = 0.35

        # Exits first, so freed slots can rotate in the same batch.
        for mint, hold in list(state.positions.items()):
            if mint in pending_mints:
                continue
            holding = self.holdings[mint]
            ratio = self._mark_ratio(state, mint)
            holding.peak_ratio = max(holding.peak_ratio, ratio)
            held = slot - holding.entry_slot
            if holding.sleeve == "probe":
                sell = (ratio <= PROBE_STOP or ratio >= PROBE_TAKE
                        or (held >= PROBE_STALL_SLOTS and ratio < PROBE_STALL_GAIN)
                        or held >= PROBE_MAX_HOLD)
            else:
                mint_state = self.mints.get(mint)
                if mint_state is not None:
                    share, total = self._flow_share(mint_state, slot)
                else:
                    share, total = 0.5, 0.0
                sell = (ratio <= MAIN_STOP or ratio >= MAIN_TAKE
                        or (holding.peak_ratio >= MAIN_TRAIL_ARM
                            and ratio <= holding.peak_ratio * MAIN_TRAIL_KEEP)
                        or (held >= MAIN_STALL_SLOTS and ratio < MAIN_STALL_GAIN)
                        or held >= MAIN_MAX_HOLD
                        or (held >= 400 and total > 1.0
                            and share <= FLOW_REVERSAL_SHARE and ratio < 1.08))
            if sell:
                orders.append({"side": "sell", "mint": mint,
                               "token_amount": hold.token_amount,
                               "max_slippage_bps": 3000})

        free_slots = 5 - state.committed_position_count()
        cash = state.free_cash_lamports()
        if free_slots <= 0 or cash <= 60_000_000:
            return orders

        behind_pace = (self.total_entries
                       < (slot - self.start_slot) // PACE_SLOTS_PER_ENTRY)
        main_candidates = []
        probe_candidates = []
        for mint, curve in state.curves.items():
            if mint in state.positions or mint in pending_mints or curve.complete:
                continue
            mint_state = self.mints.get(mint)
            if mint_state is None or slot - mint_state.last_slot > 300:
                continue
            if slot < mint_state.cooldown_until:
                continue
            if mint_state.entries >= MAX_ENTRIES_PER_MINT:
                continue
            real = curve.real_quote_reserves
            share, _total = self._flow_share(mint_state, slot)
            if (MAIN_REAL_LO <= real <= MAIN_REAL_HI
                    and mint_state.buy_flow >= MAIN_BUY_FLOW
                    and share >= MAIN_SHARE):
                mom = self._momentum(mint_state, slot)
                if MAIN_MOM_LO <= mom <= MAIN_MOM_HI:
                    score = (share + min(mint_state.buy_flow, 15.0) / 30.0
                             + min(real / SOL, 60.0) / 120.0)
                    main_candidates.append((score, mint))
                    continue
            if (behind_pace and real >= PROBE_REAL_LO
                    and mint_state.buy_flow >= PROBE_BUY_FLOW
                    and share >= PROBE_SHARE):
                mom = self._momentum(mint_state, slot)
                if PROBE_MOM_LO <= mom <= PROBE_MOM_HI:
                    probe_candidates.append(
                        (share + min(mint_state.buy_flow, 10.0) / 20.0, mint))
        main_candidates.sort(key=lambda item: (-item[0], item[1]))
        probe_candidates.sort(key=lambda item: (-item[0], item[1]))

        if slot - self.last_entry_slot >= ENTRY_GAP:
            for _score, mint in main_candidates:
                if free_slots <= 0 or len(orders) >= 14 or cash <= 60_000_000:
                    break
                size = int(min(MAIN_SIZE * size_scale,
                               state.max_buy_lamports(mint) * 0.95,
                               cash * 0.22))
                if size < 40_000_000:
                    continue
                orders.append({"side": "buy", "mint": mint,
                               "quote_lamports": size,
                               "max_slippage_bps": 1500})
                self.mints[mint].entries += 1
                self.pending_sleeve[mint] = "main"
                self.last_entry_slot = slot
                self.total_entries += 1
                cash -= size
                free_slots -= 1
                break   # one fresh main entry per gap: selectivity over churn

        only_sells = all(order["side"] == "sell" for order in orders)
        if (only_sells and free_slots >= 3
                and slot - self.last_probe_slot >= PROBE_GAP):
            for _score, mint in probe_candidates:
                if free_slots <= 0 or len(orders) >= 14:
                    break
                size = int(min(PROBE_SIZE,
                               state.max_buy_lamports(mint) * 0.95))
                if size < 20_000_000:
                    continue
                orders.append({"side": "buy", "mint": mint,
                               "quote_lamports": size,
                               "max_slippage_bps": 1500})
                self.mints[mint].entries += 1
                self.pending_sleeve[mint] = "probe"
                self.last_probe_slot = slot
                self.total_entries += 1
                free_slots -= 1
                break
        return orders


if __name__ == "__main__":
    _bot = Rotator()
    makefun_bot.run(_bot.on_batch)
