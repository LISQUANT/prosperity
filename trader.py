from datamodel import Order, OrderDepth, TradingState
from typing import Any, Dict, List, Optional, Tuple
import json
import math


class Trader:
    PPR = "INTARIAN_PEPPER_ROOT"
    ACO = "ASH_COATED_OSMIUM"

    POSITION_LIMITS: Dict[str, int] = {
        PPR: 80,
        ACO: 80,
    }

    def run(self, state: TradingState):
        model = self._load_state(state.traderData, state.timestamp)
        result: Dict[str, List[Order]] = {}

        for product in state.order_depths:
            if product == self.PPR:
                result[product] = self._trade_ppr(state, model)
            elif product == self.ACO:
                result[product] = self._trade_aco(state, model)
            else:
                result[product] = []

        model["last_timestamp"] = state.timestamp
        trader_data = json.dumps(model, separators=(",", ":"))
        conversions = 0
        return result, conversions, trader_data

    def _trade_ppr(self, state: TradingState, model: Dict[str, Any]) -> List[Order]:
        product = self.PPR
        position = state.position.get(product, 0)
        order_depth = state.order_depths[product]
        book = self._book_state(order_depth)
        timestamp = state.timestamp
        limit = self.POSITION_LIMITS[product]

        observed_mid = book["mid"]
        anchor = model.get("ppr_anchor")
        if observed_mid is not None:
            # Pepper Root behaves like anchor + timestamp / 1000 with tight residual noise.
            observed_anchor = observed_mid - (timestamp / 1000.0)
            if anchor is None or abs(observed_anchor - anchor) > 100.0:
                anchor = observed_anchor
            else:
                anchor += 0.12 * self._clamp(observed_anchor - anchor, -5.0, 5.0)
            model["ppr_last_mid"] = observed_mid
        elif anchor is None:
            last_mid = model.get("ppr_last_mid")
            anchor = (last_mid - (timestamp / 1000.0)) if last_mid is not None else 10000.0

        model["ppr_anchor"] = anchor

        fair = anchor + (timestamp / 1000.0)
        residual = (observed_mid - fair) if observed_mid is not None else 0.0

        # Pepper Root has a deterministic upward carry, so staying short is expensive.
        trend_carry = 1.5
        target_position = self._clamp_int(int(round(12.0 - 10.0 * residual)), -8, 55)
        inventory_gap = position - target_position
        reservation = fair + trend_carry - 0.11 * inventory_gap

        orders: List[Order] = []
        buy_used = 0
        sell_used = 0

        for ask_price, ask_volume in book["asks"]:
            edge = reservation - ask_price
            if edge < 2.0:
                break
            clip = 45 if edge >= 4.0 else 24
            qty = min(ask_volume, self._remaining_buy(limit, position, buy_used), clip)
            buy_used = self._add_buy(orders, product, ask_price, qty, limit, position, buy_used)

        for bid_price, bid_volume in book["bids"]:
            edge = bid_price - reservation
            if edge < 5.0:
                break
            clip = 28 if edge >= 7.0 else 16
            qty = min(bid_volume, self._remaining_sell(limit, position, sell_used), clip)
            sell_used = self._add_sell(orders, product, bid_price, qty, limit, position, sell_used)

        base_width = 3.0 if abs(residual) < 1.5 else 2.0
        bid_quote = math.floor(reservation - base_width)
        ask_quote = math.ceil(reservation + base_width)

        if book["best_bid"] is not None and book["best_ask"] is not None:
            bid_quote = max(bid_quote, book["best_bid"] + 1)
            ask_quote = min(ask_quote, book["best_ask"] - 1)

        buy_size = 14 + max(0, target_position - position) // 3
        sell_size = 8 + max(0, position - target_position) // 5

        if position >= 70:
            buy_size = 0
            sell_size = max(sell_size, 20)
        elif position >= 60:
            buy_size = min(buy_size, 4)
            sell_size = max(sell_size, 16)
        elif position <= -70:
            sell_size = 0
            buy_size = max(buy_size, 20)
        elif position <= -60:
            sell_size = min(sell_size, 4)
            buy_size = max(buy_size, 16)
        elif position < 0:
            sell_size = 0
            buy_size = max(buy_size, 18)

        if bid_quote >= ask_quote:
            if residual <= 0:
                ask_quote = None
            else:
                bid_quote = None

        if bid_quote is not None and buy_size > 0:
            buy_used = self._add_buy(
                orders,
                product,
                bid_quote,
                min(buy_size, self._remaining_buy(limit, position, buy_used)),
                limit,
                position,
                buy_used,
            )

        if ask_quote is not None and sell_size > 0:
            sell_used = self._add_sell(
                orders,
                product,
                ask_quote,
                min(sell_size, self._remaining_sell(limit, position, sell_used)),
                limit,
                position,
                sell_used,
            )

        return orders

    def _trade_aco(self, state: TradingState, model: Dict[str, Any]) -> List[Order]:
        product = self.ACO
        position = state.position.get(product, 0)
        order_depth = state.order_depths[product]
        book = self._book_state(order_depth)
        limit = self.POSITION_LIMITS[product]

        observed_mid = book["mid"]
        anchor = model.get("aco_anchor")
        if observed_mid is not None:
            if anchor is None or abs(observed_mid - anchor) > 40.0:
                anchor = observed_mid
            else:
                anchor += 0.04 * self._clamp(observed_mid - anchor, -4.0, 4.0)
        elif anchor is None:
            anchor = model.get("aco_mids", [10000.0])[-1]
        model["aco_anchor"] = anchor

        mids = model.get("aco_mids", [])
        prev_mid = mids[-1] if mids else observed_mid
        recent_move = (observed_mid - prev_mid) if (observed_mid is not None and prev_mid is not None) else 0.0
        deviation = (observed_mid - anchor) if observed_mid is not None else 0.0
        micro_shift = (book["microprice"] - observed_mid) if observed_mid is not None and book["microprice"] is not None else 0.0

        # Osmium reservation price uses a small alpha stack:
        # microprice pressure, mean reversion to anchor, and contrarian recent move.
        raw_alpha = (
            0.55 * self._clamp(micro_shift, -6.0, 6.0)
            - 0.30 * self._clamp(deviation, -10.0, 10.0)
            - 0.50 * self._clamp(recent_move, -8.0, 8.0)
        )
        alpha = 0.65 * float(model.get("aco_alpha_ema", 0.0)) + 0.35 * raw_alpha
        model["aco_alpha_ema"] = alpha

        if observed_mid is not None:
            mids.append(observed_mid)
            model["aco_mids"] = mids[-4:]

        abs_alpha = abs(alpha)
        if abs_alpha < 1.25:
            regime = "weak"
            half_width = 4
            take_threshold = 4.0
        elif abs_alpha < 3.0:
            regime = "medium"
            half_width = 3
            take_threshold = 3.0
        else:
            regime = "strong"
            half_width = 2
            take_threshold = 2.0

        if book["spread"] is not None:
            half_width = max(1, min(half_width, max(1, (book["spread"] // 2) - 1)))

        target_position = self._clamp_int(int(round(alpha * 12.0)), -70, 70)
        inventory_gap = position - target_position
        reservation = anchor + alpha - 0.09 * inventory_gap

        orders: List[Order] = []
        buy_used = 0
        sell_used = 0

        for ask_price, ask_volume in book["asks"]:
            edge = reservation - ask_price
            if edge < take_threshold:
                break
            clip = 40 if edge >= take_threshold + 2.0 else 24
            qty = min(ask_volume, self._remaining_buy(limit, position, buy_used), clip)
            buy_used = self._add_buy(orders, product, ask_price, qty, limit, position, buy_used)

        for bid_price, bid_volume in book["bids"]:
            edge = bid_price - reservation
            if edge < take_threshold:
                break
            clip = 40 if edge >= take_threshold + 2.0 else 24
            qty = min(bid_volume, self._remaining_sell(limit, position, sell_used), clip)
            sell_used = self._add_sell(orders, product, bid_price, qty, limit, position, sell_used)

        buy_size = 18 + max(0, target_position - position) // 3
        sell_size = 18 + max(0, position - target_position) // 3
        bid_quote = math.floor(reservation - half_width)
        ask_quote = math.ceil(reservation + half_width)

        if regime == "medium":
            if alpha > 0:
                bid_quote += 1
                ask_quote += 1
                buy_size += 8
                sell_size = max(8, sell_size - 2)
            else:
                bid_quote -= 1
                ask_quote -= 1
                sell_size += 8
                buy_size = max(8, buy_size - 2)
        elif regime == "strong":
            if alpha > 0:
                bid_quote = math.floor(reservation - 1.0)
                ask_quote = math.ceil(reservation + half_width + 1)
                buy_size += 12
                sell_size = max(6, sell_size // 2)
            else:
                bid_quote = math.floor(reservation - half_width - 1)
                ask_quote = math.ceil(reservation + 1.0)
                sell_size += 12
                buy_size = max(6, buy_size // 2)

        if book["best_bid"] is not None and book["best_ask"] is not None:
            if buy_size > 0:
                bid_quote = max(bid_quote, book["best_bid"] + 1)
                bid_quote = min(bid_quote, book["best_ask"] - 1)
            if sell_size > 0:
                ask_quote = min(ask_quote, book["best_ask"] - 1)
                ask_quote = max(ask_quote, book["best_bid"] + 1)

        if position >= 70:
            buy_size = 0
            sell_size = max(sell_size, 24)
        elif position >= 60:
            buy_size = min(buy_size, 4)
            sell_size = max(sell_size, 18)
        elif position <= -70:
            sell_size = 0
            buy_size = max(buy_size, 24)
        elif position <= -60:
            sell_size = min(sell_size, 4)
            buy_size = max(buy_size, 18)

        if buy_size > 0 and sell_size > 0 and bid_quote >= ask_quote:
            if alpha > 0:
                sell_size = 0
            elif alpha < 0:
                buy_size = 0
            else:
                ask_quote = bid_quote + 1

        if buy_size > 0:
            buy_used = self._add_buy(
                orders,
                product,
                bid_quote,
                min(buy_size, self._remaining_buy(limit, position, buy_used)),
                limit,
                position,
                buy_used,
            )

        if sell_size > 0:
            sell_used = self._add_sell(
                orders,
                product,
                ask_quote,
                min(sell_size, self._remaining_sell(limit, position, sell_used)),
                limit,
                position,
                sell_used,
            )

        return orders

    def _book_state(self, order_depth: OrderDepth) -> Dict[str, Any]:
        bids = sorted(order_depth.buy_orders.items(), reverse=True)
        asks = sorted(order_depth.sell_orders.items())

        clean_bids: List[Tuple[int, int]] = [(int(price), max(0, int(volume))) for price, volume in bids]
        clean_asks: List[Tuple[int, int]] = [(int(price), max(0, -int(volume))) for price, volume in asks]

        best_bid = clean_bids[0][0] if clean_bids else None
        best_ask = clean_asks[0][0] if clean_asks else None
        best_bid_volume = clean_bids[0][1] if clean_bids else 0
        best_ask_volume = clean_asks[0][1] if clean_asks else 0

        mid: Optional[float]
        spread: Optional[int]
        microprice: Optional[float]
        if best_bid is not None and best_ask is not None:
            mid = 0.5 * (best_bid + best_ask)
            spread = best_ask - best_bid
            total = best_bid_volume + best_ask_volume
            if total > 0:
                microprice = ((best_ask * best_bid_volume) + (best_bid * best_ask_volume)) / total
            else:
                microprice = mid
        else:
            mid = None
            spread = None
            microprice = None

        return {
            "bids": clean_bids,
            "asks": clean_asks,
            "best_bid": best_bid,
            "best_ask": best_ask,
            "best_bid_volume": best_bid_volume,
            "best_ask_volume": best_ask_volume,
            "mid": mid,
            "spread": spread,
            "microprice": microprice,
        }

    def _load_state(self, trader_data: str, timestamp: int) -> Dict[str, Any]:
        default = {
            "last_timestamp": -1,
            "ppr_anchor": None,
            "ppr_last_mid": None,
            "aco_anchor": None,
            "aco_alpha_ema": 0.0,
            "aco_mids": [],
        }
        if not trader_data:
            return default

        try:
            loaded = json.loads(trader_data)
        except Exception:
            return default

        if not isinstance(loaded, dict):
            return default

        if timestamp < int(loaded.get("last_timestamp", -1)):
            return default

        for key, value in default.items():
            loaded.setdefault(key, value)
        return loaded

    def _remaining_buy(self, limit: int, position: int, buy_used: int) -> int:
        return max(0, limit - position - buy_used)

    def _remaining_sell(self, limit: int, position: int, sell_used: int) -> int:
        return max(0, limit + position - sell_used)

    def _add_buy(
        self,
        orders: List[Order],
        product: str,
        price: int,
        qty: int,
        limit: int,
        position: int,
        buy_used: int,
    ) -> int:
        room = self._remaining_buy(limit, position, buy_used)
        clipped = min(max(0, int(qty)), room)
        if clipped > 0:
            orders.append(Order(product, int(price), clipped))
            return buy_used + clipped
        return buy_used

    def _add_sell(
        self,
        orders: List[Order],
        product: str,
        price: int,
        qty: int,
        limit: int,
        position: int,
        sell_used: int,
    ) -> int:
        room = self._remaining_sell(limit, position, sell_used)
        clipped = min(max(0, int(qty)), room)
        if clipped > 0:
            orders.append(Order(product, int(price), -clipped))
            return sell_used + clipped
        return sell_used

    def _clamp(self, value: float, low: float, high: float) -> float:
        return max(low, min(high, value))

    def _clamp_int(self, value: int, low: int, high: int) -> int:
        return max(low, min(high, value))
