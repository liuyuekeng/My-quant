"""Trade-level metrics: calendar holding days and corporate-action adjustment."""
from __future__ import annotations

import pandas as pd

from myquant.metrics.trades import RoundTrip, round_trips


def test_holding_days_are_calendar_days_not_raw_integer_difference():
    trip = RoundTrip("X", 20240131, 20240201, 100, 1.0, 1.0, 0.0)
    assert trip.holding_days == 1


def test_round_trips_apply_split_to_open_lot():
    fills = pd.DataFrame([
        {"code": "X", "side": "buy", "date": 20240102, "qty": 100,
         "price": 10.0, "fee": 0.0, "tag": ""},
        {"code": "X", "side": "sell", "date": 20240104, "qty": 200,
         "price": 5.0, "fee": 0.0, "tag": ""},
    ])
    actions = {"X": {20240103: [("split", 2.0, 0.0)]}}
    trips = round_trips(fills, actions=actions)
    assert len(trips) == 1
    row = trips.iloc[0]
    assert row["qty"] == 200
    assert row["entry_px"] == 5.0
    assert row["gross"] == 0.0
    assert row["net"] == 0.0


def test_round_trips_apply_cash_dividend_to_open_lot():
    fills = pd.DataFrame([
        {"code": "X", "side": "buy", "date": 20240102, "qty": 100,
         "price": 10.0, "fee": 0.0, "tag": ""},
        {"code": "X", "side": "sell", "date": 20240104, "qty": 100,
         "price": 10.0, "fee": 0.0, "tag": ""},
    ])
    actions = {"X": {20240103: [("dividend", 1.0, 0.5)]}}
    trips = round_trips(fills, actions=actions)
    assert len(trips) == 1
    assert trips.iloc[0]["entry_px"] == 9.5
    assert trips.iloc[0]["gross"] == 50.0
    assert trips.iloc[0]["net"] == 50.0
