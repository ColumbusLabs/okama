"""Regression tests for the indexed payment passed from a backtest to the Monte Carlo forecast (#238)."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import okama as ok
from tests.helpers.factories import FakeAsset, FakeCurrencyAsset

# Ensure non-interactive backend for headless test runs
matplotlib.use("Agg")

AMOUNT = 100.0
INDEXATION = 0.12


@pytest.fixture()
def long_history_env(mocker):
    """One synthetic asset with monthly returns from 2018-01 to 2022-12 (offline)."""
    rng = np.random.default_rng(238)
    idx = pd.period_range("2018-01", "2022-12", freq="M")
    ror = pd.Series(rng.normal(0.005, 0.03, size=len(idx)), index=idx, name="A.US")
    fake_assets = {"A.US": FakeAsset("A.US", ror, currency="USD", name="Asset A")}
    mocker.patch(
        "okama.common.make_asset_list.ListMaker._get_asset_obj_dict",
        side_effect=lambda symbols, first_date=None, last_date=None: {
            s: fake_assets[s] for s in symbols if isinstance(s, str) and s in fake_assets
        },
    )
    mocker.patch("okama.common.make_asset_list.asset.Asset", side_effect=FakeCurrencyAsset)


def _make_dcf(frequency: str, first_date: str, last_date: str, indexation: float = INDEXATION, amount: float = AMOUNT):
    pf = ok.Portfolio(["A.US"], first_date=first_date, last_date=last_date, inflation=False)
    strategy = ok.IndexationStrategy(
        pf, initial_investment=10_000, frequency=frequency, amount=amount, indexation=indexation
    )
    pf.dcf.cashflow_parameters = strategy
    pf.dcf.set_mc_parameters(distribution="norm", period=2, mc_number=3, seed=1)
    return pf.dcf


def _plot_and_capture(dcf) -> dict:
    """Plot the forecast with the backtest and record the strategy state seen by the forecast."""
    original = dcf.monte_carlo_wealth
    captured: dict = {}

    def capture(**kwargs):
        captured["amount"] = dcf.cashflow_parameters.amount
        captured["cash_flow"] = dcf.monte_carlo_cash_flow(discounting="fv", remove_if_wealth_index_negative=False)
        return original(**kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dcf, "monte_carlo_wealth", capture)
        dcf.plot_forecast_monte_carlo(backtest=True)
    plt.close("all")
    return captured


@pytest.mark.parametrize(
    ("frequency", "first_date", "last_date", "months"),
    [
        ("month", "2020-01", "2020-12", 12),
        ("month", "2020-01", "2021-06", 18),
        ("year", "2018-01", "2020-12", 36),
        ("quarter", "2019-01", "2020-12", 24),
        ("half-year", "2019-01", "2020-12", 24),
    ],
)
def test_forecast_amount_continues_indexed_backtest_payments(
    long_history_env, frequency, first_date, last_date, months
):
    dcf = _make_dcf(frequency, first_date, last_date)
    captured = _plot_and_capture(dcf)
    # The payment after the months covered by the backtest is indexed by months / 12 years.
    assert captured["amount"] == pytest.approx(AMOUNT * (1.0 + INDEXATION) ** (months / 12), rel=1e-9)


@pytest.mark.parametrize(
    ("first_date", "last_date"),
    [("2020-01", "2020-12"), ("2020-01", "2021-06")],
)
def test_monthly_forecast_payments_match_uninterrupted_schedule(long_history_env, first_date, last_date):
    dcf = _make_dcf("month", first_date, last_date)
    captured = _plot_and_capture(dcf)
    forecast = captured["cash_flow"].iloc[:, 0]
    # Forecast rows are labeled one month before the payment month, so shift them forward.
    forecast = pd.Series(forecast.to_numpy(), index=forecast.index + 1)

    uninterrupted_dcf = _make_dcf("month", first_date, "2022-12")
    uninterrupted = uninterrupted_dcf.cash_flow_ts(discounting="fv", remove_if_wealth_index_negative=False)

    history = dcf.cash_flow_ts(discounting="fv", remove_if_wealth_index_negative=False)
    next_month = history.index[-1] + 1
    months = forecast.index[(forecast.index >= next_month) & (forecast.index <= uninterrupted.index[-1])]
    assert len(months) > 0
    # The first forecast payment follows the last historical payment on the same indexed schedule.
    assert forecast.loc[next_month] == pytest.approx(history.iloc[-1] * (1.0 + INDEXATION) ** (1 / 12), rel=1e-9)
    np.testing.assert_allclose(forecast.loc[months].to_numpy(), uninterrupted.loc[months].to_numpy(), rtol=1e-9)


@pytest.mark.parametrize("indexation", [0.0, -0.05])
def test_forecast_amount_with_zero_or_negative_indexation(long_history_env, indexation):
    dcf = _make_dcf("month", "2020-01", "2020-12", indexation=indexation)
    captured = _plot_and_capture(dcf)
    assert captured["amount"] == pytest.approx(AMOUNT * (1.0 + indexation), rel=1e-9)


def test_forecast_amount_unchanged_when_frequency_is_none(long_history_env):
    dcf = _make_dcf("none", "2020-01", "2020-12")
    captured = _plot_and_capture(dcf)
    assert captured["amount"] == AMOUNT


def test_strategy_is_unchanged_after_plot_with_backtest(long_history_env):
    dcf = _make_dcf("month", "2020-01", "2020-12")
    strategy = dcf.cashflow_parameters
    _plot_and_capture(dcf)
    assert dcf.cashflow_parameters is strategy
    assert strategy.amount == AMOUNT
    assert strategy.initial_investment == 10_000
