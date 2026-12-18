
import numpy as np
from itertools import combinations


def find_best_portfolio(returns, covariance, num_selected=4, risk_aversion=1.0):
    n = len(returns)

    best_energy = float("inf")
    best_portfolio = None

    for selected in combinations(range(n), num_selected):
        x = np.zeros(n)

        for index in selected:
            x[index] = 1

        energy = (
            x.T @ covariance @ x
            - risk_aversion * returns.T @ x
        )

        if energy < best_energy:
            best_energy = energy
            best_portfolio = selected

    return best_portfolio, best_energy


if __name__ == "__main__":
    from data_loader import download_stock_data
    from portfolio import (
        calculate_returns,
        calculate_expected_returns,
        calculate_covariance
    )

    prices = download_stock_data()
    daily_returns = calculate_returns(prices)

    expected_returns = calculate_expected_returns(daily_returns).to_numpy()
    covariance = calculate_covariance(daily_returns)

    best_portfolio, best_energy = find_best_portfolio(
        expected_returns,
        covariance
    )

    print("Best Portfolio:")

    for index in best_portfolio:
        print(index, prices.columns[index])

    print("\nBest Energy:", best_energy)
