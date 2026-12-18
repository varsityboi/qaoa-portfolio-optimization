
import numpy as np


def calculate_returns(prices):
    daily_returns = prices.pct_change().dropna()
    return daily_returns


def calculate_expected_returns(daily_returns):
    expected_returns = daily_returns.mean() * 252
    return expected_returns


def calculate_covariance(daily_returns):
    data = daily_returns.to_numpy()

    mean_returns = np.mean(data, axis=0)

    deviations = data - mean_returns

    n = data.shape[0]

    covariance = (deviations.T @ deviations) / (n - 1)

    return covariance * 252


if __name__ == "__main__":
    from data_loader import download_stock_data

    prices = download_stock_data()

    daily_returns = calculate_returns(prices)

    expected_returns = calculate_expected_returns(daily_returns)

    covariance = calculate_covariance(daily_returns)

    print("Daily Returns:")
    print(daily_returns.head())

    print("\nAnnualized Expected Returns:")
    print(expected_returns)

    print("\nAnnualized Covariance Matrix:")
    print(covariance)

    print("\nShapes:")
    print("Daily Returns:", daily_returns.shape)
    print("Expected Returns:", expected_returns.shape)
    print("Covariance:", covariance.shape)
