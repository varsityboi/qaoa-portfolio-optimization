
import numpy as np


def construct_qubo(returns, covariance, num_selected=4, risk_aversion=1.0, penalty=1.0):
    n = len(returns)

    Q = np.zeros((n, n))

    for i in range(n):
        Q[i, i] = (
            covariance[i, i]
            - risk_aversion * returns[i]
            + penalty * (1 - 2 * num_selected)
        )

    for i in range(n):
        for j in range(i + 1, n):
            Q[i, j] = covariance[i, j] + penalty
            Q[j, i] = covariance[i, j] + penalty

    constant = penalty * num_selected**2

    return Q, constant

def validate_qubo(returns, covariance, Q, constant, num_selected=4, risk_aversion=1.0, penalty=1.0):
    n = len(returns)

    for i in range(2**n):
        x = np.array([int(bit) for bit in format(i, f"0{n}b")])

        original = (
            x.T @ covariance @ x
            - risk_aversion * returns.T @ x
            + penalty * (np.sum(x) - num_selected) ** 2
        )

        qubo_energy = x.T @ Q @ x + constant

        if not np.isclose(original, qubo_energy):
            return False

    return True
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

    Q, constant = construct_qubo(
        expected_returns,
        covariance,
        num_selected=4,
        risk_aversion=1.0,
        penalty=1.0
    )

    print("QUBO Matrix:")
    print(Q)

    print("\nQUBO Shape:", Q.shape)
    print("Constant:", constant)
    print("\nQUBO Validation:", validate_qubo(
    expected_returns,
    covariance,
    Q,
    constant
    ))
