
import numpy as np

from data_loader import download_stock_data
from portfolio import (
    calculate_returns,
    calculate_expected_returns,
    calculate_covariance
)
from classical_optimizer import find_best_portfolio
from qubo import construct_qubo
from qiskit_problem import create_qiskit_problem
from qaoa_optimizer import run_qaoa


def calculate_energy(returns, covariance, selected):
    x = np.zeros(len(returns))

    for index in selected:
        x[index] = 1

    return x.T @ covariance @ x - returns.T @ x


def main():
    prices = download_stock_data()

    daily_returns = calculate_returns(prices)

    expected_returns = calculate_expected_returns(
        daily_returns
    ).to_numpy()

    covariance = calculate_covariance(daily_returns)

    classical_portfolio, classical_energy = find_best_portfolio(
        expected_returns,
        covariance,
        num_selected=4,
        risk_aversion=1.0
    )

    Q, constant = construct_qubo(
        expected_returns,
        covariance,
        num_selected=4,
        risk_aversion=1.0,
        penalty=1.0
    )

    problem = create_qiskit_problem(Q, constant)

    qaoa_result = run_qaoa(
        problem,
        reps=1,
        shots=1024,
        maxiter=50
    )

    qaoa_portfolio = [
        i for i, value in enumerate(qaoa_result.x)
        if value > 0.5
    ]

    qaoa_energy = calculate_energy(
        expected_returns,
        covariance,
        qaoa_portfolio
    )

    print("\n========== CLASSICAL OPTIMIZER ==========")

    for index in classical_portfolio:
        print(prices.columns[index])

    print("Energy:", classical_energy)

    print("\n========== QAOA OPTIMIZER ==========")

    for index in qaoa_portfolio:
        print(prices.columns[index])

    print("Energy:", qaoa_energy)
    print("QAOA Status:", qaoa_result.status)
    print("Number of selected stocks:", len(qaoa_portfolio))

    print("\n========== COMPARISON ==========")

    print("Classical Energy:", classical_energy)
    print("QAOA Energy:", qaoa_energy)

    print(
        "Same portfolio:",
        set(classical_portfolio) == set(qaoa_portfolio)
    )

    if len(qaoa_portfolio) != 4:
        print("Warning: QAOA returned an invalid portfolio.")


if __name__ == "__main__":
    main()
