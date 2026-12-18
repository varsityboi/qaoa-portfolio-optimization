
from qiskit_optimization import QuadraticProgram


def create_qiskit_problem(Q, constant):
    n = Q.shape[0]

    problem = QuadraticProgram("Portfolio Optimization")

    for i in range(n):
        problem.binary_var(name=f"x{i}")

    problem.minimize(
        constant=constant,
        quadratic=Q
    )

    return problem


if __name__ == "__main__":
    from data_loader import download_stock_data
    from portfolio import (
        calculate_returns,
        calculate_expected_returns,
        calculate_covariance
    )
    from qubo import construct_qubo

    prices = download_stock_data()
    daily_returns = calculate_returns(prices)

    expected_returns = calculate_expected_returns(daily_returns).to_numpy()
    covariance = calculate_covariance(daily_returns)

    Q, constant = construct_qubo(
        expected_returns,
        covariance
    )

    problem = create_qiskit_problem(Q, constant)

    print("Qiskit Optimization Problem:")
    print(problem.prettyprint())

    qubit_op, offset = problem.to_ising()

    print("\nIsing Hamiltonian:")
    print(qubit_op)

    print("\nIsing Offset:")
    print(offset)
