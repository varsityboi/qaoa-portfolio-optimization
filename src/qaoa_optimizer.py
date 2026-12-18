
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from qiskit_optimization.algorithms import MinimumEigenOptimizer
from qiskit_optimization.minimum_eigensolvers import QAOA
from qiskit_optimization.optimizers import COBYLA, NELDER_MEAD, SPSA


# Classical optimizers available for tuning the QAOA angles.
OPTIMIZERS = {
    "COBYLA": COBYLA,
    "SPSA": SPSA,
    "Nelder-Mead": NELDER_MEAD,
}


def run_qaoa(
    problem,
    reps=1,
    shots=1024,
    maxiter=50,
    *,
    optimizer="COBYLA",
    seed=42,
    callback=None,
    initial_point=None
):
    """Solve a QuadraticProgram with QAOA on the Aer simulator.

    callback, if given, is passed to QAOA and called after every cost
    function evaluation as callback(eval_count, parameters, mean, metadata).
    initial_point sets the starting angles; if None, QAOA picks them at
    random.
    """
    if optimizer not in OPTIMIZERS:
        raise ValueError(
            f"Unknown optimizer '{optimizer}'. "
            f"Choose one of: {', '.join(OPTIMIZERS)}"
        )

    backend = AerSimulator()

    pass_manager = generate_preset_pass_manager(
        optimization_level=1,
        backend=backend
    )

    sampler = SamplerV2(
        default_shots=shots,
        seed=seed
    )

    classical_optimizer = OPTIMIZERS[optimizer](maxiter=maxiter)

    qaoa = QAOA(
        sampler=sampler,
        optimizer=classical_optimizer,
        reps=reps,
        pass_manager=pass_manager,
        callback=callback,
        initial_point=initial_point
    )

    minimum_eigen_optimizer = MinimumEigenOptimizer(qaoa)

    result = minimum_eigen_optimizer.solve(problem)

    return result


if __name__ == "__main__":
    from data_loader import download_stock_data
    from portfolio import (
        calculate_returns,
        calculate_expected_returns,
        calculate_covariance
    )
    from qubo import construct_qubo
    from qiskit_problem import create_qiskit_problem

    prices = download_stock_data()

    daily_returns = calculate_returns(prices)

    expected_returns = calculate_expected_returns(
        daily_returns
    ).to_numpy()

    covariance = calculate_covariance(daily_returns)

    Q, constant = construct_qubo(
        expected_returns,
        covariance,
        num_selected=4,
        risk_aversion=1.0,
        penalty=1.0
    )

    problem = create_qiskit_problem(Q, constant)

    result = run_qaoa(
        problem,
        reps=1,
        shots=1024,
        maxiter=250
    )

    print("\nQAOA Result:")
    print(result.prettyprint())

    selected_indices = [
        i for i, value in enumerate(result.x)
        if value > 0.5
    ]

    print("\nSelected Stocks:")

    for index in selected_indices:
        print(prices.columns[index])

    print("\nNumber of Selected Stocks:", len(selected_indices))
    print("QAOA Objective Value:", result.fval)
