# Quantum Hamiltonian Simulation for Black–Scholes Option Pricing

This project investigates a PennyLane implementation of Section III of *Efficient Hamiltonian Simulation for Solving Option Price Dynamics* for European put pricing. It compares quantum-circuit simulation with a discrete classical reference and the continuous Black–Scholes analytic solution, and studies the resources required to implement the circuit. The results do not establish a quantum advantage or demonstrate execution on a quantum computer.

## Technical report

- [Executable notebook](QuantumHamiltonianSimulation.ipynb)
- [HTML report](reports/QuantumHamiltonianSimulation.html)
- [PDF report](reports/QuantumHamiltonianSimulation.pdf)
- [Source paper](references/Efficient_Hamiltonian_Simulation_for_Solving_Option_Price_Dynamics.pdf)

The report covers the log-price grid and symmetric payoff preparation, momentum-space evolution using QFT and QSVT/FABLE, post-selection and price reconstruction. It compares pricing curves, audits polynomial and block-encoding constraints, and estimates circuit resources. Gate counts are modeled estimates, not hardware measurements.

## Implementation and checks

- [`black_scholes_quantum.py`](black_scholes_quantum.py) contains the simulator, classical verification path and PennyLane QNode.
- [`tests/`](tests/) contains the Python unit tests.
- [`Fundamental_Aspects/`](Fundamental_Aspects/) preserves the original repository materials separately.

Install the Python module dependencies and run the tests from the repository root:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The notebook may require additional analysis and visualization dependencies beyond the module requirements. For a Python example:

```python
from black_scholes_quantum import BlackScholesConfig, BlackScholesSimulator

sim = BlackScholesSimulator(BlackScholesConfig(n_qubits=8))
reference = sim.run(time=1.0, spot=50.0)  # classical cross-check
probabilities = sim.pennylane_qnode(shots=None)()
result = sim.price_from_pennylane_probabilities(probabilities, time=1.0)
print(result.price, result.success_probability)
```

The QNode prepares the payoff and evolves it as a circuit; `sim.run()` is a classical reference. Price reconstruction uses the matching point on the physical half-grid, not its reflected copy. Direct finite-shot estimation of a small point probability can be costly.

## Proposed next study

Optimize T-count with reinforcement learning over phase-polynomial or ZX-calculus representations, checking pricing error and post-selection probability after rewrites. Use QUOPS to compare resource estimates against unoptimized and deterministic baselines. Define a Q-target as a workload/accuracy region relative to a classical solver; whether any crossover exists remains to be established.
