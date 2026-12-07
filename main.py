import numpy as np
from qiskit import QuantumCircuit, transpile
import matplotlib.pyplot as plt
from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError
from qiskit_aer import AerSimulator

# Number of qubits
n = 5
shots = 8192

# Defining initial state
qc = QuantumCircuit(n, n)

for k in range(n):
    theta = -2 * np.pi * (2**k) / 10
    qc.h(k)
    qc.p(theta, k)

# Plotting initial state
x = np.arange(2**n)
real_part = np.cos(2 * np.pi * x / 10) / np.sqrt(2**n)

plt.figure(figsize=(10, 4))
plt.plot(x, real_part, 'o-')
plt.xlabel(r'$|j\rangle$')
plt.ylabel('Amplitude (real part)')
plt.title('Real part of the state')
plt.show()

# Creating the unitary circuit
uqc = qc.copy()
for i in reversed(range(n)):
    uqc.h(i)
    for j in range(i):
        uqc.cp(2 * np.pi / 2**(i - j + 1), i, j)
uqc.measure(range(n), range(n - 1, -1, -1))

# Creating the dynamic circuit
dqc = qc.copy()
for i in reversed(range(n)):
    dqc.h(i)
    dqc.measure(i, n - 1 - i)
    if i > 0:
        with dqc.if_test((dqc.clbits[n - 1 - i], 1)):
            for j in range(i):
                dqc.p(2 * np.pi / 2**(i - j + 1), j)

# Creating the simulator
sim = AerSimulator()

# Defining function to get probabilities
def probs(counts):
    total = sum(counts.values())
    return np.array([counts.get(format(v, f'0{n}b'), 0) / total for v in range(2**n)])

# Defining function to get TVD
def tvd(p, q):
    return 0.5 * float(np.sum(np.abs(p - q)))

# Running ideal case
counts_uqc = sim.run(transpile(uqc, sim), shots=shots).result().get_counts()
counts_dqc = sim.run(transpile(dqc, sim), shots=shots).result().get_counts()

p_uqc_ideal = probs(counts_uqc)
p_dqc_ideal = probs(counts_dqc)

# Plotting ideal case
y = np.arange(2**n)

plt.bar(y - 0.2, p_uqc_ideal, 0.4, label='Unitary')
plt.bar(y + 0.2, p_dqc_ideal, 0.4, label='Dynamic')
plt.xlabel(r'$|k\rangle$')
plt.ylabel('Probability')
plt.legend()
plt.show()

# Defining error
p1 = 0.001 # Single qubit gate depolarising rate
p2 = 0.01  # Two qubit gate depolarising rate
r = 0.01   # Readout error

# Defining noise model
noise = NoiseModel(basis_gates=['rz', 'sx', 'x', 'cz'])
noise.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ['sx', 'x'])
noise.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ['cz'])
noise.add_all_qubit_readout_error(ReadoutError([[1 - r, r], [r, 1 - r]]))

noisy_sim = AerSimulator(noise_model=noise)

# Running noisy circuits
def run(circuit, simulator, num_shots=shots):
    t = transpile(circuit, simulator, optimization_level=1)
    return simulator.run(t, shots=num_shots).result().get_counts()

counts_noisy_uqc = run(uqc, noisy_sim)
counts_noisy_dqc = run(dqc, noisy_sim)

p_uqc_noisy = probs(counts_noisy_uqc)
p_dqc_noisy = probs(counts_noisy_dqc)

# Plotting ideal vs noisy unitary vs noisy dynamic
w = 0.27
plt.bar(y - w, p_uqc_ideal, w, label='Ideal')
plt.bar(y,     p_uqc_noisy, w, label='Noisy unitary')
plt.bar(y + w, p_dqc_noisy, w, label='Noisy dynamic')
plt.xlabel(r'$|k\rangle$')
plt.ylabel('Probability')
plt.legend()
plt.show()

# Printing TVDs
print(f"TVD (Noisy Unitary vs Ideal): {tvd(p_uqc_noisy, p_uqc_ideal)}")
print(f"TVD (Noisy Dynamic vs Ideal): {tvd(p_dqc_noisy, p_dqc_ideal)}")