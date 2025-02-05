from qiskit import QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit.circuit.library import StatePreparation, RXGate, HamiltonianGate, QFT
from qiskit_aer.noise import (
    NoiseModel,
    depolarizing_error,
    pauli_error,
    phase_amplitude_damping_error
)
import math
import numpy as np
import argparse

SIM_GATES     = ["save_density_matrix", "save_statevector"]
BASIS_GATES_1 = ["id", "rz", "sx", "x"]
BASIS_GATES_2 = ["ecr"]
BASIS_GATES   = BASIS_GATES_1 + BASIS_GATES_2 + SIM_GATES

DEBUG = None #init with cli argument

def add(k, n_qbits):
    qc = QuantumCircuit(n_qbits, name="add")
    for i in range(n_qbits):
        qc.rz(k * np.pi / (2**i), n_qbits - i - 1)
    return qc.to_gate()

def calc_flags(m_aqft, constraint, n_qbits):
    # n - input qubits; 2 - flag qubits
    qc = QuantumCircuit(n_qbits + 2, name="calc_flags")
    acc_qbits = list(range(n_qbits))
    flag_qbits = list(range(n_qbits, n_qbits+2))

    a, b, ws = constraint

    qft = QFT(num_qubits=n_qbits, approximation_degree=m_aqft).to_gate()
    qft_inv = qft.inverse()

    qc.append(add(-(b+1), n_qbits), acc_qbits)
    qc.append(qft_inv, acc_qbits)

    qc.cx(acc_qbits[n_qbits-1], flag_qbits[0])

    qc.append(qft, acc_qbits)
    qc.append(add((b+1)-a, n_qbits), acc_qbits)

    qc.append(qft_inv, acc_qbits)
    qc.cx(acc_qbits[n_qbits-1], flag_qbits[1], ctrl_state='0')
    qc.append(qft, acc_qbits)
    qc.append(add(a, n_qbits), acc_qbits)

    return qc.to_gate()

def calc_num_required_acc_qbits(constraint):
    a, b, ws = constraint
    max_v = sum(ws)
    min_v = -(b + 1)

    pos_r_qbits = math.floor(math.log2(max_v+1)) + 2
    neg_r_qbits = math.floor(math.log2(abs(min_v))) + 2

    return max(pos_r_qbits, neg_r_qbits)

save_statevector_counts = {}
def save_statevector(qc, label):
    if not DEBUG:
        return

    if label not in save_statevector_counts:
        save_statevector_counts[label] = 0
    
    i = save_statevector_counts[label]
    qc.save_statevector_dict(label=f'sv_{label}-{i}')
    save_statevector_counts[label] += 1

def save_statevector_wrapped(qc, func_before, func_after, label):
    if not DEBUG:
        return

    func_before(qc)
    save_statevector(qc, label)
    func_after(qc)

def simulator(t, r, m_aqft, constraints, n_qbits):
    n_acc_qbits = [calc_num_required_acc_qbits(constraint) for constraint in constraints]

    x_qbits = list(range(n_qbits))
    acc_qbits = list(range(n_qbits, n_qbits + max(n_acc_qbits)))
    flag_qbits = list(range(n_qbits + max(n_acc_qbits), n_qbits + max(n_acc_qbits) + 2*len(constraints)))

    qc = QuantumCircuit(n_qbits + max(n_acc_qbits) + 2*len(constraints), name="simulator")

    calc_flags_gates = [calc_flags(m_aqft, constraint, n_acc_qbits[i]) for i,constraint in enumerate(constraints)]

    rx = RXGate(t/r)

    def calc_constraint(ci, j):
        qc = QuantumCircuit(n_qbits + n_acc_qbits[ci])
        ws = constraints[ci][2]
        qft = QFT(num_qubits=n_acc_qbits[ci], approximation_degree=m_aqft).to_gate()

        x_qbits = list(range(n_qbits))
        acc_qbits = list(range(n_qbits, n_qbits + n_acc_qbits[ci]))

        qc.x(x_qbits[j])
        qc.append(qft, acc_qbits)
        for i in range(n_qbits):
            qc.append(add(ws[i], n_acc_qbits[ci]).control(1), [x_qbits[i]] + acc_qbits)
        qc.x(x_qbits[j])

        return qc.to_gate()
    
    def check_constraint(ci, j):
        qc = QuantumCircuit(n_qbits + n_acc_qbits[ci] + 2)

        x_qbits = list(range(n_qbits))
        acc_qbits = list(range(n_qbits, n_qbits + n_acc_qbits[ci]))
        flag_qbits = list(range(n_qbits + n_acc_qbits[ci], n_qbits + n_acc_qbits[ci] + 2))

        qc.append(calc_constraint(ci, j), x_qbits + acc_qbits)
        qc.append(calc_flags_gates[ci], acc_qbits + flag_qbits)
        qc.append(calc_constraint(ci, j).inverse(), x_qbits + acc_qbits)

        return qc.to_gate()

    trotter = list(range(n_qbits)) + list(range(n_qbits-1, -1, -1))
    for _ in range(r):
        for j in trotter:
            for ci in range(len(constraints)):
                ci_acc_qubits = acc_qbits[:n_acc_qbits[ci]]
                ci_flag_qbits = flag_qbits[ci*2:(ci+1)*2]
                qc.append(check_constraint(ci, j), x_qbits + ci_acc_qubits + ci_flag_qbits)
            qc.append(rx.control(len(flag_qbits)), flag_qbits + [x_qbits[j]])
            for ci in range(len(constraints)):
                ci_acc_qubits = acc_qbits[:n_acc_qbits[ci]]
                ci_flag_qbits = flag_qbits[ci*2:(ci+1)*2]
                qc.append(check_constraint(ci, j).inverse(), x_qbits + ci_acc_qubits + ci_flag_qbits)

    return qc.to_gate()

def simulator_imp(t, r, m_aqft, constraints, n_qbits):
    n_acc_qbits = [calc_num_required_acc_qbits(constraint) for constraint in constraints]

    x_qbits = list(range(n_qbits))
    acc_qbits = list(range(n_qbits, n_qbits + sum(n_acc_qbits)))
    flag_qbits = list(range(n_qbits + sum(n_acc_qbits), n_qbits + sum(n_acc_qbits) + 2))

    sign_qubits = [acc_qbits[sum(n_acc_qbits[:ci+1])-1] for ci in range(len(constraints))]

    qc = QuantumCircuit(n_qbits + sum(n_acc_qbits) + 2, name="simulator")

    rx = RXGate(t/r)

    trotter = list(range(n_qbits)) + list(range(n_qbits-1, -1, -1))

    def save_qft_sv_before(qc):
        for ci in range(len(constraints)):
            ci_acc_qubits = acc_qbits[sum(n_acc_qbits[:ci]):sum(n_acc_qbits[:ci+1])]
            qft = QFT(num_qubits=n_acc_qbits[ci], approximation_degree=m_aqft).to_gate()

            qc.append(qft.inverse(), ci_acc_qubits)

    def save_qft_sv_after(qc):
        for ci in range(len(constraints)):
            ci_acc_qubits = acc_qbits[sum(n_acc_qbits[:ci]):sum(n_acc_qbits[:ci+1])]
            qft = QFT(num_qubits=n_acc_qbits[ci], approximation_degree=m_aqft).to_gate()

            qc.append(qft, ci_acc_qubits)

    save_qft_sv = lambda label: save_statevector_wrapped(qc, save_qft_sv_before, save_qft_sv_after, label)
    save_sv = lambda label: save_statevector(qc, label)

    save_sv('init')
    for ci in range(len(constraints)):
        qft = QFT(num_qubits=n_acc_qbits[ci], approximation_degree=m_aqft).to_gate()
        qft_inv = qft.inverse()

        ws = constraints[ci][2]
        ci_acc_qubits = acc_qbits[sum(n_acc_qbits[:ci]):sum(n_acc_qbits[:ci+1])]

        qc.append(qft, ci_acc_qubits)
        for i in range(n_qbits):
            qc.append(add(ws[i], n_acc_qbits[ci]).control(1), [x_qbits[i]] + ci_acc_qubits)
        
    save_qft_sv('init_constraints')
    for _ in range(r):
        for j in trotter:
            # calc neighbor
            for ci in range(len(constraints)):
                a,b,ws = constraints[ci]
                ci_acc_qubits = acc_qbits[sum(n_acc_qbits[:ci]):sum(n_acc_qbits[:ci+1])]

                qft = QFT(num_qubits=n_acc_qbits[ci], approximation_degree=m_aqft).to_gate()
                qft_inv = qft.inverse()

                qc.append(add(-ws[j], n_acc_qbits[ci]).control(1), [x_qbits[j]] + ci_acc_qubits)
                qc.append(add(ws[j], n_acc_qbits[ci]).control(1, ctrl_state='0'), [x_qbits[j]] + ci_acc_qubits)

                qc.append(add(-(b+1), n_acc_qbits[ci]), ci_acc_qubits)
                qc.append(qft_inv, ci_acc_qubits)
            
            save_sv('first_flag_before')
            qc.mcx(sign_qubits, flag_qbits[0])
            save_sv('first_flag_after')

            for ci in range(len(constraints)):
                a,b,ws = constraints[ci]
                ci_acc_qubits = acc_qbits[sum(n_acc_qbits[:ci]):sum(n_acc_qbits[:ci+1])]

                qft = QFT(num_qubits=n_acc_qbits[ci], approximation_degree=m_aqft).to_gate()
                qft_inv = qft.inverse()
                
                qc.append(qft, ci_acc_qubits)
                qc.append(add((b+1)-a, n_acc_qbits[ci]), ci_acc_qubits)

                qc.append(qft_inv, ci_acc_qubits)

            save_sv('second_flag_before')
            qc.mcx(sign_qubits, flag_qbits[1], ctrl_state='0'*len(sign_qubits))
            save_sv('second_flag_after')

            for ci in range(len(constraints)):
                a,b,ws = constraints[ci]
                ci_acc_qubits = acc_qbits[sum(n_acc_qbits[:ci]):sum(n_acc_qbits[:ci+1])]

                qft = QFT(num_qubits=n_acc_qbits[ci], approximation_degree=m_aqft).to_gate()
                qft_inv = qft.inverse()

                qc.append(qft, ci_acc_qubits)
                qc.append(add(a, n_acc_qbits[ci]), ci_acc_qubits)

                # remove j-th
                qc.append(add(-ws[j], n_acc_qbits[ci]).control(1, ctrl_state='0'), [x_qbits[j]] + ci_acc_qubits)
            
            # mix
            save_qft_sv('hamiltonian_before')
            qc.append(rx.control(len(flag_qbits)), flag_qbits + [x_qbits[j]])
            save_qft_sv('hamiltonian_after')
            
            for ci in range(len(constraints)):
                a,b,ws = constraints[ci]
                ci_acc_qubits = acc_qbits[sum(n_acc_qbits[:ci]):sum(n_acc_qbits[:ci+1])]

                qft = QFT(num_qubits=n_acc_qbits[ci], approximation_degree=m_aqft).to_gate()
                qft_inv = qft.inverse()

                # fix constraint calc
                qc.append(add(ws[j], n_acc_qbits[ci]).control(1), [x_qbits[j]] + ci_acc_qubits)
                    
                # calc neighbor
                qc.append(add(-ws[j], n_acc_qbits[ci]).control(1), [x_qbits[j]] + ci_acc_qubits)
                qc.append(add(ws[j], n_acc_qbits[ci]).control(1, ctrl_state='0'), [x_qbits[j]] + ci_acc_qubits)
                
                qc.append(add(-(b+1), n_acc_qbits[ci]), ci_acc_qubits)
                qc.append(qft_inv, ci_acc_qubits)
                
            save_sv('remove_first_flag_before')
            qc.mcx(sign_qubits, flag_qbits[0])
            save_sv('remove_first_flag_after')

            for ci in range(len(constraints)):
                a,b,ws = constraints[ci]
                ci_acc_qubits = acc_qbits[sum(n_acc_qbits[:ci]):sum(n_acc_qbits[:ci+1])]

                qft = QFT(num_qubits=n_acc_qbits[ci], approximation_degree=m_aqft).to_gate()
                qft_inv = qft.inverse()
                
                qc.append(qft, ci_acc_qubits)
                qc.append(add((b+1)-a, n_acc_qbits[ci]), ci_acc_qubits)

                qc.append(qft_inv, ci_acc_qubits)

            save_sv('remove_second_flag_before')
            qc.mcx(sign_qubits, flag_qbits[1], ctrl_state='0'*len(sign_qubits))
            save_sv('remove_second_flag_after')

            for ci in range(len(constraints)):
                a,b,ws = constraints[ci]
                ci_acc_qubits = acc_qbits[sum(n_acc_qbits[:ci]):sum(n_acc_qbits[:ci+1])]

                qft = QFT(num_qubits=n_acc_qbits[ci], approximation_degree=m_aqft).to_gate()
                qft_inv = qft.inverse()

                qc.append(qft, ci_acc_qubits)
                qc.append(add(a, n_acc_qbits[ci]), ci_acc_qubits)
                
                # back to x's
                qc.append(add(ws[j], n_acc_qbits[ci]).control(1), [x_qbits[j]] + ci_acc_qubits)
                qc.append(add(-ws[j], n_acc_qbits[ci]).control(1, ctrl_state='0'), [x_qbits[j]] + ci_acc_qubits)
            
            save_sv('neighbor_finished')

    for ci in range(len(constraints)):
        qft = QFT(num_qubits=n_acc_qbits[ci], approximation_degree=m_aqft).to_gate()
        qft_inv = qft.inverse()

        ws = constraints[ci][2]
        ci_acc_qubits = acc_qbits[sum(n_acc_qbits[:ci]):sum(n_acc_qbits[:ci+1])]
        
        for i in range(len(x_qbits)):
            qc.append(add(-ws[i], n_acc_qbits[ci]).control(1), [x_qbits[i]] + ci_acc_qubits)
        qc.append(qft_inv, ci_acc_qubits)

    return qc.to_instruction()

def ideal_circuit(t, constraints, n_qbits, state):
    def between(a, x, b):
        return a <= x and x <= b
    constraint_func = lambda x: all([between(constraint[0], sum([constraint[2][i]*int(v) for i,v in enumerate(bin(x)[2:].zfill(n_qbits))]), constraint[1]) for constraint in constraints])
    feasible_solutions = [i for i in range(2**n_qbits) if constraint_func(i)]
    matrix = np.zeros((2**n_qbits, 2**n_qbits))
    for i in feasible_solutions:
        for pos in range(n_qbits):
            is_zero = ((i >> pos) & 1) == 0
            j = i + (2**pos if is_zero else -2**pos)
            if j in feasible_solutions:
                matrix[i, j] = 1
                matrix[j, i] = 1
    
    x_qbits = list(range(n_qbits))

    qc = QuantumCircuit(n_qbits)
    qc.append(StatePreparation(state), x_qbits)
    qc.append(HamiltonianGate(matrix, t), x_qbits)
    qc.save_density_matrix()

    return qc

def sim_circuit(t, r, m_aqft, constraints, n_qbits, state):
    n_acc_qbits = [calc_num_required_acc_qbits(constraint) for constraint in constraints]

    x_qbits = list(range(n_qbits))

    all_qbits = list(range(n_qbits + max(n_acc_qbits) + 2*len(constraints)))

    qc = QuantumCircuit(n_qbits + max(n_acc_qbits) + 2*len(constraints))
    qc.append(StatePreparation(state), x_qbits)
    qc.append(simulator(t, r, m_aqft, constraints, n_qbits), all_qbits)

    return qc

def sim_imp_circuit(t, r, m_aqft, constraints, n_qbits, state):
    n_acc_qbits = [calc_num_required_acc_qbits(constraint) for constraint in constraints]

    x_qbits = list(range(n_qbits))

    all_qbits = list(range(n_qbits + sum(n_acc_qbits) + 2))

    qc = QuantumCircuit(n_qbits + sum(n_acc_qbits) + 2)
    qc.append(StatePreparation(state), x_qbits)
    qc.append(simulator_imp(t, r, m_aqft, constraints, n_qbits), all_qbits)

    return qc

def get_initial_state(constraints, n_qbits):
    def between(a, x, b):
        return a <= x and x <= b
    constraint_func = lambda x: all([between(constraint[0], sum([constraint[2][i]*int(v) for i,v in enumerate(bin(x)[2:].zfill(n_qbits))]), constraint[1]) for constraint in constraints])
    feasible_solutions = np.array([1 if constraint_func(i) else 0 for i in range(2**n_qbits)])

    return feasible_solutions / np.linalg.norm(feasible_solutions)

def bit_flip_noise_model(p):
    noise_model = NoiseModel(BASIS_GATES)

    error_1 = pauli_error([("X", p), ("I", 1 - p)])
    error_2 = error_1.tensor(error_1)

    noise_model.add_all_qubit_quantum_error(error_1, BASIS_GATES_1)
    noise_model.add_all_qubit_quantum_error(error_2, BASIS_GATES_2)

    return noise_model

def phase_flip_noise_model(p):
    noise_model = NoiseModel(BASIS_GATES)

    error_1 = pauli_error([("Z", p), ("I", 1 - p)])
    error_2 = error_1.tensor(error_1)

    noise_model.add_all_qubit_quantum_error(error_1, BASIS_GATES_1)
    noise_model.add_all_qubit_quantum_error(error_2, BASIS_GATES_2)

    return noise_model

def bit_phase_flip_noise_model(p):
    noise_model = NoiseModel(BASIS_GATES)

    error_1 = pauli_error([("Y", p), ("I", 1 - p)])
    error_2 = error_1.tensor(error_1)

    noise_model.add_all_qubit_quantum_error(error_1, BASIS_GATES_1)
    noise_model.add_all_qubit_quantum_error(error_2, BASIS_GATES_2)

    return noise_model

def depolarizing_noise_model(p):
    noise_model = NoiseModel(BASIS_GATES)

    error_1 = depolarizing_error(p, 1)
    error_2 = depolarizing_error(p, 2)

    noise_model.add_all_qubit_quantum_error(error_1, BASIS_GATES_1)
    noise_model.add_all_qubit_quantum_error(error_2, BASIS_GATES_2)

    return noise_model

def phase_amplitude_damping_noise_model(pa, pp):
    noise_model = NoiseModel(BASIS_GATES)

    error_1 = phase_amplitude_damping_error(pa, pp)
    error_2 = error_1.tensor(error_1)

    noise_model.add_all_qubit_quantum_error(error_1, BASIS_GATES_1)
    noise_model.add_all_qubit_quantum_error(error_2, BASIS_GATES_2)

    return noise_model

def create_noise_model(error, *params):
    if error == "phase_flip":
        return phase_flip_noise_model(*params)
    elif error == "bit_flip":
        return bit_flip_noise_model(*params)
    elif error == "bit_phase_flip":
        return bit_phase_flip_noise_model(*params)
    elif error == "depolarizing":
        return depolarizing_noise_model(*params)
    elif error == "phase_amplitude_damping":
        return phase_amplitude_damping_noise_model(*params)
    elif error == "none":
        return None
    else:
        raise Exception(f"No such noise model: {error}")

def run_density_matrix(circuit, simulator):
    result = simulator.run(circuit).result()
    return result.data(0)['density_matrix']

def arg_parser():
    parser = argparse.ArgumentParser("uqaoa-imp")

    noises = ["none", "bit_flip", "phase_flip", "bit_phase_flip", "depolarizing", "phase_amplitude_damping"]
    parser.add_argument("noise", help="Type of noise", choices=noises, type=str)
    def noiseParams(s):
        values = s.split(",")
        return list(map(float, values))
    parser.add_argument("-noiseParams", help="Parameters for the selected noise", type=noiseParams, default=[])

    parser.add_argument("-mAQFT", help="QFT approximation parameter", type=int, default=0)
    parser.add_argument("-t", help="Evolution coeeficient", type=float, default=3)
    parser.add_argument("-nQubits", help="Number of qubits", type=int)

    parser.add_argument("-r", help="Number of iterations", type=int)

    def constraint(s):
        values = s.split(",")
        if len(values) < 3:
            return None
        return (int(values[0]), int(values[1]), list(map(int, values[2:])))
    parser.add_argument("-constraint", help="Define inequality constraint", type=constraint, action="append")

    parser.add_argument("-simMethod", help="Simulation method", choices=["statevector", "density_matrix"], type=str, default="density_matrix")

    parser.add_argument("--runOriginal", help="Run simulation of the original circuit", action='store_true')
    parser.add_argument("--runImproved", help="Run simulation of the improved circuit", action='store_true')

    parser.add_argument("-output", help="Output filename", type=str, default="sim")

    parser.add_argument("--debug", help="Collect debug information", action='store_true')

    return parser

if __name__ == "__main__":
    parser = arg_parser()
    args = parser.parse_args()

    n_qbits = args.nQubits
    t = args.t
    m_aqft = args.mAQFT

    noise = args.noise
    noiseParams = args.noiseParams

    r = args.r

    constraints = args.constraint

    simMethod = args.simMethod
    runOriginal = args.runOriginal
    runImproved = args.runImproved

    OUTPUT_NAME = args.output

    DEBUG = args.debug

    if not runImproved and not runOriginal:
        exit(0)

    x_qbits = list(range(n_qbits))
    state = get_initial_state(constraints, n_qbits)

    ideal_sim = AerSimulator()
    ideal_pass_manager = generate_preset_pass_manager(3, ideal_sim)
    ideal_isa_circuit = ideal_pass_manager.run(ideal_circuit(t, constraints, n_qbits, state))
    ideal_dm = run_density_matrix(ideal_isa_circuit, ideal_sim)
    print("IDEAL - finished")

    # prepare circuits
    base_circuits = {}
    print(f"Transpiling")

    noisy_pass_manager = generate_preset_pass_manager(3, AerSimulator(basis_gates=BASIS_GATES_1 + BASIS_GATES_2))

    if runOriginal:
        sim_base_circuit = sim_circuit(t, r, m_aqft, constraints, n_qbits, state)
        sim_base_circuit.save_density_matrix(qubits=x_qbits)
        sim_isa_circuit = noisy_pass_manager.run(sim_base_circuit)
        base_circuits["sim"] = sim_isa_circuit
        print("SIM - finished")

    if runImproved:
        sim_imp_base_circuit = sim_imp_circuit(t, r, m_aqft, constraints, n_qbits, state)
        sim_imp_base_circuit.save_density_matrix(qubits=x_qbits)
        sim_imp_isa_circuit = noisy_pass_manager.run(sim_imp_base_circuit)
        base_circuits["sim_imp"] = sim_imp_isa_circuit
        print("SIM_IMP - finished")

    # prepare jobs
    jobs = []
    noisy_sim = AerSimulator(noise_model=create_noise_model(noise, *noiseParams), method=simMethod)
    if runOriginal:
        jobs.append(({"name": "sim", "noise": noise, "noiseParams": noiseParams, "r": r, "maqft": m_aqft}, base_circuits["sim"]))
    if runImproved:
        jobs.append(({"name": "sim_imp", "noise": noise, "noiseParams": noiseParams, "r": r, "maqft": m_aqft}, base_circuits["sim_imp"]))

    results = []
    for metadata,circuit in jobs:
        print(f"Started {metadata}")
        result = noisy_sim.run(circuit).result()
        print(f"Finished {metadata}")

        gates = circuit.count_ops()
        size = circuit.size()
        depth = circuit.depth()
        width = circuit.width()

        results.append({"metadata": metadata, "results": result, "gates": gates, "size": size, "depth": depth, "width": width})

    data = {
        "ideal_dm": ideal_dm,
        "results": results
    }

    print(f"Saving results {len(results)}")
    np.save(f"{OUTPUT_NAME}.npy", data)
