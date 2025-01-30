from qiskit import QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit.circuit.library import StatePreparation, RXGate, HamiltonianGate, QFT, XGate
from qiskit_aer.noise import (
    NoiseModel,
    depolarizing_error,
    pauli_error
)
import math
import numpy as np
from mpi4py.futures import MPIPoolExecutor
import sys

SIM_GATES     = ["save_density_matrix", "save_statevector"]
BASIS_GATES_1 = ["id", "rz", "sx", "x"]
BASIS_GATES_2 = ["ecr"]
BASIS_GATES   = BASIS_GATES_1 + BASIS_GATES_2 + SIM_GATES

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

    for ci in range(len(constraints)):
        qft = QFT(num_qubits=n_acc_qbits[ci], approximation_degree=m_aqft).to_gate()
        qft_inv = qft.inverse()

        ws = constraints[ci][2]
        ci_acc_qubits = acc_qbits[sum(n_acc_qbits[:ci]):sum(n_acc_qbits[:ci])+n_acc_qbits[ci]]

        qc.append(qft, ci_acc_qubits)
        for i in range(n_qbits):
            qc.append(add(ws[i], n_acc_qbits[ci]).control(1), [x_qbits[i]] + ci_acc_qubits)
        
    for _ in range(r):
        for j in trotter:
            # calc neighbor
            for ci in range(len(constraints)):
                a,b,ws = constraints[ci]
                ci_acc_qubits = acc_qbits[sum(n_acc_qbits[:ci]):sum(n_acc_qbits[:ci])+n_acc_qbits[ci]]

                qft = QFT(num_qubits=n_acc_qbits[ci], approximation_degree=m_aqft).to_gate()
                qft_inv = qft.inverse()

                qc.append(add(-ws[j], n_acc_qbits[ci]).control(1), [x_qbits[j]] + ci_acc_qubits)
                qc.append(add(ws[j], n_acc_qbits[ci]).control(1, ctrl_state='0'), [x_qbits[j]] + ci_acc_qubits)

                qc.append(add(-(b+1), n_acc_qbits[ci]), ci_acc_qubits)
                qc.append(qft_inv, ci_acc_qubits)
                
            qc.append(XGate().control(len(constraints)), sign_qubits + [flag_qbits[0]])

            for ci in range(len(constraints)):
                a,b,ws = constraints[ci]
                ci_acc_qubits = acc_qbits[sum(n_acc_qbits[:ci]):sum(n_acc_qbits[:ci])+n_acc_qbits[ci]]

                qft = QFT(num_qubits=n_acc_qbits[ci], approximation_degree=m_aqft).to_gate()
                qft_inv = qft.inverse()
                
                qc.append(qft, ci_acc_qubits)
                qc.append(add((b+1)-a, n_acc_qbits[ci]), ci_acc_qubits)

                qc.append(qft_inv, ci_acc_qubits)

            qc.append(XGate().control(len(constraints), ctrl_state='0'*len(constraints)), sign_qubits + [flag_qbits[1]])

            for ci in range(len(constraints)):
                a,b,ws = constraints[ci]
                ci_acc_qubits = acc_qbits[sum(n_acc_qbits[:ci]):sum(n_acc_qbits[:ci])+n_acc_qbits[ci]]

                qft = QFT(num_qubits=n_acc_qbits[ci], approximation_degree=m_aqft).to_gate()
                qft_inv = qft.inverse()

                qc.append(qft, ci_acc_qubits)
                qc.append(add(a, n_acc_qbits[ci]), ci_acc_qubits)

                # remove j-th
                qc.append(add(-ws[j], n_acc_qbits[ci]).control(1, ctrl_state='0'), [x_qbits[j]] + ci_acc_qubits)
            
            # mix
            qc.append(rx.control(len(flag_qbits)), flag_qbits + [x_qbits[j]])
            
            for ci in range(len(constraints)):
                ws = constraints[ci][2]
                ci_acc_qubits = acc_qbits[sum(n_acc_qbits[:ci]):sum(n_acc_qbits[:ci])+n_acc_qbits[ci]]
                ci_flag_qubits = flag_qbits[ci*2:(ci+1)*2]

                # fix constraint calc
                qc.append(add(ws[j], n_acc_qbits[ci]).control(1), [x_qbits[j]] + ci_acc_qubits)
                    
                # calc neighbor
                qc.append(add(-ws[j], n_acc_qbits[ci]).control(1), [x_qbits[j]] + ci_acc_qubits)
                qc.append(add(ws[j], n_acc_qbits[ci]).control(1, ctrl_state='0'), [x_qbits[j]] + ci_acc_qubits)
                
                qc.append(add(-(b+1), n_acc_qbits[ci]), ci_acc_qubits)
                qc.append(qft_inv, ci_acc_qubits)
                
            qc.append(XGate().control(len(constraints)), sign_qubits + [flag_qbits[0]])

            for ci in range(len(constraints)):
                a,b,ws = constraints[ci]
                ci_acc_qubits = acc_qbits[sum(n_acc_qbits[:ci]):sum(n_acc_qbits[:ci])+n_acc_qbits[ci]]

                qft = QFT(num_qubits=n_acc_qbits[ci], approximation_degree=m_aqft).to_gate()
                qft_inv = qft.inverse()
                
                qc.append(qft, ci_acc_qubits)
                qc.append(add((b+1)-a, n_acc_qbits[ci]), ci_acc_qubits)

                qc.append(qft_inv, ci_acc_qubits)

            qc.append(XGate().control(len(constraints), ctrl_state='0'*len(constraints)), sign_qubits + [flag_qbits[1]])

            for ci in range(len(constraints)):
                a,b,ws = constraints[ci]
                ci_acc_qubits = acc_qbits[sum(n_acc_qbits[:ci]):sum(n_acc_qbits[:ci])+n_acc_qbits[ci]]

                qft = QFT(num_qubits=n_acc_qbits[ci], approximation_degree=m_aqft).to_gate()
                qft_inv = qft.inverse()

                qc.append(qft, ci_acc_qubits)
                qc.append(add(a, n_acc_qbits[ci]), ci_acc_qubits)
                
                # back to x's
                qc.append(add(ws[j], n_acc_qbits[ci]).control(1), [x_qbits[j]] + ci_acc_qubits)
                qc.append(add(-ws[j], n_acc_qbits[ci]).control(1, ctrl_state='0'), [x_qbits[j]] + ci_acc_qubits)

    for ci in range(len(constraints)):
        qft = QFT(num_qubits=n_acc_qbits[ci], approximation_degree=m_aqft).to_gate()
        qft_inv = qft.inverse()

        ws = constraints[ci][2]
        ci_acc_qubits = acc_qbits[sum(n_acc_qbits[:ci]):sum(n_acc_qbits[:ci])+n_acc_qbits[ci]]
        
        for i in range(len(x_qbits)):
            qc.append(add(-ws[i], n_acc_qbits[ci]).control(1), [x_qbits[i]] + ci_acc_qubits)
        qc.append(qft_inv, ci_acc_qubits)

    return qc.to_gate()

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

def depolarazing_noise_model(p):
    noise_model = NoiseModel(BASIS_GATES)

    error_1 = depolarizing_error(p, 1)
    error_2 = depolarizing_error(p, 2)

    noise_model.add_all_qubit_quantum_error(error_1, BASIS_GATES_1)
    noise_model.add_all_qubit_quantum_error(error_2, BASIS_GATES_2)

    return noise_model

def create_noise_model(error, p):
    if error == "phase_flip":
        return phase_flip_noise_model(p)
    elif error == "bit_flip":
        return bit_flip_noise_model(p)
    elif error == "bit_phase_flip":
        return bit_phase_flip_noise_model(p)
    elif error == "depolarizing":
        return depolarazing_noise_model(p)
    else:
        raise Exception(f"No such noise model: {error}")

def run_density_matrix(circuit, simulator):
    result = simulator.run(circuit).result()
    return result.data(0)['density_matrix']

def worker_fn(sim, circuit, metadata):
    print(f"Started {metadata}")
    result = sim.run(circuit).result()
    print(f"Finished {metadata}")
    return (metadata, result)

def metadata_key(metadata):
    return f"{metadata["name"]}-{metadata["p"]}-{metadata["r"]}"

if __name__ == "__main__":
    error = sys.argv[1]
    m_aqft = int(sys.argv[2])

    #c1 = (1, 6, [2,3,2,1])
    #c2 = (1, 7, [2,3,2,1])
    c1 = (0, 2, [1, 1, 1])
    c2 = (0, 4, [2, 1, 1])
    constraints = [c1, c2]
    t = 3

    n_qbits = 3
    x_qbits = list(range(n_qbits))

    r_range = list(range(3,9))
    p_range = [1e-6*(i+1) for i in range(20)]

    state = get_initial_state(constraints, n_qbits)

    ideal_sim = AerSimulator()
    ideal_pass_manager = generate_preset_pass_manager(3, ideal_sim)
    ideal_isa_circuit = ideal_pass_manager.run(ideal_circuit(t, constraints, n_qbits, state))
    ideal_dm = run_density_matrix(ideal_isa_circuit, ideal_sim)
    print("IDEAL - finished")

    # prepare circuits
    base_circuits = {}
    for r in r_range:
        print(f"Transpiling {r}")

        noisy_pass_manager = generate_preset_pass_manager(3, AerSimulator(basis_gates=BASIS_GATES_1 + BASIS_GATES_2))
        sim_base_circuit = sim_circuit(t, r, m_aqft, constraints, n_qbits, state)
        sim_base_circuit.save_density_matrix(qubits=x_qbits)
        sim_isa_circuit = noisy_pass_manager.run(sim_base_circuit)
        print("SIM - finished")

        sim_imp_base_circuit = sim_imp_circuit(t, r, m_aqft, constraints, n_qbits, state)
        sim_imp_base_circuit.save_density_matrix(qubits=x_qbits)
        sim_imp_isa_circuit = noisy_pass_manager.run(sim_imp_base_circuit)
        print("SIM_IMP - finished")

        base_circuits[r] = {"sim": sim_isa_circuit, "sim_imp": sim_imp_isa_circuit}

    # prepare jobs
    jobs = []
    for p in p_range:
        noisy_sim = AerSimulator(noise_model=create_noise_model(error, p), method='density_matrix')

        sim_jobs = []
        for r in r_range:
            sim_jobs.append(({"name": "sim", "p": p, "r": r}, base_circuits[r]["sim"]))
            sim_jobs.append(({"name": "sim_imp", "p": p, "r": r}, base_circuits[r]["sim_imp"]))
        jobs.append((noisy_sim, sim_jobs))

    gates = {r: {"sim": circuits["sim"].count_ops(), "sim_imp": circuits["sim_imp"].count_ops()} for r,circuits in base_circuits.items()}

    results = []
    already_executed = set()
    try:
        results = np.load(f"results_{error}_{m_aqft}.npy", allow_pickle=True).item()["results"]
        for result in results:
            already_executed.add(metadata_key(result["metadata"]))
    except Exception as e:
        print(e)

    def done_callback(future):
        metadata, result = future.result()
        results.append({"metadata": metadata, "results": result})

        data = {
            "ideal_dm": ideal_dm,
            "gates": gates,
            "results": results
        }

        print(f"Saving results {len(results)}")
        np.save(f"results_{error}_{m_aqft}.npy", data)

    

    # execute jobs
    executor = MPIPoolExecutor()
    for sim,sim_jobs in jobs:
        for metadata,circuit in sim_jobs:
            if metadata_key(metadata) in already_executed:
                print(f"Skipped {metadata}")
                continue

            future = executor.submit(worker_fn, sim, circuit, metadata)
            future.add_done_callback(done_callback)

    executor.shutdown()
