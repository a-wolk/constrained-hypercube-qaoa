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

CIRCUITS = ["standard_par", "standard_seq", "modified"]
DEBUG = None #init with cli argument

def calc_num_required_acc_qbits(constraint):
    a, b, ws = constraint
    max_v = sum(ws)
    min_v = -(b + 1)

    pos_r_qbits = math.floor(math.log2(max_v+1)) + 2
    neg_r_qbits = math.floor(math.log2(abs(min_v))) + 2

    return max(pos_r_qbits, neg_r_qbits)

def add(k, y_nq):
    qc = QuantumCircuit(y_nq, name="add")
    for i in range(y_nq):
        qc.rz(k * np.pi / (2**i), y_nq - i - 1)
    return qc.to_gate()

def Lp_j(constraint, j, ly_nq):
    qc = QuantumCircuit(ly_nq, name="Lp_j")
    lys = list(range(ly_nq))

    _,_,ws = constraint
    l_j = ws[j]
    
    qc.append(add(l_j, ly_nq), lys)

    return qc.to_gate()   

def Lm_j(constraint, j, ly_nq):
    qc = QuantumCircuit(ly_nq, name="Lm_j")
    lys = list(range(ly_nq))

    _,_,ws = constraint
    l_j = ws[j]

    qc.append(add(-l_j, ly_nq), lys)

    return qc.to_gate()

def C(constraint, y_nq, ly_nq):
    a,b,_ = constraint

    qc = QuantumCircuit(y_nq + ly_nq + 2, name="C")
    ys = list(range(y_nq))
    flag = list(range(y_nq, y_nq + 2))
    lys = list(range(y_nq + 2, y_nq + 2 + ly_nq))

    qft = QFT(num_qubits=ly_nq).to_gate()
    qft_inv = qft.inverse()

    qc.append(add(-(b+1), ly_nq), lys)
    qc.append(qft_inv, lys)

    qc.cx(lys[ly_nq-1], flag[0])

    qc.append(qft, lys)
    qc.append(add((b+1)-a, ly_nq), lys)
    qc.append(qft_inv, lys)
    
    qc.cx(lys[ly_nq-1], flag[1], ctrl_state='0')

    qc.append(qft, lys)
    qc.append(add(a, ly_nq), lys)

    # qc.mcx(ancilla, flag[0], ctrl_state='11')

    # qc.cx(lys[ly_nq-1], ancilla[1], ctrl_state='0')

    # qc.append(qft, lys)
    # qc.append(add(a-(b+1), ly_nq), lys)
    # qc.append(qft_inv, lys)
    
    # qc.cx(lys[ly_nq-1], ancilla[0])

    # qc.append(qft, lys)
    # qc.append(add(b+1, ly_nq), lys)

    return qc.to_gate()

def L(constraint, y_nq, ly_nq):
    _,_,ws = constraint

    qc = QuantumCircuit(y_nq + ly_nq, name="L")
    ys = list(range(y_nq))
    lys = list(range(y_nq, y_nq + ly_nq))

    qft = QFT(num_qubits=ly_nq).to_gate()

    qc.append(qft, lys)
    for j in range(y_nq):
        qc.append(Lp_j(constraint, j, ly_nq).control(1), [ys[j]] + lys)

    return qc.to_gate()

def V(constraint, y_nq, ly_nq):
    qc = QuantumCircuit(y_nq + 2 + ly_nq, name="V")
    ys = list(range(y_nq))
    flag = list(range(y_nq, y_nq + 2))
    lys = list(range(y_nq + 2, y_nq + 2 + ly_nq))

    qc.append(L(constraint, y_nq, ly_nq), ys + lys)
    qc.append(C(constraint, y_nq, ly_nq), ys + flag + lys)
    qc.append(L(constraint, y_nq, ly_nq).inverse(), ys + lys)

    return qc.to_gate()

def N_j_seq(constraints, j, y_nq, ly_nqs):
    qc = QuantumCircuit(y_nq + 2*len(constraints) + max(ly_nqs), name="N_j_seq")
    ys = list(range(y_nq))
    flag = list(range(y_nq, y_nq + 2*len(constraints)))
    ly = list(range(y_nq + 2*len(constraints), y_nq + 2*len(constraints) + max(ly_nqs)))

    qc.x(ys[j])
    for i,constraint in enumerate(constraints):
        qc.append(V(constraint, y_nq, ly_nqs[i]), ys + flag[2*i:2*(i+1)] + ly[:ly_nqs[i]])
    qc.x(ys[j])

    return qc.to_gate()

def standard_seq(t, r, constraints, y_nq):
    print("SEQ")
    ly_nqs = [calc_num_required_acc_qbits(constraint) for constraint in constraints]

    ys = list(range(y_nq))[::-1]
    flag = list(range(y_nq, y_nq + 2*len(constraints)))
    ancilla = list(range(y_nq + 2*len(constraints), y_nq + 2*len(constraints) + max(ly_nqs)))

    qc = QuantumCircuit(y_nq + 2*len(constraints) + max(ly_nqs), name="standard_seq")

    trotter = list(range(y_nq)) + list(range(y_nq-1, -1, -1))
    for _ in range(r):
        for j in trotter:
            qc.append(N_j_seq(constraints, j, y_nq, ly_nqs), ys + flag + ancilla)
            qc.append(RXGate(t/r).control(len(flag)), flag + [ys[j]])
            qc.append(N_j_seq(constraints, j, y_nq, ly_nqs).inverse(), ys + flag + ancilla)

    return qc.to_gate()

def Cp(constraints, y_nq, ly_nqs):
    qc = QuantumCircuit(y_nq + sum(ly_nqs) + 2, name="Cp")
    ys = list(range(y_nq))
    lys = [list(range(y_nq + sum(ly_nqs[:i]), y_nq + sum(ly_nqs[:i]) + ly_nq)) for i,ly_nq in enumerate(ly_nqs)]
    flag = list(range(y_nq + sum(ly_nqs), y_nq + sum(ly_nqs) + 2))

    qfts = [QFT(num_qubits=ly_nq).to_gate() for ly_nq in ly_nqs]

    for i,constraint in enumerate(constraints):
        a,b,_ = constraint
        qc.append(add(-(b+1), ly_nqs[i]), lys[i])
        qc.append(qfts[i].inverse(), lys[i])

    qc.mcx(list(map(lambda ly: ly[-1], lys)), flag[0])

    for i,constraint in enumerate(constraints):
        a,b,_ = constraint
        qc.append(qfts[i], lys[i])
        qc.append(add((b+1)-a, ly_nqs[i]), lys[i])
        qc.append(qfts[i].inverse(), lys[i])
    
    qc.mcx(list(map(lambda ly: ly[-1], lys)), flag[1], ctrl_state=('0' * len(constraints)))

    for i,constraint in enumerate(constraints):
        a,b,_ = constraint
        qc.append(qfts[i], lys[i])
        qc.append(add(a, ly_nqs[i]), lys[i])

    return qc.to_gate()

def V_par(constraints, y_nq, ly_nqs):
    qc = QuantumCircuit(y_nq + sum(ly_nqs) + 2, name="V_par")
    ys = list(range(y_nq))
    lys = [list(range(y_nq + sum(ly_nqs[:i]), y_nq + sum(ly_nqs[:i]) + ly_nq)) for i,ly_nq in enumerate(ly_nqs)]
    flag = list(range(y_nq + sum(ly_nqs), y_nq + sum(ly_nqs) + 2))

    for i,constraint in enumerate(constraints):
        qc.append(L(constraint, y_nq, ly_nqs[i]), ys + lys[i])
    qc.append(Cp(constraints, y_nq, ly_nqs), ys + sum(lys, start=[]) + flag)
    for i,constraint in enumerate(constraints):
        qc.append(L(constraint, y_nq, ly_nqs[i]).inverse(), ys + lys[i])

    return qc.to_gate()

def N_j_par(constraints, j, y_nq, ly_nqs):
    qc = QuantumCircuit(y_nq + sum(ly_nqs) + 2, name="N_j_par")
    ys = list(range(y_nq))
    lys = [list(range(y_nq + sum(ly_nqs[:i]), y_nq + sum(ly_nqs[:i]) + ly_nq)) for i,ly_nq in enumerate(ly_nqs)]
    flag = list(range(y_nq + sum(ly_nqs), y_nq + sum(ly_nqs) + 2))

    qc.x(ys[j])
    qc.append(V_par(constraints, y_nq, ly_nqs), ys + sum(lys, start=[]) + flag)
    qc.x(ys[j])

    return qc.to_gate()

def standard_par(t, r, constraints, y_nq):
    print("PAR")
    ly_nqs = [calc_num_required_acc_qbits(constraint) for constraint in constraints]

    ys = list(range(y_nq))[::-1]
    lys = list(range(y_nq, y_nq + sum(ly_nqs)))
    flag = list(range(y_nq + sum(ly_nqs), y_nq + sum(ly_nqs) + 2))

    qc = QuantumCircuit(y_nq + sum(ly_nqs) + 2, name="standard_par")

    trotter = list(range(y_nq)) + list(range(y_nq-1, -1, -1))
    for _ in range(r):
        for j in trotter:
            qc.append(N_j_par(constraints, j, y_nq, ly_nqs), ys + lys + flag)
            qc.append(RXGate(t/r).control(len(flag)), flag + [ys[j]])
            qc.append(N_j_par(constraints, j, y_nq, ly_nqs).inverse(), ys + lys + flag)

    return qc.to_gate()

def Vp(constraints, y_nq, ly_nqs):
    qc = QuantumCircuit(y_nq + sum(ly_nqs) + 2, name="Vp")
    ys = list(range(y_nq))
    lys = [list(range(y_nq + sum(ly_nqs[:i]), y_nq + sum(ly_nqs[:i]) + ly_nq)) for i,ly_nq in enumerate(ly_nqs)]
    flag = list(range(y_nq + sum(ly_nqs), y_nq + sum(ly_nqs) + 2))

    qc.append(Cp(constraints, y_nq, ly_nqs), ys + sum(lys, start=[]) + flag)

    return qc.to_gate()

def Np_j(constraints, j, y_nq, ly_nqs):
    qc = QuantumCircuit(y_nq + sum(ly_nqs) + 2, name="Np_j")
    ys = list(range(y_nq))
    lys = [list(range(y_nq + sum(ly_nqs[:i]), y_nq + sum(ly_nqs[:i]) + ly_nq)) for i,ly_nq in enumerate(ly_nqs)]
    flag = list(range(y_nq + sum(ly_nqs), y_nq + sum(ly_nqs) + 2))

    qc.x(ys[j])
    for i,constraint in enumerate(constraints):
        qc.append(Lp_j(constraint, j, ly_nqs[i]).control(1, ctrl_state='1'), [ys[j]] + lys[i])
        qc.append(Lm_j(constraint, j, ly_nqs[i]).control(1, ctrl_state='0'), [ys[j]] + lys[i])
    
    qc.append(Vp(constraints, y_nq, ly_nqs), ys + sum(lys, start=[]) + flag)
    
    for i,constraint in enumerate(constraints):
        qc.append(Lp_j(constraint, j, ly_nqs[i]).control(1, ctrl_state='0'), [ys[j]] + lys[i])
        qc.append(Lm_j(constraint, j, ly_nqs[i]).control(1, ctrl_state='1'), [ys[j]] + lys[i])

    qc.x(ys[j])

    return qc.to_gate()

def modified(t, r, constraints, y_nq):
    ly_nqs = [calc_num_required_acc_qbits(constraint) for constraint in constraints]

    ys = list(range(y_nq))[::-1]
    lys = [list(range(y_nq + sum(ly_nqs[:i]), y_nq + sum(ly_nqs[:i]) + ly_nq)) for i,ly_nq in enumerate(ly_nqs)]
    flag = list(range(y_nq + sum(ly_nqs), y_nq + sum(ly_nqs) + 2))

    qc = QuantumCircuit(y_nq + sum(ly_nqs) + 2, name="modified")

    trotter = list(range(y_nq)) + list(range(y_nq-1, -1, -1))

    for i,constraint in enumerate(constraints):
        qc.append(L(constraint, y_nq, ly_nqs[i]), ys + lys[i])
    for _ in range(r):
        for j in trotter:
            qc.append(Np_j(constraints, j, y_nq, ly_nqs), ys + sum(lys, start=[]) + flag)
            
            for i,constraint in enumerate(constraints):
                qc.append(Lm_j(constraint, j, ly_nqs[i]).control(1, ctrl_state='1'), [ys[j]] + lys[i])
            qc.append(RXGate(t/r).control(2), flag + [ys[j]])
            for i,constraint in enumerate(constraints):
                qc.append(Lp_j(constraint, j, ly_nqs[i]).control(1, ctrl_state='1'), [ys[j]] + lys[i])
            
            qc.append(Np_j(constraints, j, y_nq, ly_nqs).inverse(), ys + sum(lys, start=[]) + flag)
    for i,constraint in enumerate(constraints):
        qc.append(L(constraint, y_nq, ly_nqs[i]).inverse(), ys + lys[i])

    return qc.to_instruction()

def ideal_circuit(t, constraints, y_nq, state):
    def between(a, x, b):
        return a <= x and x <= b
    constraint_func = lambda x: all([between(constraint[0], sum([constraint[2][i]*int(v) for i,v in enumerate(bin(x)[2:].zfill(y_nq))]), constraint[1]) for constraint in constraints])
    feasible_solutions = [i for i in range(2**y_nq) if constraint_func(i)]
    matrix = np.zeros((2**y_nq, 2**y_nq))
    for i in feasible_solutions:
        for pos in range(y_nq):
            is_zero = ((i >> pos) & 1) == 0
            j = i + (2**pos if is_zero else -2**pos)
            if j in feasible_solutions:
                matrix[i, j] = 1
                matrix[j, i] = 1
    
    x_qbits = list(range(y_nq))

    qc = QuantumCircuit(y_nq)
    qc.append(StatePreparation(state), x_qbits)
    qc.append(HamiltonianGate(matrix, t), x_qbits)
    qc.save_density_matrix()

    return qc

def sim_standard_seq_circuit(t, r, constraints, y_nq, state):
    ly_nqs = [calc_num_required_acc_qbits(constraint) for constraint in constraints]

    ys = list(range(y_nq))
    ancilla = list(range(y_nq, y_nq + max(ly_nqs) + 2*len(constraints)))

    qc = QuantumCircuit(y_nq + max(ly_nqs) + 2*len(constraints))
    qc.append(StatePreparation(state), ys)
    qc.append(standard_seq(t, r, constraints, y_nq), ys + ancilla)

    return qc

def sim_standard_par_circuit(t, r, constraints, y_nq, state):
    ly_nqs = [calc_num_required_acc_qbits(constraint) for constraint in constraints]

    ys = list(range(y_nq))
    ancilla = list(range(y_nq, y_nq + sum(ly_nqs) + 2))

    qc = QuantumCircuit(y_nq + sum(ly_nqs) + 2)
    qc.append(StatePreparation(state), ys)
    qc.append(standard_par(t, r, constraints, y_nq), ys + ancilla)

    return qc

def sim_modified_circuit(t, r, constraints, y_nq, state):
    ly_nqs = [calc_num_required_acc_qbits(constraint) for constraint in constraints]

    ys = list(range(y_nq))
    ancilla = list(range(y_nq, y_nq + sum(ly_nqs) + 2))

    qc = QuantumCircuit(y_nq + sum(ly_nqs) + 2)
    qc.append(StatePreparation(state), ys)
    qc.append(modified(t, r, constraints, y_nq), ys + ancilla)

    return qc

def get_initial_state(constraints, y_nq):
    def between(a, x, b):
        return a <= x and x <= b
    constraint_func = lambda x: all([between(constraint[0], sum([constraint[2][i]*int(v) for i,v in enumerate(bin(x)[2:].zfill(y_nq))]), constraint[1]) for constraint in constraints])
    feasible_solutions = np.array([1 if constraint_func(i) else 0 for i in range(2**y_nq)])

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

def prepare_circuit(name, pass_manager, qubits, circuit_fn, *params):
    circuit = circuit_fn(*params)
    circuit.save_density_matrix(qubits=qubits)
    isa_circuit = pass_manager.run(circuit)
    isa_circuit.name = name
    return isa_circuit   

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

    parser.add_argument("-run", help="Circuits to run", type=str, action="append")

    parser.add_argument("-output", help="Output filename", type=str, default="sim")

    parser.add_argument("--debug", help="Collect debug information", action="store_true")

    return parser

if __name__ == "__main__":
    parser = arg_parser()
    args = parser.parse_args()

    y_nq = args.nQubits
    t = args.t

    noise = args.noise
    noiseParams = args.noiseParams

    r = args.r

    constraints = args.constraint

    simMethod = args.simMethod
    selected_circuits = args.run

    OUTPUT_NAME = args.output

    DEBUG = args.debug

    selected_circuits = set(selected_circuits) & set(CIRCUITS)
    if len(selected_circuits) == 0:
        exit(0)

    x_qbits = list(range(y_nq))
    state = get_initial_state(constraints, y_nq)

    ideal_sim = AerSimulator()
    ideal_pass_manager = generate_preset_pass_manager(3, ideal_sim)
    ideal_isa_circuit = ideal_pass_manager.run(ideal_circuit(t, constraints, y_nq, state))
    ideal_dm = run_density_matrix(ideal_isa_circuit, ideal_sim)
    print("IDEAL - finished")

    # prepare circuits
    base_circuits = {}
    print(f"Transpiling")

    noisy_pass_manager = generate_preset_pass_manager(3, AerSimulator(basis_gates=BASIS_GATES_1 + BASIS_GATES_2))
    for name in selected_circuits:
        base_circuits[name] = prepare_circuit(name, noisy_pass_manager, x_qbits, eval(f"sim_{name}_circuit"), t, r, constraints, y_nq, state)
        print(f"{name} - finished")

    metadata = {}
    jobs = []
    noisy_sim = AerSimulator(noise_model=create_noise_model(noise, *noiseParams), method=simMethod)
    for name in selected_circuits:
        gates = base_circuits[name].count_ops()
        size = base_circuits[name].size()
        depth = base_circuits[name].depth()
        width = base_circuits[name].width()
        metadata[name] = {"name": name, "noise": noise, "noiseParams": noiseParams, "r": r, "gates": gates, "size": size, "depth": depth, "width": width}
        jobs.append(base_circuits[name])

    print("Starting")
    results = noisy_sim.run(jobs).result().to_dict()["results"]
    print("Finished")

    data = {
        "ideal_dm": ideal_dm,
        "metadata": metadata,
        "results": {}
    }
    for result in results:
        name = result["header"]["name"]
        data["results"][name] = result

    print("Saving results")
    np.save(f"{OUTPUT_NAME}.npy", data)
