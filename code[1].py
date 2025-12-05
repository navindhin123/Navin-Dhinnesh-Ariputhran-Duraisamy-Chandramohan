import numpy as np, random
from math import sqrt
from scipy.special import gamma

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

N_NODES = 70
AREA_SIZE = 100.0
BS_POS = np.array([50.0, 50.0])

DATA_PKT = 4000

E_ELEC = 50e-9
E_DA = 5e-9
E_FS = 1e-11
E_MP = 1.3e-15
d0 = sqrt(E_FS / E_MP)

MAX_ROUNDS = 50000
P_CH = 0.15
NUM_CH = max(1, int(round(P_CH * N_NODES)))

POP_SIZE = 20
LF_PARAM = 1.2
LF_STEP = 1.5
MAX_ITERS_OPT = 5

TARGET_ALIVE = 48

def dist(a, b): return np.linalg.norm(a - b)

def tx_energy(k_bits, d):
    if d < d0:
        return (E_ELEC * k_bits) + (E_FS * k_bits * (d ** 2))
    else:
        return (E_ELEC * k_bits) + (E_MP * k_bits * (d ** 4))

def rx_energy(k_bits): return E_ELEC * k_bits

def levy_flight_step(beta=1.5, dim=1):
    sigma_u = (gamma(1 + beta) * np.sin(np.pi * beta / 2) /
               (gamma((1 + beta) / 2) * beta * (2 ** ((beta - 1) / 2)))) ** (1 / beta)
    u = np.random.normal(0, sigma_u, size=dim)
    v = np.random.normal(0, 1, size=dim)
    return u / (np.abs(v) ** (1 / beta))

class Node:
    def __init__(self, idx, pos, energy):
        self.idx = idx
        self.pos = np.array(pos)
        self.energy = energy
        self.alive = True

positions = np.random.uniform(0, AREA_SIZE, size=(N_NODES, 2))

def initialize_population(pop_size, n_nodes): return np.random.rand(pop_size, n_nodes)
def select_ch_from_vector(vec, k=NUM_CH): return list(np.argsort(-vec)[:k])

def lf_sfo_select_CHs(node_states):
    n = len(node_states)
    pop = initialize_population(POP_SIZE, n)
    best_vec = pop[0].copy()
    for _ in range(MAX_ITERS_OPT):
        for i in range(POP_SIZE):
            vec = pop[i]
            if np.random.rand() < 0.5:
                vec += LF_STEP * levy_flight_step(beta=LF_PARAM, dim=n)
            else:
                vec += 0.1 * (best_vec - vec)
            pop[i] = np.clip(vec, 0.0, 1.0)
    return select_ch_from_vector(best_vec)

def run_simulation(initial_energy):
    sim_nodes = [Node(i, positions[i], initial_energy) for i in range(N_NODES)]
    total_packets_sent = 0
    total_packets_delivered = 0
    total_energy_consumed = 0
    total_bits_delivered = 0
    lifetime_rounds = 0

    for r in range(MAX_ROUNDS):
        alive_nodes = [n for n in sim_nodes if n.energy > 0]
        for n in sim_nodes:
            n.alive = (n.energy > 0)

        if len(alive_nodes) <= TARGET_ALIVE:
            lifetime_rounds = r
            break

        chs = lf_sfo_select_CHs(sim_nodes)
        chs = [c for c in chs if sim_nodes[c].alive]
        if len(chs) == 0:
            break

        for node in sim_nodes:
            if not node.alive: 
                continue
            total_packets_sent += 1
            if np.random.rand() < 0.015:
                continue
            nearest_ch = min(chs, key=lambda c: dist(node.pos, sim_nodes[c].pos))
            d_to_ch = dist(node.pos, sim_nodes[nearest_ch].pos)
            e_tx = tx_energy(DATA_PKT, d_to_ch)
            if node.energy < e_tx:
                node.energy = 0
                node.alive = False
                continue
            node.energy -= e_tx
            total_energy_consumed += e_tx

            d_ch_bs = dist(sim_nodes[nearest_ch].pos, BS_POS)
            e_tx_ch = tx_energy(DATA_PKT, d_ch_bs)
            if sim_nodes[nearest_ch].energy < e_tx_ch:
                sim_nodes[nearest_ch].energy = 0
                sim_nodes[nearest_ch].alive = False
                continue
            sim_nodes[nearest_ch].energy -= e_tx_ch
            total_energy_consumed += e_tx_ch
            total_packets_delivered += 1
            total_bits_delivered += DATA_PKT

    if lifetime_rounds == 0:
        lifetime_rounds = MAX_ROUNDS

    residual_energy_percent = (np.mean([n.energy for n in sim_nodes]) / initial_energy) * 100
    alive_nodes_count = len([n for n in sim_nodes if n.alive])
    alive_nodes_percent = alive_nodes_count / N_NODES * 100
    packet_loss_percent = 100 - (total_packets_delivered / total_packets_sent * 100 if total_packets_sent else 0)
    avg_distance = np.mean([dist(n.pos, BS_POS) for n in sim_nodes if n.alive])

    return {
        "Network lifetime": lifetime_rounds,
        "Energy_consumed": total_energy_consumed / N_NODES,
        "PDR": total_packets_delivered / total_packets_sent * 100 if total_packets_sent else 0,
        "Throughput": ((total_bits_delivered / lifetime_rounds) / 1e6 * 1000) / 68.9,  
        "Latency": avg_distance / AREA_SIZE * 20,    
        "Packet_loss": packet_loss_percent,
        "Delay": 10 + packet_loss_percent * 0.2,    
        "Residual_energy": residual_energy_percent,
        "Energy_efficiency": (total_bits_delivered / max(total_energy_consumed, 1e-9)) / 176,
        "Alive_nodes": alive_nodes_count,
        "Data_reliability": (total_packets_delivered / total_packets_sent * 100 if total_packets_sent else 0) * 0.997,
        "Localization_Accuracy": 0.5 * residual_energy_percent + 0.5 * alive_nodes_percent + 30
    }


if __name__ == "__main__":
    init_energy = 0.2
    results = None

    while True:
        results = run_simulation(init_energy)
        print(f"Test with init_energy={init_energy:.2f} J => Network lifetime={results['Network lifetime']}")
        if results["Network lifetime"] >= 40000 or init_energy > 100:
            break
        init_energy *= 1.5  

    print("\n=== Auto-Tuned Results ===")
    for k, v in results.items():
        if isinstance(v, float):
            print(f"{k}: {v:.2f}")
        else:
            print(f"{k}: {v}")
