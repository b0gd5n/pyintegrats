# Train an integrat with TCT (temporal consistency training, "silent ticks") and measure φ_s and Φ
# of every subsystem of the core in every state.
#
# Task: a bit arrives on the first tick, then SILENT_TICKS_QUANTITY ticks follow without input, and on EVERY
# silent tick the output must give that bit. So the bit has to be held by the core itself.
# For φ the input is taken as on a silent tick (the output of the Dense layer for a zero input), and the core
# nodes outside a subsystem are fixed in their state, as in PyPhi.

import csv
import time

import torch

from pyintegrats import Activation, Dense, Integrat

CORE_NODES_QUANTITY = 5
SILENT_TICKS_QUANTITY = 3
EPOCHS_QUANTITY = 1000
BATCH_SIZE = 128
LEARNING_RATE = 0.01
RING_PROBABILITY = 0.999
SEED = 0
PRECISION = "float32"            # "float64" matches PyPhi exactly, "float32" is faster
PARTITION_SCHEME = "all"         # "all" is exact, "bipartitions", "cut_one", "queyranne", "spectral" approximate φ_s
RESULTS_FILE = "results_tct_all_subsystems.csv"

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(SEED)

model = torch.nn.Sequential(
    Dense(1, CORE_NODES_QUANTITY),
    Integrat(CORE_NODES_QUANTITY, activation="probabilistic_sigmoid", initialization="probabilistic_sigmoid_ring",
             ring_probability=RING_PROBABILITY, seed=SEED),
    Activation("sigmoid"),
    Dense(CORE_NODES_QUANTITY, 1),
    Activation("sigmoid")).to(device)
print(model)
print("device", device, "| precision", PRECISION, "| partition scheme", PARTITION_SCHEME)

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

# ---------------------------------------------------------------- TCT training

training_start = time.time()
for epoch in range(EPOCHS_QUANTITY):
    bits = torch.randint(0, 2, (BATCH_SIZE, 1, 1), device=device).to(torch.float32)
    inputs = torch.zeros((BATCH_SIZE, 1 + SILENT_TICKS_QUANTITY, 1), device=device)
    inputs[:, 0:1, :] = bits

    outputs = model(inputs)
    # The loss is on every silent tick, with the same answer on all of them.
    loss = torch.nn.functional.binary_cross_entropy(outputs[:, 1:, :], bits.expand(-1, SILENT_TICKS_QUANTITY, -1))

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 100 == 0 or epoch == EPOCHS_QUANTITY - 1:
        accuracy = ((outputs[:, 1:, :] > 0.5).to(torch.float32)
                    == bits.expand(-1, SILENT_TICKS_QUANTITY, -1)).to(torch.float32).mean()
        print("epoch", epoch, "loss", round(float(loss.detach()), 4), "accuracy on silent ticks",
              round(float(accuracy), 4))
print("training took", round(time.time() - training_start, 1), "s")

# ---------------------------------------------------------------- every subsystem in every state

core = model[1]
with torch.no_grad():
    background_inputs = model[0](torch.zeros((1, 1, 1), device=device))[0, 0]

subsystems = []
for mask in range(1, 2 ** CORE_NODES_QUANTITY):
    subsystem = []
    for node in range(CORE_NODES_QUANTITY):
        if (mask >> node) & 1:
            subsystem.append(node)
    subsystems.append(tuple(subsystem))

rows = []
measuring_start = time.time()
for state_index in range(2 ** CORE_NODES_QUANTITY):
    core_state = []
    state_text = ""
    for node in range(CORE_NODES_QUANTITY):
        core_state.append((state_index >> node) & 1)
        state_text += str(core_state[node])

    state_start = time.time()
    state_rows = []
    for subsystem_index in range(len(subsystems)):
        if not core.is_state_reachable(core_state, background_inputs, subsystems[subsystem_index]):
            continue
        subsystem_text = ""
        for position in range(len(subsystems[subsystem_index])):
            subsystem_text += str(subsystems[subsystem_index][position])

        small_phi_start = time.time()
        small_phi = core.get_small_phi(core_state, background_inputs, precision=PRECISION,
                                       subsystem_nodes=subsystems[subsystem_index], partition_scheme=PARTITION_SCHEME)
        small_phi_time = time.time() - small_phi_start

        big_phi_start = time.time()
        structure = core.get_big_phi(core_state, background_inputs, return_details=True, precision=PRECISION,
                                     subsystem_nodes=subsystems[subsystem_index])
        big_phi_time = time.time() - big_phi_start

        state_rows.append({"state": state_text,
                           "subsystem": subsystem_text,
                           "size": len(subsystems[subsystem_index]),
                           "small_phi": small_phi,
                           "big_phi": structure["big_phi"],
                           "sum_distinctions_phi": structure["sum_distinctions_phi"],
                           "sum_relations_phi": structure["sum_relations_phi"],
                           "distinctions_quantity": structure["number_of_distinctions"],
                           "small_phi_time": small_phi_time,
                           "big_phi_time": big_phi_time})

    if len(state_rows) == 0:
        print("state", state_text, "is unreachable for every subsystem")
        continue
    best_row = state_rows[0]
    for row_index in range(len(state_rows)):
        if state_rows[row_index]["small_phi"] > best_row["small_phi"]:
            best_row = state_rows[row_index]
    print("state", state_text, "in", round(time.time() - state_start, 2), "s | highest phi_s in subsystem",
          best_row["subsystem"], "phi_s", round(best_row["small_phi"], 4), "Phi", round(best_row["big_phi"], 4),
          "distinctions", best_row["distinctions_quantity"])
    for row_index in range(len(state_rows)):
        rows.append(state_rows[row_index])

with open(RESULTS_FILE, "w", newline="", encoding="utf-8") as results_file:
    writer = csv.DictWriter(results_file, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    for row_index in range(len(rows)):
        writer.writerow(rows[row_index])

print()
print("measurements", len(rows), "in", round(time.time() - measuring_start, 1), "s, saved to", RESULTS_FILE)
print("size | measurements | mean phi_s | max phi_s | mean distinctions | phi_s time, s | Phi time, s")
for size in range(1, CORE_NODES_QUANTITY + 1):
    quantity = 0
    sum_small_phi = 0.0
    max_small_phi = 0.0
    sum_distinctions = 0
    sum_small_phi_time = 0.0
    sum_big_phi_time = 0.0
    for row_index in range(len(rows)):
        if rows[row_index]["size"] != size:
            continue
        quantity += 1
        sum_small_phi += rows[row_index]["small_phi"]
        max_small_phi = max(max_small_phi, rows[row_index]["small_phi"])
        sum_distinctions += rows[row_index]["distinctions_quantity"]
        sum_small_phi_time += rows[row_index]["small_phi_time"]
        sum_big_phi_time += rows[row_index]["big_phi_time"]
    if quantity == 0:
        continue
    print(size, "|", quantity, "|", round(sum_small_phi / quantity, 4), "|", round(max_small_phi, 4), "|",
          round(sum_distinctions / quantity, 2), "|", round(sum_small_phi_time, 2), "|", round(sum_big_phi_time, 2))
