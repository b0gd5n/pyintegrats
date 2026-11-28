# The smallest PyIntegrats example.
# Model: Dense Integrat Activation Dense Activation.
# Task (1-back): output the bit that came in on the previous tick. At the end φ_s and Φ of the core are measured.

import torch

from pyintegrats import Activation, Dense, Integrat

device = "cuda" if torch.cuda.is_available() else "cpu"

model = torch.nn.Sequential(
    Dense(1, 4),
    Integrat(4, activation="probabilistic_sigmoid", initialization="probabilistic_sigmoid_ring",
             ring_probability=0.999, seed=0),
    Activation("sigmoid"),
    Dense(4, 1),
    Activation("sigmoid")).to(device)
print(model)

optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

for epoch in range(1500):
    inputs = torch.randint(0, 2, (64, 20, 1), device=device).to(torch.float32)
    targets = torch.zeros_like(inputs)
    targets[:, 1:, :] = inputs[:, :-1, :]

    outputs = model(inputs)
    loss = torch.nn.functional.binary_cross_entropy(outputs[:, 1:, :], targets[:, 1:, :])

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 100 == 0:
        accuracy = ((outputs[:, 1:, :] > 0.5).to(torch.float32) == targets[:, 1:, :]).to(torch.float32).mean()
        print("epoch", epoch, "loss", round(float(loss.detach()), 4), "accuracy", round(float(accuracy), 4))

with torch.no_grad():
    inputs = torch.randint(0, 2, (1, 20, 1), device=device).to(torch.float32)
    model(inputs)
    core = model[1]
    core_state = core.last_states[0, -1]
    background_inputs = model[0](inputs)[0, -1]

    system = core.get_small_phi(core_state, background_inputs, return_details=True)
    structure = core.get_big_phi(core_state, background_inputs, return_details=True)
    print("core state", core.binary_core_state(core_state))
    print("phi_s", round(system["phi"], 4), "| MIP", system["mip_text"])
    print("Phi", round(structure["big_phi"], 4), "| distinctions", structure["number_of_distinctions"],
          "| sum of distinction phi", round(structure["sum_distinctions_phi"], 4),
          "| sum of relation phi", round(structure["sum_relations_phi"], 4))
