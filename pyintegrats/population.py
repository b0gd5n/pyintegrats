"""Train many small models of the same shape at once on the GPU.

A study often trains hundreds of tiny integrats. One at a time the GPU is mostly idle, so ``Population`` stacks
the parameters of several models with ``torch.func.stack_module_state`` and runs them together with
``torch.vmap``. Every member keeps its own weights, its own random samples and its own optimizer state.

    models = []
    for seed in range(8):
        models.append(torch.nn.Sequential(Dense(1, 4), Integrat(4, seed=seed), Activation("sigmoid"), Dense(4, 1)))
    population = Population(models).to("cuda")
    optimizer = torch.optim.AdamW(population.parameters(), lr=1e-3)

    outputs = population(inputs)              # inputs (members, batch, time, features)
    ...
    model = population.member(3)              # an ordinary model with the current weights of member 3
"""

import copy

import torch


class Population(torch.nn.Module):
    """Several models with the same architecture, run in parallel with ``torch.vmap``."""

    def __init__(self, models):
        super().__init__()
        if len(models) == 0:
            raise ValueError("a population needs at least one model")
        parameters, buffers = torch.func.stack_module_state(models)
        self.parameter_names = list(parameters.keys())
        self.buffer_names = list(buffers.keys())
        self.stacked_parameters = torch.nn.ParameterDict()
        for name_index in range(len(self.parameter_names)):
            self.stacked_parameters[self.parameter_names[name_index].replace(".", "__")] = torch.nn.Parameter(
                parameters[self.parameter_names[name_index]].detach().clone())
        for name_index in range(len(self.buffer_names)):
            self.register_buffer("stacked_buffer__" + self.buffer_names[name_index].replace(".", "__"),
                                 buffers[self.buffer_names[name_index]].detach().clone())
        # The members themselves are kept outside the module tree so their parameters are not trained twice.
        self.members = models
        self.base_model = [copy.deepcopy(models[0]).to("meta")]

    def __len__(self):
        return len(self.members)

    def stacked(self, name):
        """The stacked tensor of a parameter or buffer, first axis = member. ``name`` as in ``state_dict``."""
        if name in self.parameter_names:
            return self.stacked_parameters[name.replace(".", "__")]
        return getattr(self, "stacked_buffer__" + name.replace(".", "__"))

    def named_stacked_parameters(self):
        """Pairs (name as in the members' ``state_dict``, stacked parameter). Useful for optimizer groups."""
        pairs = []
        for name_index in range(len(self.parameter_names)):
            pairs.append((self.parameter_names[name_index],
                          self.stacked_parameters[self.parameter_names[name_index].replace(".", "__")]))
        return pairs

    def forward(self, inputs):
        """Run every member on its own inputs. ``inputs`` has the member axis first."""
        parameters = {}
        for name_index in range(len(self.parameter_names)):
            parameters[self.parameter_names[name_index]] = self.stacked(self.parameter_names[name_index])
        buffers = {}
        for name_index in range(len(self.buffer_names)):
            buffers[self.buffer_names[name_index]] = self.stacked(self.buffer_names[name_index])

        base_model = self.base_model[0]

        def run_member(member_parameters, member_buffers, member_inputs):
            return torch.func.functional_call(base_model, (member_parameters, member_buffers), (member_inputs,))

        return torch.vmap(run_member, randomness="different")(parameters, buffers, inputs)

    @torch.no_grad()
    def member(self, member_index):
        """The model of one member with the current stacked weights copied into it (on the population's device)."""
        model = self.members[member_index]
        device = self.stacked(self.parameter_names[0]).device
        model.to(device)
        state = model.state_dict()
        for name_index in range(len(self.parameter_names)):
            state[self.parameter_names[name_index]].copy_(self.stacked(self.parameter_names[name_index])[member_index])
        for name_index in range(len(self.buffer_names)):
            state[self.buffer_names[name_index]].copy_(self.stacked(self.buffer_names[name_index])[member_index])
        return model

    @torch.no_grad()
    def load_member(self, member_index):
        """Copy the weights of a member model back into the stack (after changing the model directly)."""
        state = self.members[member_index].state_dict()
        for name_index in range(len(self.parameter_names)):
            self.stacked(self.parameter_names[name_index])[member_index].copy_(state[self.parameter_names[name_index]])
        for name_index in range(len(self.buffer_names)):
            self.stacked(self.buffer_names[name_index])[member_index].copy_(state[self.buffer_names[name_index]])
