"""Synthetic CPU example; no IBM account, dataset, or hardware needed."""
import numpy as np
import torch
from qtcert import certify_online
from qtcert.model import HybridQML

if __name__ == "__main__":
    model = HybridQML(2, 4, 2, 2).double()
    with torch.no_grad():
        model.front.weight.fill_(0.2)
        model.front.bias.fill_(1.5)
        model.head.weight[0].fill_(1.0)
        model.head.weight[1].fill_(-1.0)
        model.head.bias.zero_()
    x = np.array([0.1, 0.2])
    # Synthetic marginal means, consistent with 4096 joint shots.
    z = np.array([0.5, 0.25, 0.5, 0.25])
    for method in ("global_vector","global_margin","local_vector","local_margin"):
        c = certify_online(model,x,z,clean_shots=4096,method=method)
        print(f"{method:16s} label={c.label} radius={c.radius:.6f} abstained={c.abstained}")
