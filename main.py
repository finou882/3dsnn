import torch
import sys
import os

# Add src to path for direct execution
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from snn3d.distributed.node import SNNNode
from snn3d.distributed.runner import DistributedSNNRunner

def main():
    print("=== Initializing Distributed 3DSNN Framework ===")

    # 1. Create SNN Nodes with 3D Spatial Topologies
    grid_shape = (4, 4, 4) # 64 neurons per node
    node_alpha = SNNNode(node_id="Alpha_3D", grid_shape=grid_shape)
    node_beta = SNNNode(node_id="Beta_3D", grid_shape=grid_shape)

    # 2. Connect Nodes using 3D Spatial Distance Synapses
    print("Connecting Alpha_3D -> Beta_3D with 3D distance-based STDP synapses...")
    node_alpha.connect_to(node_beta, sigma=2.5, max_weight=0.8)

    # 3. Create Distributed Runner
    runner = DistributedSNNRunner()
    runner.add_node(node_alpha)
    runner.add_node(node_beta)

    # 4. Run Distributed Simulation
    num_steps = 50
    print(f"Running simulation for {num_steps} timesteps...")

    spike_counts = {"Alpha_3D": 0, "Beta_3D": 0}

    for t in range(num_steps):
        # Inject external pulse into Alpha_3D for first 10 timesteps
        ext_alpha = torch.zeros((1, node_alpha.lif_layer.num_neurons))
        if t < 10:
            ext_alpha[:, :10] = 20.0 # Stimulate first 10 neurons

        external_inputs = {"Alpha_3D": ext_alpha}

        # Step distributed runner
        outputs = runner.step(external_inputs)

        # Count spikes
        for nid, out in outputs.items():
            spike_counts[nid] += out["spikes"].sum().item()

    print("\n=== Simulation Finished Successfully ===")
    print(f"Total Spikes Generated:")
    for nid, count in spike_counts.items():
        print(f"  - Node [{nid}]: {int(count)} spikes")

if __name__ == "__main__":
    main()
