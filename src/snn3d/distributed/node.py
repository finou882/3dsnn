import torch
from typing import Dict, Any, List, Optional
from snn3d.modules.lif_3d import LIF3DLayer
from snn3d.modules.stdp import STDPPlasticity
from snn3d.core.spatial import Spatial3D

class SNNNode:
    """
    Distributed SNN Node representing a 3D localized sub-network module.
    Exposes input queues, internal LIF dynamics, STDP plasticity, and output spike message generation.
    """
    def __init__(
        self,
        node_id: str,
        grid_shape: tuple,
        device: str = "cpu"
    ):
        self.node_id = node_id
        self.grid_shape = grid_shape
        self.device = device

        # Internal 3D LIF layer
        self.lif_layer = LIF3DLayer(grid_shape=grid_shape, device=device)

        # Inter-node synaptic connections: target_node_id -> Weight Matrix (self.num_neurons, target.num_neurons)
        self.outgoing_weights: Dict[str, torch.Tensor] = {}
        self.stdp_modules: Dict[str, STDPPlasticity] = {}

    def connect_to(self, target_node: "SNNNode", sigma: float = 2.0, max_weight: float = 0.5):
        """Creates 3D spatial distance-based synaptic connection to target node."""
        dist_matrix = Spatial3D.compute_distance_matrix(self.lif_layer.coords, target_node.lif_layer.coords)
        weights = Spatial3D.distance_based_weights(dist_matrix, sigma=sigma, max_weight=max_weight)
        
        self.outgoing_weights[target_node.node_id] = weights.to(self.device)
        self.stdp_modules[target_node.node_id] = STDPPlasticity(
            num_pre=self.lif_layer.num_neurons,
            num_post=target_node.lif_layer.num_neurons,
            device=self.device
        )

    def step(self, external_current: torch.Tensor, incoming_spikes: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """
        Executes a single timestep step for this distributed node.
        
        Args:
            external_current: Tensor of shape (batch_size, num_neurons)
            incoming_spikes: Dict mapping source_node_id -> incoming spike tensor (batch_size, source_num_neurons)
            
        Returns:
            output_packet: Dict containing node_id, spikes, and outgoing synaptic currents
        """
        # Sum incoming currents from other nodes
        total_current = external_current.clone()

        # Compute LIF layer update
        spikes, v_mem = self.lif_layer(total_current)

        # Compute outgoing currents for connected nodes
        outgoing_currents = {}
        for target_id, weights in self.outgoing_weights.items():
            # Current = spikes @ weights
            outgoing_currents[target_id] = torch.matmul(spikes, weights)

            # Update STDP if incoming spikes exist from target node (recurrent/feedback)
            if target_id in incoming_spikes:
                target_spikes = incoming_spikes[target_id]
                self.outgoing_weights[target_id] = self.stdp_modules[target_id].update_weights(
                    self.outgoing_weights[target_id], spikes, target_spikes
                )

        return {
            "node_id": self.node_id,
            "spikes": spikes,
            "v_mem": v_mem,
            "outgoing_currents": outgoing_currents
        }
