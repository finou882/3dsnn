import torch
from typing import Dict, List, Any
from snn3d.distributed.node import SNNNode

class DistributedSNNRunner:
    """
    Distributed SNN Orchestrator that manages multiple SNN nodes and routes synaptic current packets across nodes.
    """
    def __init__(self):
        self.nodes: Dict[str, SNNNode] = {}
        self.packet_buffer: Dict[str, torch.Tensor] = {} # target_node_id -> accumulated synaptic current

    def add_node(self, node: SNNNode):
        self.nodes[node.node_id] = node

    def step(self, external_inputs: Dict[str, torch.Tensor]) -> Dict[str, Dict[str, Any]]:
        """
        Executes one distributed step across all registered SNN nodes.
        
        Args:
            external_inputs: Dict mapping node_id -> external current tensor (batch_size, num_neurons)
            
        Returns:
            step_outputs: Dict mapping node_id -> node step output
        """
        # Collect incoming currents from packet buffer
        incoming_currents = self.packet_buffer
        self.packet_buffer = {}

        # Run step for each node
        step_outputs = {}
        all_outgoing_currents: Dict[str, torch.Tensor] = {}

        for node_id, node in self.nodes.items():
            ext_i = external_inputs.get(node_id, torch.zeros((1, node.lif_layer.num_neurons), device=node.device))
            buffered_i = incoming_currents.get(node_id, 0.0)
            
            # Combine external input and inter-node synaptic current
            total_ext_i = ext_i + buffered_i
            
            # Incoming spikes for STDP (for simplicity pass all node spikes)
            incoming_spikes = {nid: out["spikes"] for nid, out in step_outputs.items()}

            output = node.step(total_ext_i, incoming_spikes)
            step_outputs[node_id] = output

            # Route outgoing currents
            for target_id, curr in output["outgoing_currents"].items():
                if target_id not in all_outgoing_currents:
                    all_outgoing_currents[target_id] = curr
                else:
                    all_outgoing_currents[target_id] = all_outgoing_currents[target_id] + curr

        # Buffer outgoing currents for next timestep (message passing delay = 1 dt)
        self.packet_buffer = all_outgoing_currents

        return step_outputs
