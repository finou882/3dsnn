import torch
import torch.nn as nn
from typing import Tuple, Optional
from snn3d.core.spatial import Spatial3D

class LIF3DLayer(nn.Module):
    """
    3D Spatial Leaky Integrate-and-Fire (LIF) Neuron Layer.
    """
    def __init__(
        self,
        grid_shape: Tuple[int, int, int],
        tau_m: float = 20.0,
        v_rest: float = -65.0,
        v_reset: float = -65.0,
        v_thresh: float = -50.0,
        refractory_period: int = 2,
        dt: float = 1.0,
        device: str = "cpu"
    ):
        super().__init__()
        self.grid_shape = grid_shape
        self.num_neurons = grid_shape[0] * grid_shape[1] * grid_shape[2]
        self.tau_m = tau_m
        self.v_rest = v_rest
        self.v_reset = v_reset
        self.v_thresh = v_thresh
        self.refractory_period = refractory_period
        self.dt = dt
        self.device = device

        # Membrane decay factor
        self.decay = float(torch.exp(torch.tensor(-dt / tau_m)))

        # 3D Coordinates
        self.coords = Spatial3D.generate_grid_coords(grid_shape).to(device)

        # State Variables
        self.reset_state()

    def reset_state(self, batch_size: int = 1):
        """Resets membrane potentials and refractory timers."""
        self.v = torch.full((batch_size, self.num_neurons), self.v_rest, device=self.device)
        self.refractory_timer = torch.zeros((batch_size, self.num_neurons), dtype=torch.long, device=self.device)

    def forward(self, input_current: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Single timestep forward update of 3D LIF neurons.
        
        Args:
            input_current: Tensor of shape (batch_size, num_neurons)
            
        Returns:
            spikes: Binary tensor of shape (batch_size, num_neurons)
            v_next: Updated membrane potential tensor (batch_size, num_neurons)
        """
        # Decrease refractory timers
        self.refractory_timer = torch.clamp(self.refractory_timer - 1, min=0)
        is_refractory = (self.refractory_timer > 0)

        # Leaky Integration for non-refractory neurons
        v_decayed = self.v_rest + (self.v - self.v_rest) * self.decay
        v_integrated = torch.where(is_refractory, self.v, v_decayed + input_current)

        # Spike generation
        spikes = (v_integrated >= self.v_thresh).float()

        # Reset membrane potential and start refractory timer for spiked neurons
        self.v = torch.where(spikes.bool(), self.v_reset, v_integrated)
        self.refractory_timer = torch.where(spikes.bool(), self.refractory_period, self.refractory_timer)

        return spikes, self.v
