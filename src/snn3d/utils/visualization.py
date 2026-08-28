import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import torch
from typing import Dict, List

class SNNVisualizer:
    """Utilities for plotting 3D neuron spatial activity and spike raster plots."""

    @staticmethod
    def plot_3d_activity(coords: torch.Tensor, spikes: torch.Tensor, title: str = "3D Spike Activity"):
        """
        Plots 3D spatial positions of neurons, highlighting spiking neurons in red.
        
        Args:
            coords: Tensor of shape (N, 3)
            spikes: Tensor of shape (1, N) or (N,)
        """
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')

        c_np = coords.cpu().numpy()
        s_np = spikes.squeeze().cpu().numpy()

        # Non-spiking neurons (gray)
        ax.scatter(c_np[s_np == 0, 0], c_np[s_np == 0, 1], c_np[s_np == 0, 2], c='lightgray', alpha=0.3, s=20, label='Inactive')
        
        # Spiking neurons (red)
        ax.scatter(c_np[s_np > 0, 0], c_np[s_np > 0, 1], c_np[s_np > 0, 2], c='red', alpha=0.9, s=80, label='Spiked')

        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(title)
        ax.legend()
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_raster(spike_history: Dict[str, List[torch.Tensor]], title: str = "Spike Raster Plot"):
        """
        Plots spike raster for distributed nodes over time.
        """
        fig, ax = plt.subplots(figsize=(10, 5))
        offset = 0

        for node_id, spikes_list in spike_history.items():
            # Stack over time: (T, N)
            spikes_time = torch.stack([s.squeeze(0) for s in spikes_list]).cpu().numpy()
            t_indices, n_indices = np.where(spikes_time > 0)
            
            ax.scatter(t_indices, n_indices + offset, s=5, label=f"Node: {node_id}")
            offset += spikes_time.shape[1]

        ax.set_xlabel('Timestep (dt)')
        ax.set_ylabel('Neuron Index')
        ax.set_title(title)
        ax.legend()
        plt.tight_layout()
        plt.show()
