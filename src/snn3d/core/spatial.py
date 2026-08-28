import torch
import numpy as np
from typing import Tuple

class Spatial3D:
    """Utilities for 3D neuron spatial coordinates and connectivity matrices."""

    @staticmethod
    def generate_grid_coords(shape: Tuple[int, int, int], scale: Tuple[float, float, float] = (1.0, 1.0, 1.0)) -> torch.Tensor:
        """
        Generates (N, 3) tensor of 3D spatial coordinates for a grid of neurons.
        
        Args:
            shape: (Dx, Dy, Dz) dimensions of the 3D grid.
            scale: (sx, sy, sz) spatial scaling factors.
            
        Returns:
            coords: Tensor of shape (Dx*Dy*Dz, 3)
        """
        dx, dy, dz = shape
        sx, sy, sz = scale
        
        x = torch.linspace(0, (dx - 1) * sx, dx)
        y = torch.linspace(0, (dy - 1) * sy, dy)
        z = torch.linspace(0, (dz - 1) * sz, dz)
        
        grid_x, grid_y, grid_z = torch.meshgrid(x, y, z, indexing="ij")
        coords = torch.stack([grid_x.flatten(), grid_y.flatten(), grid_z.flatten()], dim=-1)
        return coords

    @staticmethod
    def compute_distance_matrix(coords1: torch.Tensor, coords2: torch.Tensor = None) -> torch.Tensor:
        """
        Computes pairwise Euclidean distance matrix between 3D coordinates.
        
        Args:
            coords1: Tensor of shape (N1, 3)
            coords2: Optional Tensor of shape (N2, 3). If None, computes pairwise self-distances.
            
        Returns:
            dist_matrix: Tensor of shape (N1, N2)
        """
        if coords2 is None:
            coords2 = coords1
        return torch.cdist(coords1, coords2, p=2)

    @staticmethod
    def distance_based_weights(dist_matrix: torch.Tensor, sigma: float = 1.0, max_weight: float = 1.0) -> torch.Tensor:
        """
        Computes Gaussian spatial connectivity weights based on 3D Euclidean distances.
        W_ij = max_weight * exp(-dist^2 / (2 * sigma^2))
        """
        return max_weight * torch.exp(-(dist_matrix ** 2) / (2 * (sigma ** 2)))
