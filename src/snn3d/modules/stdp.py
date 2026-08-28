import torch
import torch.nn as nn

class STDPPlasticity(nn.Module):
    """
    Spike-Timing-Dependent Plasticity (STDP) module using spike trace dynamics.
    """
    def __init__(
        self,
        num_pre: int,
        num_post: int,
        tau_pre: float = 20.0,
        tau_post: float = 20.0,
        a_plus: float = 0.005,
        a_minus: float = 0.0052,
        w_min: float = 0.0,
        w_max: float = 1.0,
        dt: float = 1.0,
        device: str = "cpu"
    ):
        super().__init__()
        self.num_pre = num_pre
        self.num_post = num_post
        self.tau_pre = tau_pre
        self.tau_post = tau_post
        self.a_plus = a_plus
        self.a_minus = a_minus
        self.w_min = w_min
        self.w_max = w_max
        self.dt = dt
        self.device = device

        self.decay_pre = float(torch.exp(torch.tensor(-dt / tau_pre)))
        self.decay_post = float(torch.exp(torch.tensor(-dt / tau_post)))

        self.reset_traces()

    def reset_traces(self, batch_size: int = 1):
        """Resets pre and post synaptic spike traces."""
        self.trace_pre = torch.zeros((batch_size, self.num_pre), device=self.device)
        self.trace_post = torch.zeros((batch_size, self.num_post), device=self.device)

    def update_weights(
        self,
        weights: torch.Tensor,
        spikes_pre: torch.Tensor,
        spikes_post: torch.Tensor
    ) -> torch.Tensor:
        """
        Updates synaptic weight matrix based on current spikes and traces.
        
        Args:
            weights: Tensor of shape (num_pre, num_post)
            spikes_pre: Tensor of shape (batch_size, num_pre)
            spikes_post: Tensor of shape (batch_size, num_post)
            
        Returns:
            updated_weights: Tensor of shape (num_pre, num_post)
        """
        # Decay traces
        self.trace_pre = self.trace_pre * self.decay_pre + spikes_pre
        self.trace_post = self.trace_post * self.decay_post + spikes_post

        # LTP (Long-Term Potentiation): Post-spike arrives after Pre-spike trace
        # dw_ltp ~ trace_pre^T @ spikes_post
        ltp = torch.matmul(self.trace_pre.t(), spikes_post) * self.a_plus

        # LTD (Long-Term Depression): Pre-spike arrives after Post-spike trace
        # dw_ltd ~ spikes_pre^T @ trace_post
        ltd = torch.matmul(spikes_pre.t(), self.trace_post) * self.a_minus

        # Net weight update
        dw = (ltp - ltd) / spikes_pre.shape[0] # Average across batch
        updated_weights = torch.clamp(weights + dw, self.w_min, self.w_max)
        
        return updated_weights
