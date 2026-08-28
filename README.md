# 3DSNN - Distributed 3D Spiking Neural Network Framework

A modular, distributed Spiking Neural Network (SNN) simulation framework featuring 3D spatial neuron topologies, Leaky Integrate-and-Fire (LIF) dynamics, Spike-Timing-Dependent Plasticity (STDP), and distributed module execution.

## Architecture

```text
src/snn3d/
├── core/           # 3D Tensor operations and core types
├── modules/        # Distributed SNN modules (3D-LIF, STDP, Synapse)
├── distributed/    # Inter-module message routing and distributed node runner
├── env/            # Input encoders and environment interfaces
└── utils/          # 3D visualization and spike raster plotting
```

## Quick Start

```bash
pip install -e .
python main.py
```
