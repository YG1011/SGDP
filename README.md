# SGDP

Spectral-Guided Diffusion Purification for Robust 3D Point Cloud Recognition(Accept by AAAI2027).

The package contains the conditional diffusion model, the graph Fourier transform, and the reverse sampler with amplitude (ASE) and direction (SDA) guidance.

## Purify a point cloud

Install the dependencies with `python -m pip install -r requirements.txt`. Run the example from the repository root with a trusted SGDP autoencoder checkpoint and a batch of unit-sphere-normalized point clouds. The checkpoint must contain the original training configuration (`args`) and model parameters (`state_dict`). Weights are supplied separately by the caller.

```python
import torch
from sgdp import AutoEncoder, DiffusionSampler, GraphFrequencyGuidance

# The original checkpoint stores its configuration as a Python object.
checkpoint = torch.load("autoencoder.pt", map_location="cpu", weights_only=False)
model = AutoEncoder(checkpoint["args"]).eval()
model.load_state_dict(checkpoint["state_dict"])

guidance = GraphFrequencyGuidance(
    k=20, lowpass_bands=[100], amplitude_weight=1.0, phase_weight=0.5
)
sampler = DiffusionSampler(model.diffusion.net, model.diffusion.var_sched, guidance)
points = torch.load("points.pt", map_location="cpu", weights_only=True).float()
# points: (batch, 1024, 3). Use the observed points for both inputs.
with torch.inference_mode():
    purified = sampler.purify(points, model.encode(points), start_step=20)
```

The example uses a 20-neighbor graph, 100 low-frequency modes, and 20 reverse steps. The graph and guidance parameters can be set explicitly for a particular experiment.
