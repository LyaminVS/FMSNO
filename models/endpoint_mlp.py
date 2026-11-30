import torch
from torch import nn


class EndpointMLP(nn.Module):
    """Predict the endpoint of each surface point directly, before grid projection."""

    def __init__(self, spatial_dim: int, hidden_dims: tuple[int, ...]):
        super().__init__()
        layers = []
        in_features = spatial_dim
        for width in hidden_dims:
            layers.extend([nn.Linear(in_features, width), nn.SiLU()])
            in_features = width
        layers.append(nn.Linear(in_features, spatial_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, points: torch.Tensor, return_intermediates: bool = False):
        endpoints = self.net(points)
        # The projector expects the same placeholder as a CNF with log-det tracking off.
        log_det = points.new_zeros(points.shape[:-1])
        if return_intermediates:
            return endpoints, log_det, [points, endpoints]
        return endpoints, log_det
