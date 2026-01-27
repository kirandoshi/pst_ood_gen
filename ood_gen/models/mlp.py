from typing import Callable
from functools import partial

import torch
from torch import nn

from ..configuration import MLPConfig

class MLP(nn.Module):
    def __init__(self, config: MLPConfig):
        super(MLP, self).__init__()

        input_dim = config.input_dim
        output_dim = config.output_dim
        hidden_dim = config.hidden_dim
        num_layers = config.num_layers
        dropout_prob = config.dropout_prob


        dropout_layer: Callable
        if config.dropout_prob is not None:
            dropout_layer = partial(nn.Dropout, p=dropout_prob)
        else:
            dropout_layer = nn.Identity


        # Basic MLP
        if num_layers == 0:
            layers = [nn.Linear(input_dim, output_dim)]
        else:
            layers = [nn.Linear(input_dim, hidden_dim), 
                      nn.ReLU(),
                      dropout_layer()]
            for _ in range(num_layers - 1):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                layers.append(nn.ReLU())
                layers.append(dropout_layer())
            layers.append(nn.Linear(hidden_dim, output_dim))
        
        # Remove identity layers if dropout is not used
        layers = [layer for layer in layers if not isinstance(layer, 
                                                              nn.Identity)]

        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor):
        # Define the forward pass of your model here
        return self.model(x)