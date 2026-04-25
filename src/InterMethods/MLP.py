import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

class MatrixCompletionMLP(nn.Module):
    def __init__(self, hidden_layers=[256, 128, 16, 128, 64, 16]):
        super().__init__()
        layers = []
        input_dim = 2  # 输入为归一化的i和j
        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, 1))
        # layers.append(nn.Softplus())
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.net(x).squeeze()
    
class MatrixCompletion_ENCODE_MLP(nn.Module):
    def __init__(self, hidden_layers=[256, 128, 16, 128, 64, 16]):
        super().__init__()
        input_dim = 3  # 输入为 (i, j, Z-curve 序号)
        layers = []
        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze()