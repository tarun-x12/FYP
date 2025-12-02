import torch
import torch.nn as nn

class HybridModel(nn.Module):
    def __init__(self, input_dim):
        super(HybridModel, self).__init__()
        
        # --- LAYER 1: Simple RNN (512 Nodes) ---
        # Matches Paper Section 5.2: "First layer is the simple RNN... 512 nodes"
        self.rnn_hidden_size = 512
        self.rnn = nn.RNN(
            input_size=input_dim, 
            hidden_size=self.rnn_hidden_size, 
            num_layers=1, 
            batch_first=True
        )
        
        # --- LAYERS 2-7: MLP (Dense Layers) ---
        # Matches Paper Section 5.2: "256 -> 128 -> 64 -> 32 -> 16 -> 1"
        self.mlp = nn.Sequential(
            nn.Linear(self.rnn_hidden_size, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            # Output Layer (Binary Classification)
            nn.Linear(16, 1),
            nn.Sigmoid() 
        )

    def forward(self, x):
        # Reshape Input: (Batch, Features) -> (Batch, Sequence=1, Features)
        # Required because RNNs expect a time-sequence
        x = x.unsqueeze(1)
        
        # Pass through RNN
        rnn_out, _ = self.rnn(x)
        
        # Flatten: Take the output of the last time step
        rnn_out = rnn_out[:, -1, :] 
        
        # Pass through MLP
        return self.mlp(rnn_out)