import flwr as fl
import torch
import numpy as np
import os
from typing import List, Tuple
from flwr.common import Metrics
from model import HybridModel  # Ensure model.py is in the same folder

# --- CUSTOM STRATEGY TO "SEE" AGGREGATION ---
class InspectStrategy(fl.server.strategy.FedAvg):
    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitRes]],
        failures: List[str],
    ):
        # 1. Let the normal FedAvg do the math first
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(server_round, results, failures)

        if aggregated_parameters is not None:
            # 2. CONVERT PARAMETERS TO NUMPY TO INSPECT THEM
            # Flower stores parameters as bytes, we need to convert to list of numpy arrays
            aggregated_ndarrays = fl.common.parameters_to_ndarrays(aggregated_parameters)
            
            # 3. PRINT THE "OUTPUT" (The Aggregated Weights)
            print(f"\n--- 📊 AGGREGATION REPORT (ROUND {server_round}) ---")
            print(f"✅ Successfully averaged models from {len(results)} clients.")
            
            # Inspect Layer 0 (RNN Weights)
            layer0_weights = aggregated_ndarrays[0]
            avg_weight = np.mean(layer0_weights)
            max_weight = np.max(layer0_weights)
            min_weight = np.min(layer0_weights)
            
            print(f"🔎 INSPECTION: Layer 0 (RNN) Stats:")
            print(f"   Shape: {layer0_weights.shape}")
            print(f"   Mean Value: {avg_weight:.6f} (This number changes every round!)")
            print(f"   Max Value:  {max_weight:.6f}")
            print(f"   Min Value:  {min_weight:.6f}")
            
            # 4. SAVE THE MODEL (The Physical Output)
            # We save the aggregated weights to a file so you can use them later
            filename = f"global_model_round_{server_round}.pth"
            
            # Convert back to State Dict format for PyTorch
            params_dict = zip(net.state_dict().keys(), aggregated_ndarrays)
            state_dict = {k: torch.tensor(v) for k, v in params_dict}
            torch.save(state_dict, filename)
            print(f"💾 SAVED: Global Model saved to '{filename}'")
            print("----------------------------------------------------\n")

        return aggregated_parameters, aggregated_metrics

# --- INITIALIZE SERVER ---
# Initialize model to send initial weights
n_features = 21 
net = HybridModel(n_features)
initial_params = fl.common.ndarrays_to_parameters(
    [val.cpu().numpy() for _, val in net.state_dict().items()]
)

# Use our new "InspectStrategy"
strategy = InspectStrategy(
    min_fit_clients=1,       # Set to 1 for easy testing (or 3 for full demo)
    min_available_clients=1,
    initial_parameters=initial_params,
)

print("--- 📡 TRANSPARENT SSI-FL SERVER STARTED ---")
fl.server.start_server(
    server_address="0.0.0.0:8080",
    config=fl.server.ServerConfig(num_rounds=3),
    strategy=strategy
)