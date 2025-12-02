import flwr as fl
import torch, json, argparse, pandas as pd, numpy as np
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE 
from model import HybridModel

# ARGS: Run with "python client.py --id 0"
parser = argparse.ArgumentParser()
parser.add_argument('--id', type=int, default=0)
args = parser.parse_args()

# 1. LOAD IDENTITY (SSI)
try:
    with open(f"hospital{args.id}.json", "r") as f: 
        wallet = json.load(f)
    print(f"🔐 Identity Loaded: {wallet['did']}")
except: exit("❌ Wallet not found. Run register.py first.")

# 2. LOAD & PROCESS DATA
print(f"📉 Processing Data for Hospital {args.id}...")
df = pd.read_csv("data.csv") # Reads 'data.csv'
X, y = df.iloc[:, 1:].values, df.iloc[:, 0].values

# Split Data for this Client (1/3rd of data)
split = len(df) // 3
start, end = args.id * split, (args.id + 1) * split
X_loc, y_loc = X[start:end], y[start:end]

# Preprocessing: Scale -> SMOTE -> Privacy Noise
X_loc = MinMaxScaler().fit_transform(X_loc)
X_loc, y_loc = SMOTE().fit_resample(X_loc, y_loc)
print("🛡️  Applying Privacy Noise...")
X_loc += np.random.laplace(0, 0.5, X_loc.shape) # Differential Privacy

# 3. FLOWER CLIENT
loader = DataLoader(TensorDataset(torch.tensor(X_loc).float(), torch.tensor(y_loc).float().unsqueeze(1)), batch_size=32)
net = HybridModel(X_loc.shape[1])
optimizer = torch.optim.Adam(net.parameters())
criterion = torch.nn.BCELoss()

# ... (Previous imports and data loading code remains the same) ...

# UPDATE THIS SECTION IN client.py
# ... (Keep imports and setup code at the top the same) ...

# --- REPLACE THE BOTTOM 'HospitalClient' CLASS WITH THIS ---

class Hospital(fl.client.NumPyClient):
    def fit(self, params, config):
        # 1. Load Global Weights from Server
        net.load_state_dict({k: torch.tensor(v) for k,v in zip(net.state_dict(), params)}, strict=True)
        
        # 2. Train Local Model
        net.train()
        for _ in range(1): # 1 Epoch
            for data, target in loader:
                optimizer.zero_grad()
                output = net(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
        
        # 3. INSPECT: Print specific parameters being sent
        # We grab the weights from the first layer (RNN) to show as proof
        rnn_weights = net.rnn.weight_ih_l0.data.cpu().numpy()
        
        print(f"\n📦 PACKAGING UPDATE FROM HOSPITAL {args.id}...")
        print(f"   Layer: RNN Input Weights (Shape: {rnn_weights.shape})")
        print(f"   Stats: Mean={np.mean(rnn_weights):.6f} | Max={np.max(rnn_weights):.6f}")
        print(f"   Fingerprint (First 5 weights): {rnn_weights.flatten()[:5]}")
        print("   ✅ Sending these parameters to Server for Aggregation.\n")

        # 4. Return the updated weights
        return [v.cpu().numpy() for v in net.state_dict().values()], len(X_loc), {}
    
    def evaluate(self, params, config):
        net.load_state_dict({k: torch.tensor(v) for k,v in zip(net.state_dict(), params)}, strict=True)
        net.eval()
        correct = 0; total = 0
        with torch.no_grad():
            for d, t in loader:
                o = net(d)
                pred = (o.data > 0.5).float()
                total += t.size(0)
                correct += (pred == t).sum().item()
        accuracy = correct / total
        print(f"✅ Round Validation Accuracy: {accuracy*100:.2f}%")
        return 0.0, len(X_loc), {"accuracy": accuracy}


print("🚀 Connecting to Server...")
fl.client.start_numpy_client(server_address="127.0.0.1:8080", client=Hospital())