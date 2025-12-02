import didkit, json
from web3 import Web3

# 1. CONNECT
w3 = Web3(Web3.HTTPProvider("http://127.0.0.1:7545"))
with open("config.json", "r") as f: config = json.load(f)
registry = w3.eth.contract(address=config["address"], abi=config["abi"])

# We use Ganache Accounts 1, 2, 3 for Hospitals
hospital_accounts = [w3.eth.accounts[1], w3.eth.accounts[2], w3.eth.accounts[3]]

print("--- 🏥 REGISTERING 3 HOSPITALS ---")
for i, acc in enumerate(hospital_accounts):
    # A. Generate ID
    jwk = didkit.generate_ed25519_key()
    did = didkit.key_to_did("key", jwk)
    
    # B. Register on Blockchain
    tx = registry.functions.register(did, "Hospital").transact({'from': acc})
    w3.eth.wait_for_transaction_receipt(tx)
    
    # C. Save Wallet
    wallet = { "did": did, "key": json.loads(jwk), "account": acc }
    with open(f"hospital{i}.json", "w") as f: json.dump(wallet, f)
    print(f"✅ Hospital {i} Registered (DID: {did[:15]}...)")