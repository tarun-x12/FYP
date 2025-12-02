from web3 import Web3
from solcx import compile_source, install_solc
import json

# 1. CONNECT TO GANACHE
install_solc("0.8.0")
w3 = Web3(Web3.HTTPProvider("http://127.0.0.1:7545"))
w3.eth.default_account = w3.eth.accounts[0] # The "Government"

# 2. SMART CONTRACT CODE
contract_source = '''
// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;
contract DIDRegistry {
    struct Entity { string did; string role; bool isValid; }
    mapping(address => Entity) public entities;
    
    function register(string memory _did, string memory _role) public {
        entities[msg.sender] = Entity(_did, _role, true);
    }
    function verify(address _addr) public view returns (string memory) {
        return entities[_addr].did;
    }
}
'''

# 3. DEPLOY
print("🏛️  Deploying Registry...")
compiled = compile_source(contract_source, output_values=["abi", "bin"])
contract_id, contract_interface = compiled.popitem()
Registry = w3.eth.contract(abi=contract_interface['abi'], bytecode=contract_interface['bin'])
tx_hash = Registry.constructor().transact()
receipt = w3.eth.wait_for_transaction_receipt(tx_hash)

print(f"✅ Registry Deployed at: {receipt.contractAddress}")

# 4. SAVE CONFIG
config = { "address": receipt.contractAddress, "abi": contract_interface['abi'] }
with open("config.json", "w") as f:
    json.dump(config, f)