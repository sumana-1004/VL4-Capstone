import torch

print("VL4 PYTORCH TEST")
print("-------------------------")

# Check PyTorch version
print("PyTorch version:", torch.__version__)

# Check GPU availability
print("MPS available:", torch.backends.mps.is_available())

# Select the available device
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

print("Selected device:", device)

# Create two tensors
a = torch.tensor([1, 2, 3], device=device)
b = torch.tensor([4, 5, 6], device=device)

# Perform addition
result = a + b

print("Tensor A:", a)
print("Tensor B:", b)
print("Addition result:", result)

print("-------------------------")
print("PyTorch test successful!")