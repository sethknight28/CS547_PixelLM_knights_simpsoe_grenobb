import torch

device = torch.device("cuda")

x = torch.rand(3, 3).to(device)
y = torch.rand(3, 3).to(device)

result = x @ y

print("GPU:", torch.cuda.get_device_name(0))
print("Result device:", result.device)
print(result)