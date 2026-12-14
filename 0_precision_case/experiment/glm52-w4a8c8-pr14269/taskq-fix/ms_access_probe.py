import torch
import torch_npu  # noqa: F401

torch.npu.set_device(0)
a = torch.randn(512, 512, dtype=torch.float16, device="npu:0")
b = torch.randn(512, 512, dtype=torch.float16, device="npu:0")
c = torch.matmul(a, b)
d = c + 1.0
e = torch.relu(d)
torch.npu.synchronize()
print("done", e.sum().item())
