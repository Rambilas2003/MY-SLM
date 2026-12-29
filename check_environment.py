import sys, platform
import torch
from model import MiniGPT, Config, parameter_count

print('Python:', sys.version.split()[0])
print('Operating system:', platform.platform())
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
model = MiniGPT(Config())
n = parameter_count(model)
print('Total model parameters:', format(n, ','))
print('Parameter limit:', format(10_000_000, ','))
assert n == 8_546_816, f'Unexpected parameter count: {n}'
print('All Phase 1 architecture checks PASSED')
