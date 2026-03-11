# openlearn-trace

Standalone tracing + visualization package for NumPy and PyTorch workflows.

## Install

### From PyPI (after first release)

```bash
pip install openlearn-trace
```

### From source (editable)

```bash
cd /Users/dchoueiry/Documents/openlearn-trace
pip install -e .
```

## NumPy shim usage

```python
import openlearn_trace.numpy as np

A = np.array([[1, 2, 3], [4, 5, 6]])
B = np.array([[1, 2, 3], [4, 5, 6]])

C = np.matmul(A, B.T)
```

## Torch tracing usage

```python
import torch
import torch.nn as nn
import openlearn_trace.torch as ttrace

model = nn.Sequential(
    nn.Conv2d(1, 8, kernel_size=3),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(8 * 13 * 13, 10),
)
x = torch.randn(1, 1, 28, 28)

run = ttrace.trace_model(model, x, render=True)
```

## Syntax runner

```bash
openlearn-trace-run path/to/script.py
# or
python -m openlearn_trace.run path/to/script.py
```

## Development

```bash
cd /Users/dchoueiry/Documents/openlearn-trace
pip install -e ".[dev]"
PYTHONPATH=src pytest -q
```

## Release

Use [RELEASING.md](./RELEASING.md).
