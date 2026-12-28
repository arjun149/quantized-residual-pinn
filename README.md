# Quantized Residual PINN for Burgers' Equation

A PyTorch baseline comparing FP32, post-training fake quantization (PTQ), and INT8 quantization-aware fine-tuning (QAT) for the 1D viscous Burgers equation.

`u_t + u u_x - nu u_xx = 0`, with `u(x,0) = -sin(pi*x)`, `nu = 0.01/pi`, and periodic boundaries on `[-1,1]`. The periodic condition matches the Cole-Hopf reference in `src/pdes.py`.

Hidden residual layers fake-quantize weights and activations with an identity Straight-Through Estimator. The coordinate input and scalar output projections remain FP32. This is a fake-quantization training experiment, not an integer inference speedup claim.

## Project layout

- `src/quantize.py`: STE fake quantizer and quantized linear layer
- `src/models.py`: residual PINN
- `src/pdes.py`: Burgers residual/losses and periodic Cole-Hopf reference
- `train.py`: FP32, PTQ, QAT benchmark CLI
- `notebooks/visualize_errors.ipynb`: solution, error, and residual heatmaps

## Run

```bash
python -m pip install -r requirements.txt
python train.py --epochs 2000 --qat-epochs 500
```

For a quick small run: `python train.py --epochs 2 --qat-epochs 1 --collocation 128`. Metrics are written to `outputs/benchmark.csv`; the FP32 checkpoint is saved to `outputs/fp32_state.pt`.
