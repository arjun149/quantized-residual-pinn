"""Train/evaluate FP32, fake-quantized PTQ, and INT8 QAT Burgers PINNs."""

import argparse
import csv
import os
import torch

from src.models import ResidualPINN
from src.pdes import burgers_exact_periodic, burgers_losses


def sample_data(n_col, n_ic, n_bc, device):
    x_col = torch.empty(n_col, 1, device=device).uniform_(-1, 1)
    t_col = torch.empty(n_col, 1, device=device).uniform_(0, 1)
    x_ic = torch.linspace(-1, 1, n_ic, device=device).unsqueeze(1)
    u_ic = -torch.sin(torch.pi * x_ic)
    t_bc = torch.linspace(0, 1, n_bc, device=device).unsqueeze(1)
    return x_col, t_col, x_ic, u_ic, t_bc


def losses(model, data, weights):
    pde, ic, periodic = burgers_losses(model, *data)
    total = pde + weights.ic * ic + weights.periodic * periodic
    return total, pde, ic, periodic


def evaluate(model, data, weights):
    model.eval()
    with torch.enable_grad():
        _, pde, ic, periodic = losses(model, data, weights)
    return [float(v.detach()) for v in (pde, ic, periodic)]


def train_model(model, data, epochs, lr, weights, label):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        total, *_ = losses(model, data, weights)
        total.backward()
        optimizer.step()
        if epoch == 1 or epoch % max(1, epochs // 10) == 0:
            print(f"{label} epoch {epoch:5d}/{epochs}: loss={total.item():.4e}")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--qat-epochs", type=int, default=500)
    parser.add_argument("--collocation", type=int, default=4000)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="outputs")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = sample_data(args.collocation, 256, 128, device)
    weights = argparse.Namespace(ic=10.0, periodic=10.0)

    fp32 = ResidualPINN(args.hidden, args.blocks).to(device)
    train_model(fp32, data, args.epochs, 1e-3, weights, "FP32")
    rows = []
    rows.append(("FP32", 32, *evaluate(fp32, data, weights)))

    for bits in (8, 4):
        ptq = ResidualPINN(args.hidden, args.blocks, bits).to(device)
        ptq.load_state_dict(fp32.state_dict())
        ptq.set_quantization(True, bits)
        rows.append(("PTQ", bits, *evaluate(ptq, data, weights)))
        if bits == 8:
            qat = ResidualPINN(args.hidden, args.blocks, bits).to(device)
            qat.load_state_dict(fp32.state_dict())
            qat.set_quantization(True, bits)
            train_model(qat, data, args.qat_epochs, 2e-4, weights, "QAT INT8")
            rows.append(("QAT", bits, *evaluate(qat, data, weights)))

    with open(os.path.join(args.out, "benchmark.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("mode", "bits", "pde_residual_mse", "initial_condition_mse", "periodic_boundary_mse"))
        writer.writerows(rows)
    torch.save(fp32.cpu().state_dict(), os.path.join(args.out, "fp32_state.pt"))

    # Exact reference comparison on a held-out spatial/time grid.
    x = torch.linspace(-1, 1, 201, device=device).unsqueeze(1)
    t = torch.full_like(x, 0.75)
    with torch.no_grad():
        pred = fp32(x, t)
        ref = burgers_exact_periodic(x, t)
        print(f"FP32 held-out MSE at t=0.75: {(pred-ref).square().mean().item():.4e}")
    print(f"Wrote {os.path.join(args.out, 'benchmark.csv')}")


if __name__ == "__main__":
    main()
