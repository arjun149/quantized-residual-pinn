"""1-D viscous Burgers equation and a periodic Cole-Hopf reference."""

import math
import numpy as np
import torch


def burgers_residual(model, x, t, nu=0.01 / math.pi):
    """Return u_t + u*u_x - nu*u_xx at coordinate batches x,t."""
    x = x.detach().clone().requires_grad_(True)
    t = t.detach().clone().requires_grad_(True)
    u = model(x, t)
    ones = torch.ones_like(u)
    u_t = torch.autograd.grad(u, t, ones, create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, ones, create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)[0]
    return u_t + u * u_x - nu * u_xx


def burgers_losses(model, x_col, t_col, x_ic, u_ic, t_bc, nu=0.01 / math.pi):
    residual = burgers_residual(model, x_col, t_col, nu)
    loss_pde = residual.square().mean()
    loss_ic = (model(x_ic, torch.zeros_like(x_ic)) - u_ic).square().mean()
    x_left, x_right = -torch.ones_like(t_bc), torch.ones_like(t_bc)
    # Periodic endpoint condition matches the reference solution below.
    loss_periodic = (model(x_left, t_bc) - model(x_right, t_bc)).square().mean()
    return loss_pde, loss_ic, loss_periodic


def burgers_exact_periodic(x, t, nu=0.01 / math.pi, modes=2048):
    """Cole-Hopf solution for u(x,0)=-sin(pi*x), periodic on [-1,1].

    Computes the heat solution spectrally on a dense periodic grid, then
    interpolates to requested coordinates. Intended as a visualization and
    validation reference, not a differentiable training target.
    """
    device, dtype = x.device, x.dtype
    n = max(4096, 2 * modes)
    grid = np.linspace(-1.0, 1.0, n, endpoint=False)
    phi0 = np.exp(-np.cos(np.pi * grid) / (2 * nu * np.pi))
    coeff = np.fft.fft(phi0)
    wave = 2 * np.pi * np.fft.fftfreq(n, d=2.0 / n)
    xx = x.detach().cpu().numpy().reshape(-1)
    tt = t.detach().cpu().numpy().reshape(-1)
    result = np.empty_like(xx)
    for ti in np.unique(tt):
        evolved = coeff * np.exp(-nu * wave**2 * ti)
        phi_grid = np.fft.ifft(evolved)
        phi_x_grid = np.fft.ifft(1j * wave * evolved)
        mask = tt == ti
        # Periodic linear interpolation on [-1,1).
        pos = ((xx[mask] + 1.0) % 2.0) * (n / 2.0)
        j0 = np.floor(pos).astype(int) % n
        frac = pos - np.floor(pos)
        j1 = (j0 + 1) % n
        phi = phi_grid[j0] * (1 - frac) + phi_grid[j1] * frac
        phi_x = phi_x_grid[j0] * (1 - frac) + phi_x_grid[j1] * frac
        result[mask] = -2 * nu * np.real(phi_x / phi)
    return torch.as_tensor(result, device=device, dtype=dtype).reshape_as(x)

