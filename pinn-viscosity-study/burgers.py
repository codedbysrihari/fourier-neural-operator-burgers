"""Periodic viscous Burgers experiment. Run with python burgers.py."""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

VISCOSITIES = (0.10, 0.05, 0.02)
T = 2.0
SEED = 42


def solve(n, nu):
    """Explicit conservative upwind flux for the positive wave, centered diffusion."""
    x = np.arange(n) * (2 * np.pi / n)
    dx = 2 * np.pi / n
    u = 1 + 0.5 * np.sin(x)
    steps = max(1000, int(np.ceil(T * (1.5 / dx + 2 * nu / dx**2) / 0.85)))
    dt = T / steps
    for _ in range(steps):
        left, right = np.roll(u, 1), np.roll(u, -1)
        u += dt * (-(u**2 - left**2) / (2*dx) + nu*(right-2*u+left)/dx**2)
    return x, u


def features(x, t):
    """Values and their x, t, xx derivatives, in that order."""
    zero, one = np.zeros_like(x), np.ones_like(x)
    return tuple(np.column_stack(cols) for cols in [
        (np.sin(x), np.cos(x), t), (np.cos(x), -np.sin(x), zero),
        (zero, zero, one), (-np.sin(x), -np.cos(x), zero)])


def forward(params, x, t):
    state = features(x, t)
    cache = []
    for i in (0, 2):
        w, b = params[i:i+2]
        z, zx, zt, zxx = (s @ w for s in state)
        h = np.tanh(z + b)
        d = 1 - h*h
        dd = -2*h*d
        cache.append((state, h, d, dd, zx, zt, zxx))
        state = (h, d*zx, d*zt, dd*zx*zx + d*zxx)
    y, yx, yt, yxx = (s @ params[4] for s in state)
    y = y + params[5]
    base = 0.5*np.sin(x)
    fields = (1+base+t*y, 0.5*np.cos(x)+t*yx, y+t*yt, -base+t*yxx)
    return fields, state, cache


def residual_gradient(params, x, t, nu):
    """Differentiate mean squared PDE residual through both tanh layers."""
    (u, ux, ut, uxx), state, cache = forward(params, x, t)
    r = ut + u*ux - nu*uxx
    factor = 2*r / x.size
    adj = (factor*(1+t*ux), factor*t*u, factor*t, -factor*t*nu)
    grads = [None]*6
    grads[4] = sum(s.T @ a for s, a in zip(state, adj))
    grads[5] = adj[0].sum(axis=0)
    adj = tuple(a @ params[4].T for a in adj)
    for i, (prev, h, d, dd, zx, zt, zxx) in zip((2, 0), reversed(cache)):
        a, ax, at, axx = adj
        ddd = -2*d*d - 2*h*dd
        az = a*d + ax*dd*zx + at*dd*zt + axx*(ddd*zx*zx + dd*zxx)
        linear_adj = (az, ax*d+2*axx*dd*zx, at*d, axx*d)
        grads[i] = sum(s.T @ v for s, v in zip(prev, linear_adj))
        grads[i+1] = az.sum(axis=0)
        if i:
            adj = tuple(v @ params[i].T for v in linear_adj)
    return np.mean(r*r), grads


def train(nu):
    rng = np.random.default_rng(SEED)
    params = []
    for inputs, outputs in [(3, 32), (32, 32), (32, 1)]:
        scale = inputs**-0.5
        params.extend([rng.uniform(-scale, scale, (inputs, outputs)),
                       rng.uniform(-scale, scale, outputs)])
    m, v = ([np.zeros_like(p) for p in params] for _ in range(2))
    history = []
    for step in range(1, 2001):
        x = rng.uniform(0, 2*np.pi, (128, 1))
        t = rng.uniform(0, T, (128, 1))
        loss, grads = residual_gradient(params, x, t, nu)
        history.append(loss)
        for i, g in enumerate(grads):
            m[i] = 0.9*m[i] + 0.1*g
            v[i] = 0.999*v[i] + 0.001*g*g
            params[i] -= 0.001*(m[i]/(1-0.9**step))/(np.sqrt(v[i]/(1-0.999**step))+1e-8)
    return params, history


def run(out=Path("results")):
    out.mkdir(exist_ok=True)
    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(13, 6), sharex=True, sharey="row")
    for col, nu in enumerate(VISCOSITIES):
        x, coarse = solve(200, nu)
        _, medium = solve(400, nu)
        _, fine = solve(800, nu)
        reference = fine[::4]
        params, history = train(nu)
        pred = forward(params, x[:, None], np.full((len(x), 1), T))[0][0].ravel()
        gap = np.abs(pred-reference)
        idx = gap.argmax()
        row = dict(viscosity=nu, pinn_mae=gap.mean(), pinn_max_gap=gap[idx],
                   position=x[idx], grid200_mae=np.mean(abs(coarse-reference)),
                   grid400_mae=np.mean(abs(medium[::2]-reference)),
                   pinn_vs_grid200_mae=np.mean(abs(pred-coarse)))
        rows.append(row)
        np.savetxt(out/f"profiles_{nu:.2f}.csv", np.column_stack([x, coarse, reference, pred, gap]),
                   delimiter=",", header="x,grid200,grid800,pinn,absolute_gap_vs_grid800", comments="")
        np.savez(out/f"model_{nu:.2f}.npz", *params, loss=history)
        ax = axes[0,col]
        ax.plot(x, reference, label="800-point reference", color="#216869")
        ax.plot(x, coarse, ":", label="200-point solver", color="#666666")
        ax.plot(x, pred, "--", label="PINN", color="#c45119")
        ax.set_title(f"Viscosity {nu:.2f}")
        axes[1,col].plot(x, gap, color="#6d4386")
        axes[1,col].scatter(x[idx],gap[idx],color="black",s=18)
        axes[1,col].set_xlabel("Position")
    axes[0,0].set_ylabel("Wave height")
    axes[1,0].set_ylabel("PINN absolute gap")
    axes[0,0].legend(fontsize=8)
    fig.suptitle("Periodic Burgers equation at time 2")
    fig.tight_layout()
    fig.savefig(out/"comparison.png", dpi=160)
    with (out/"metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return rows, fig


if __name__ == "__main__":
    rows, fig = run()
    for row in rows:
        print(row)
    plt.close(fig)
