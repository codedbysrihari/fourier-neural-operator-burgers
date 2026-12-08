"""Generate reference trajectories and run the coarse finite-volume baseline."""
import numpy as np

FINE, COARSE = 128, 64
NU, HORIZON, ROLLOUT = 0.035, 0.1, 8


def initial_fields(seed, count):
    rng = np.random.default_rng(seed)
    x = 2 * np.pi * (np.arange(FINE) + .5) / FINE
    fields = np.zeros((count, FINE))
    for k in range(1, 6):
        a, b = rng.standard_normal((2, count, 1)) / k
        fields += a * np.cos(k * x) + b * np.sin(k * x)
    fields *= rng.uniform(.7, 1.7, (count, 1)) / np.abs(fields).max(1, keepdims=True)
    return fields


def step(fields, substeps):
    dx = 2 * np.pi / fields.shape[-1]
    dt = HORIZON / substeps

    def rhs(u):
        right = np.roll(u, -1, axis=-1)
        flux = (u*u + right*right) / 4 - .5 * np.maximum(abs(u), abs(right)) * (right - u)
        return (np.roll(flux, 1, axis=-1) - flux) / dx + NU * (right - 2*u + np.roll(u, 1, axis=-1)) / dx**2

    for _ in range(substeps):
        first = rhs(fields)
        fields = fields + .5 * dt * (first + rhs(fields + dt * first))
    return fields


def trajectories(seed, count):
    fields = initial_fields(seed, count)
    frames = []
    for t in range(ROLLOUT + 1):
        frames.append(fields.reshape(count, COARSE, 2).mean(2))
        if t < ROLLOUT:
            fields = step(fields, 25)
    return np.stack(frames, axis=1).astype('float32')
