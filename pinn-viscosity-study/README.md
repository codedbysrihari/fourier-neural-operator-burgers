# How viscosity affects a physics-informed neural network

**Srihari K · Independent computational study**

I investigated how accurately a physics-informed neural network (PINN) follows a wave as its front gets steeper. I started with a periodic sine wave, varied the viscosity in Burgers’ equation, and compared predicted wave heights at time 2. With the same training budget, reducing viscosity from 0.10 to 0.02 roughly tripled the largest gap between the network and the numerical reference.

![Wave profiles and pointwise gaps for all three viscosities](results/comparison.png)

## What I tested

1. I first ran a 200-point numerical solver in Colab. Reducing the time step produced a visible final wave in both viscosity runs. The maximum steepness was 1.808 at viscosity 0.02 and 0.825 at 0.10.
2. I compared a PyTorch PINN with that solver at viscosity 0.10. The average absolute gap was 0.0210. The largest gap was 0.1017 at position 4.81, on the descending front.
3. The final reproducible experiment trains three PINNs in NumPy with the same architecture, seed and 2,000 Adam updates per model. Each network learns from the equation residual. I compared all three against an 800-point solver and checked the influence of grid spacing using 200- and 400-point runs.

## Final measurements

| Viscosity | Mean absolute gap | Largest gap | Position of largest gap |
|---:|---:|---:|---:|
| 0.10 | 0.0177 | 0.0792 | 4.84 |
| 0.05 | 0.0324 | 0.1592 | 4.84 |
| 0.02 | 0.0458 | 0.2437 | 4.90 |

The steep front near position 4.9 was the hardest region in all three runs. These measurements cover one starting wave, one seed and one final time. The reference also has discretization error. The original Colab results used a different implementation and a coarser reference.

[Full research report](Report.md) · [Unrounded metrics](results/metrics.csv) · [Trained weights and wave profiles](results)

## Reproduce the study

Open the [executed notebook](Burgers_PINN.ipynb) in Colab and run all cells, or run these commands from this study folder:

```sh
python -m pip install -r requirements.txt
python burgers.py
```

## Colab output gallery

These plots record the exploratory work in order. The figure at the top contains the final three-viscosity benchmark.

Initial debugging run. Only the starting curve appeared.

![Initial debugging run. Only the starting curve appeared.](colab-outputs/initial-missing-curve.webp)

Wave after reducing the time step.

![Wave after reducing the time step.](colab-outputs/stable-wave.webp)

Two viscosities compared at the same final time.

![Two viscosities compared at the same final time.](colab-outputs/viscosity-comparison.webp)

PyTorch PINN and the original solver at viscosity 0.10.

![PyTorch PINN and the original solver at viscosity 0.10.](colab-outputs/pytorch-wave.webp)

Pointwise gap for that run, with the largest difference marked.

![Pointwise gap for that run, with the largest difference marked.](colab-outputs/pytorch-gap.webp)

Follow-up run. Its title still reads 0.10 and its viscosity was unconfirmed, so it is excluded from the reported measurements.

![Follow-up run. Its title still reads 0.10 and its viscosity was unconfirmed, so it is excluded from the reported measurements.](colab-outputs/follow-up-wave.webp)
