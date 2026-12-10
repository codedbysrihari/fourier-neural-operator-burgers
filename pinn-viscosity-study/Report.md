# Can a PINN follow a steepening wave?

## Question
How does reducing viscosity affect a physics-informed neural network’s agreement with a numerical solution of the one-dimensional Burgers equation?

## Experiment
A smooth wave starts at u(x,0) = 1 + 0.5 sin(x) on a periodic interval from 0 to 2π. Its evolution follows u_t + u u_x = ν u_xx. Higher values travel faster, which steepens the front. Diffusion smooths it. Each run ends at t = 2.

The numerical solver uses an upwind flux for the positive wave, centered diffusion and forward Euler time steps limited by grid spacing. The PINN uses two 32-unit tanh layers and takes sin(x), cos(x) and time as inputs. Multiplying its output by time and adding the initial wave enforces the starting shape. Training minimizes the mean squared equation residual at 128 newly sampled positions and times per update. Each viscosity starts from seed 42 and gets 2,000 Adam updates. Numerical profiles are used only for evaluation.

## Results
All columns below use the 800-point numerical solution as reference. Metrics use the same 200 spatial positions at the final time.

| Viscosity | PINN mean gap | PINN largest gap | Position | 200-point mean gap | 400-point mean gap |
|---:|---:|---:|---:|---:|---:|
| 0.1000 | 0.0177 | 0.0792 | 4.8381 | 0.0057 | 0.0019 |
| 0.0500 | 0.0324 | 0.1592 | 4.8381 | 0.0069 | 0.0021 |
| 0.0200 | 0.0458 | 0.2437 | 4.9009 | 0.0084 | 0.0026 |

![Wave profiles and absolute differences](results/comparison.png)

## Interpretation
At viscosity 0.02 the largest PINN gap was about three times the gap at 0.10. In all runs the largest gap was near the descending front. A small shift in a steep curve can produce a large height difference at a fixed position. The 400-point solver agreed more closely with the 800-point reference than the 200-point solver did at every viscosity.

## Scope
The reference is a numerical approximation. These results describe one initial wave, one seed and one training budget. They measure agreement at a single final time. Repeated seeds and a finer reference would test how sensitive the trend is to initialization and discretization. This implementation trains in NumPy using explicit derivatives. Its random initialization and evaluation reference differ from the earlier PyTorch notebook.
