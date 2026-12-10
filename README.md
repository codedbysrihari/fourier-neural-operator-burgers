# Fourier Neural Operator for the Viscous Burgers Equation

*Srihari K (codedbysrihari) · Self-directed research project, 2026 · Not peer reviewed*

Can a 64-cell model forecast the steepening of a wave more accurately than a numerical solver on the same grid? This two-layer Fourier neural operator learns the time evolution of a periodic velocity field from 320 simulated trajectories. Over 128 unseen initial conditions, its mean relative L2 error was **0.640% after one step** and **2.229% after eight**. The 64-cell finite-volume solver reached 1.251% and 4.712% against the same reference.

[Interactive browser demo](https://codedbysrihari.github.io/labs/wave-operator.html) · [Model code](burgers/model.py) · [Benchmark CSV](results/benchmark.csv) · [Trained weights](results/reference.json)

![Held-out velocity profile and eight-step rollout, signed prediction error and mean relative L2 error across 128 test trajectories](results/forecast.png)

The velocity curves nearly overlap for test case 0. The lower-right panel shows where its forecast deviates from the reference, with red indicating an overestimate. The upper-right panel uses a logarithmic scale and averages over the full test set. All panels are generated from model and solver outputs.

## Run the published experiment

From a fresh clone, these commands install the pinned dependencies and reproduce the benchmark on CPU. Tested with Python 3.11.

```sh
git clone https://github.com/codedbysrihari/fourier-neural-operator-burgers.git
cd fourier-neural-operator-burgers
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m burgers evaluate --verify --csv runs/benchmark.csv
python -m burgers figure --case 0 --output runs/forecast.png
```

Change `--case` to any integer from 0 through 127 to inspect another held-out wave. The program regenerates the numerical reference for each evaluation. The checkpoint supplies the trained weights. The verification command compares all eight horizons for all three methods with the recorded metrics.

## Results

| Forecast step | Simulated time | Fourier operator | Coarse solver | Unchanged input |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.1 | 0.640% | 1.251% | 11.104% |
| 2 | 0.2 | 0.836% | 2.275% | 20.871% |
| 3 | 0.3 | 1.089% | 3.106% | 29.469% |
| 4 | 0.4 | 1.303% | 3.707% | 37.146% |
| 5 | 0.5 | 1.519% | 4.103% | 44.116% |
| 6 | 0.6 | 1.738% | 4.369% | 50.531% |
| 7 | 0.7 | 1.973% | 4.562% | 56.498% |
| 8 | 0.8 | 2.229% | 4.712% | 62.099% |

At each horizon, the metric is the spatial L2 norm of the prediction error divided by the spatial L2 norm of the reference, computed separately for each trajectory and then averaged. The CSV stores ratios and the table displays percentages. After the initial condition, each method advances its own prediction through the remaining steps.

## Equation and numerical reference

The velocity field satisfies the one-dimensional viscous Burgers equation on a periodic domain of length `2π`.

$$
\partial_t u + \partial_x (u^2/2) = \nu\,\partial_{xx}u, \qquad \nu=0.035.
$$

Initial conditions combine sine and cosine modes 1 through 5 with random coefficients scaled by inverse frequency. Each field is rescaled to a random peak amplitude between 0.7 and 1.7. A 128-cell finite-volume solver advances each wave using a Rusanov flux, centered diffusion and second-order Runge–Kutta time integration. Every 25 substeps span 0.1 time units. Averaging adjacent fine cells yields the 64-cell target at each forecast time.

The coarse baseline starts from the same 64-cell field as the network and advances the same numerical scheme with five substeps per forecast step. The persistence baseline repeats the initial field at every horizon. [Numerical solver](burgers/solver.py)

## What the network learns

A pointwise linear lift maps velocity to 12 channels. Each of the two Fourier layers applies a real FFT, mixes the first ten frequency bins with learned complex matrices, and transforms back to physical space. Each layer adds a pointwise linear branch before its tanh activation. A final projection predicts a velocity increment. Subtracting its spatial mean before the residual update preserves the mean velocity of a periodic field up to floating-point precision.

| Component | Trainable real parameters |
| --- | ---: |
| Lift from 1 to 12 channels | 24 |
| First Fourier layer and pointwise branch | 3,036 |
| Second Fourier layer and pointwise branch | 3,036 |
| Projection from 12 channels to 1 | 13 |
| **Total** | **6,109** |

## Train from scratch

```sh
python -m burgers train --output runs/trained.json
python -m burgers evaluate --checkpoint runs/trained.json --verify
python -m burgers figure --checkpoint runs/trained.json --case 0 --output runs/retrained.png
python -m unittest discover -s tests -v
```

Training uses 320 trajectories with eight transitions each, giving 2,560 input–target pairs. Adam draws batches of 32 for 800 updates. The learning rate is 0.003 for the first 600 updates and 0.001 for the final 200. The loss is mean squared one-step velocity error scaled by the inverse squared forecast interval. Training uses seed 41 and the 128 test trajectories use seed 1901. The numerical checks cover constant states, mean conservation, periodic shifts and the checkpoint parameter count. [Training and evaluation code](burgers/experiment.py)

## Scope

The benchmark covers one spatial dimension, one viscosity and initial conditions drawn from the training distribution. Its reference is a finer numerical solution. Accuracy at other viscosities, on different initial-condition distributions, or beyond eight steps remains unmeasured.

The spectral architecture follows the Fourier neural operator approach of Li and colleagues. [Fourier Neural Operator for Parametric Partial Differential Equations](https://arxiv.org/abs/2010.08895)

## Companion study on viscosity and PINNs

A second experiment measures how a physics-informed neural network follows increasingly steep Burgers wave fronts. It includes an executed notebook, numerical benchmarks and the original Colab output gallery. [Read the PINN viscosity study](pinn-viscosity-study/README.md).
