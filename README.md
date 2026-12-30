# GPU-MPM

[![tests](https://github.com/YuZhao-CompMech/GPU-MPM/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/YuZhao-CompMech/GPU-MPM/actions/workflows/tests.yml)

An explicit material point method (MPM) solver for impact on metals: stress waves, Johnson-Cook
plasticity, plastic heating and heat conduction, written in Python with
[NVIDIA Warp](https://github.com/NVIDIA/warp). It runs on CUDA GPUs and on the CPU.
Results are checked against closed-form solutions and a published experiment, and every speed-up is
measured against a kept baseline.

![Copper cylinder hitting a rigid wall, coloured by plastic strain and temperature](figures/taylor.gif)

- **Taylor impact test:** with a linear-hardening law, the final length and two diameters of a copper
  cylinder differ from the experiment by 0.5 % on average, using 1.38 million particles.
- **3-D elastic waves:** the stress plateau of a struck steel bar is within 0.02 % of
  one-dimensional theory on the two finer grids.
- **Heat conduction:** second-order convergence for a transient slab and a heated plate.
- **Speed:** 1.77 million elastic particles in uniform motion advance in 6.9 ms per step on a GTX 1650 Ti (FP32).
  Better particle-grid transfers and particle order made the step 2.7 times faster in FP32 and 1.5 times in FP64.
- **Fair CPU baseline:** the same kernels run on all CPU cores. With 14.2 million particles one H100 is
  3.2 times faster than 96 cores of a server node in FP64 and 7.5 times faster in FP32. With Johnson-Cook
  plasticity and 11 million particles the factors are 7.4 and 11.7. Sorting is left out, which favours the CPU.
- **Data-centre GPUs:** the same step takes 0.50 ms on an NVIDIA H100 and 0.91 ms on an A100 (FP32).
- **Landslides:** Drucker-Prager soil with gravity and a floor with friction. For the collapse of a column of rods the
  surface height has a root-mean-square error of 1.65 mm, 1.65 % of the column height, against the experiment. Friction on the bed
  and zero dilation are assumptions, no parameter was fitted. The run-out is 5 % too long for this column and 6 to 8 % too short for taller ones.
- **Tests:** 68 physics and consistency tests. 65 run without a GPU, and most solver checks repeat on CUDA. Two need CUDA and one the OpenMP library.
  GitHub Actions runs them on Linux without a GPU after every push.

## Method

Particles carry mass, velocity and deformation. Each step scatters them to a background grid (P2G),
updates the grid, and gathers the result back (G2P).

| | Thermal (`thermal.py`) | Mechanical (`mechanical.py`) | Thermomechanical (`thermomechanical.py`) |
|---|---|---|---|
| Dimension | 3-D | 3-D | 3-D |
| Particles | at rest | moving | moving |
| Shape functions | quadratic B-splines | quadratic B-splines | quadratic B-splines |
| Transfer | temperature increments | MLS-MPM with APIC | MLS-MPM with APIC, temperature increments |
| Material | `Conductor`: constant conductivity. Volumetric source | `Elastic`: compressible Neo-Hookean. `DruckerPrager`: soil | `JohnsonCook`: finite-strain J2 with Johnson-Cook flow stress |
| Coupling | | | plastic heating, thermal softening, conduction, thermal expansion |
| Boundaries | insulated, or held at a temperature | free, symmetry plane, floor with friction | as mechanical, insulated |
| Precision | FP64 or FP32 | FP64 or FP32 | FP64 or FP32 |

`ThermoMechanicalMPM` inherits from `MechanicalMPM`: the time loop, particle order and CPU threads exist once. Heat conduction also exists
once, as a set of functions in `thermal.py`. `ThermalMPM` calls them for a body at rest, and the coupled solver for moving particles. A test checks
that both give the same temperatures when the body stays at rest. Surface convection and radiation are not included.

The two solvers with moving particles contain no constitutive law. They call the ones in `materials.py`.

The Johnson-Cook law uses the elastic predictor and radial return of Simo and Hughes. A bracketed Newton
iteration solves the implicit Johnson-Cook equation on every particle whose trial stress exceeds the flow stress. Symmetry planes
fold the grid sums, so a quarter model reproduces the full model to about eight digits.

## Validation

Run `python examples/validate.py`. It takes about three minutes on the laptop GPU and writes `results/validation`.
It ends with an error if a run is missing, a number is not finite, or a result is outside the limit for its grid and precision.

### Heat conduction

![Slab profiles, plate temperature and convergence](figures/heat_validation.png)

A 50 mm copper slab starts at 293.15 K and one face jumps to 500 K. A 20 mm copper plate with
10⁹ W/m³ internal heating and cold edges runs to steady state. Both are 3-D runs whose other faces are insulated, so that the 1-D and 2-D
series apply. With 80 cells the plate centre reaches 366.841 K, and the double series gives 366.821 K. The errors fall with the square
of the cell size.

### Stress wave in a steel bar

![Stress pulse, gauge history and precision study](figures/bar_validation.png)

The first quarter of a 3-D bar moves at 10 m/s, like a striker hitting an incident bar in a split
Hopkinson test. Theory gives a pulse of σ = ρ c v / 2 = 198.1 MPa. Poisson's ratio is zero, which removes
lateral stress. The reference is linear theory for small strain. The plateau is averaged over the middle half
of the pulse, away from both fronts. Over the whole record the mean error is 3.3 % of the plateau on the finest grid,
nearly all of it at the smeared fronts.

| Cells along the bar | Particles | Plateau (MPa) | Error | Energy kept |
|---|---|---|---|---|
| 64 | 8,192 | 196.9 | -0.62 % | 95.7 % |
| 128 | 16,384 | 198.1 | -0.02 % | 97.5 % |
| 256 | 32,768 | 198.1 | +0.01 % | 98.6 % |
| 256 (FP32) | 32,768 | 198.1 | +0.01 % | 98.6 % |

The ripples behind each front are the usual response of an undamped explicit scheme to a jump. No
artificial viscosity is used. The energy loss shrinks with the cell size. APIC
transfers are known to damp short waves, but their share of the loss was not measured separately.

**FP32 needs the right variables.** Wave strains in metals are near 10⁻⁵ to 10⁻³. If a particle stores
its position x and deformation gradient F in FP32, most digits describe the constant parts. Storing
the displacement u and F − I instead keeps the error within 7 % of FP64 on every grid tested (right panel)
and costs about 1 % more time per FP32 step
(`benchmarks/form_cost.py`, 12 alternating pairs of 40 steps with 1.77 million particles on the laptop GPU).

### Plastic waves and moving heat

![Elastic and plastic wave, and conduction error on moving particles](figures/metal_validation.png)

A copper plate with linear hardening hits a wall. An elastic wave runs ahead and a slower plastic wave
stops the material. The plateau is 739.7 MPa (theory 738.9) and the plastic front moves at 3,797 m/s
(theory 3,818). A cosine temperature field with an amplitude of 10 K at the start ends with a root-mean-square
error of 0.0012 K on the finest grid, whether the block rests or flies. Single particles are off by up to 0.008 K. The
spinning block has twice that root-mean-square error. Centrifugal stretch, which the reference
ignores, is a likely cause. Total heat is conserved to rounding error in all three cases.

### Taylor impact test

![Final shape, energy balance and convergence](figures/taylor_validation.png)

A copper cylinder, 25.4 mm long and 7.6 mm wide, hits a rigid frictionless wall at 190 m/s.
Run `python examples/taylor.py`.

| | Length (mm) | Diameter at the wall (mm) | Diameter at 0.2 L₀ (mm) | Mean difference |
|---|---|---|---|---|
| Experiment | 16.2 | 13.5 | 10.1 | |
| Linear hardening | 16.25 | 13.38 | 10.15 | 0.5 % |
| Published MPM result, same law | 16.15 | 13.21 | 9.63 | 2.4 % |
| Johnson-Cook | 17.31 | 14.47 | 9.45 | 6.8 % |

The experiment and the published result are from Table I of
[Ma et al. (2007)](https://arxiv.org/abs/0708.3532), who used a much coarser grid. The Johnson-Cook constants
are the 1985 values for OFHC copper, taken from
Table 4 of [Banerjee (2005)](https://www.imechanica.org/sites/default/files/CuPlasticCompare.pdf) and not fitted here.
Ma et al. print the linear-hardening moduli as 0.157 and 0.425 MPa. They must be GPa, and are used as such.
The published mean difference is recomputed here from the three lengths in the table.
Refining the grid from 8 to 32 cells across the radius widens the Johnson-Cook gap from 5.0 to 6.8 %. Half the
time step, a finer stopping rule, or free flight after the rebound until about 80 µs change it by at most 0.2 points
(24 cells, `examples/taylor_checks.py`), although the wall diameter alone moves by up to 0.07 mm. So most of the
gap comes from the model and these constants, within the frictionless wall used here. [Another MPM study](https://arxiv.org/abs/1201.2476) of copper
Taylor tests also finds a final length that is too large with this law.

Plastic work heats the foot of the bar from 294 K to about 517 K. Without that heating the diameter at the
wall drops from 14.47 to 14.01 mm. Switching conduction off changes every length by less
than 0.001 mm and raises the peak temperature by 3 K, because heat travels only about 0.1 mm in 66 µs.

## Performance

![Time per step and throughput](figures/performance.png)

| 1.77 million particles, ms per step | First version | Optimised | Gain |
|---|---|---|---|
| CPU, 1 thread, FP64 | 273 | 222 | 1.2× |
| CPU, 1 thread, FP32 | 320 | 224 | 1.4× |
| CPU, 6 cores (12 threads), FP64 | | **54** | |
| CPU, 6 cores (12 threads), FP32 | | **45** | |
| GPU, FP64 | 41.6 | **28.1** | 1.5× |
| GPU, FP32 | 18.3 | **6.9** | 2.7× |
| GPU, FP32, both in the generator's order | 18.3 | 7.7 | 2.4× |
| GPU, FP32, particles in random order | 121 | **6.9** (after sorting) | 18× |

Ryzen 5 4600H (6 cores) and GTX 1650 Ti (4 GB), eight particles per cell, median of five batches,
no other load. The block moves at constant speed. Times exclude start-up, compilation, output and
sorting. The GPU rows compare the generator's order (first version) with sorted particles (optimised). Sorting
particles that lie in random order takes 28 ms in FP32, later sorts 15 ms. Without any sort the optimised version is
*slower* than the first one on particles in random order, 395 ms.

Against all six CPU cores the GPU is 6.5 times faster in FP32 and 1.9 times faster in FP64. The FP64
gain is small because this laptop GPU runs FP64 at 1/32 of its FP32 rate.

Warp's CPU backend uses one thread. `MechanicalMPM(..., threads=12)` runs the same kernels on all cores:
the grid is cut into tiles of four colours, and tiles of one colour scatter at the same time. They must never
reach the same node, because Warp's `atomic_add` is a plain addition on a CPU. The tests check this node by node.
The CPU rows show the best of 1 to 12 threads. An earlier baseline, an independent Taichi port of the
first version, needed 199 ms on six threads and would have flattered the GPU threefold.

The thermomechanical solver with Johnson-Cook copper needs 2.0 ms per step for 171,628 particles in FP32 and 14 ms in FP64, where the
Johnson-Cook iteration dominates (whole Taylor run of 4,422 steps, `results/taylor/jc_16_fp32.json` and `jc_16_fp64.json`).
Both precisions give the same Taylor lengths to 0.01 mm.

**Call `advance(n)` with many steps.** Every call ends by reading a flag from the GPU that tells whether a particle left
the grid. With 6,912 particles in FP32 on the laptop, a step takes 0.12 to 0.14 ms with one step per call and 0.055 to 0.073 ms with 20 steps
per call. Both were timed with CUDA graph replay, `advance(n, graph=True)`, like the GPU timings above. Replay is off by default, and small runs are
slower without it. Section 12 of [docs/optimization.md](docs/optimization.md) has more sizes. In the timings above the flag is lost in the noise.

### Data-centre GPUs

| Optimised, sorted, ms per step | GTX 1650 Ti | A100 40 GB (PCIe) | H100 |
|---|---|---|---|
| 1.77 million particles, FP32 | 6.9 | 0.91 | **0.50** |
| 1.77 million particles, FP64 | 28.1 | 2.46 | **1.23** |
| 14.2 million particles, FP32 | | 7.2 | **3.9** |
| 14.2 million particles, FP64 | | 19.4 | **9.6** |
| Taylor test, linear hardening, 1.38 million particles, FP32, whole solve with sorting | 98 s | 11.4 s | **6.7 s** |

One run per machine at the Ohio Supercomputer Center, medians of five batches. The job script is
`benchmarks/osc/benchmark.slurm` and the raw data are in `results/osc`. The A100 was timed with version 0.2.0,
the H100 with version 0.2.1. Both are development versions from before this repository was published. So the A100 runs predate the
check that stops a run when a particle leaves the grid. On the H100 the four step times changed by about 1 % at most when it was
added. The whole Taylor solve is one run, not a median, and took 6.7 s instead of 6.5 s. The Taylor lengths
match those from the laptop to 0.0001 mm. The optimisation also holds there: at 1.77 million particles the step is 2.5 to 3.5 times
faster than the first version.

### Johnson-Cook plasticity

| Taylor test, 1.38 million particles, ms per step | Laptop CPU, 6 cores | Laptop GPU | Ratio |
|---|---|---|---|
| FP32 | 114 | 12.9 | 8.8 |
| FP64 | 153 | 112 | 1.4 |
| FP32, 400 steps with sorting | 113 | 15.0 | 7.5 |
| FP64, 400 steps with sorting | 160 | 116 | 1.4 |

All devices of one run start from one FP64 state, 20 µs after impact. The first two rows are the median of five batches of the same
20 steps, restored and sorted before each batch, without sorting in the time. In the first of these steps
66 % of the particles yield. Repeating their Newton iteration in NumPy gives about seven iterations on average.
Compared with a bar that cannot yield, plasticity adds 5 % to the FP32 step of the GPU and doubles its FP64 step.
Data: `results/metal`, made by `python benchmarks/metal_profile.py --cells 32 --threads 1 6 12 --out results/metal`.

### One H100 against a whole CPU node

| ms per step | 96 of the 104 cores of 2 × Xeon Max 9470 | H100 | Ratio |
|---|---|---|---|
| 1.77 million particles, FP64 | 5.2 | 1.23 | 4.2 |
| 1.77 million particles, FP32 | 5.5 | 0.50 | 11.0 |
| 14.2 million particles, FP64 | 30.8 | 9.6 | 3.2 |
| 14.2 million particles, FP32 | 29.4 | 3.9 | 7.5 |

With Johnson-Cook plasticity, timed in the same way as on the laptop. The CPU and GPU jobs ran separately, so each
computed its own FP64 state at the same step of the same problem. These states are close but not identical bit by bit: with 21,400
particles on the laptop, CPU and GPU differ by about 10⁻⁹ m/s in velocity and 10⁻¹¹ in plastic strain at most.
Every batch repeats the same 20 steps from the state of its own job, and the mean plastic strain per step agrees to four digits.

| ms per step | 96 cores | H100 | Ratio | Ratio over 400 steps with sorting |
|---|---|---|---|---|
| 1.38 million particles, FP64 | 18.5 | 2.36 | 7.9 | 11.6 |
| 1.38 million particles, FP32 | 16.3 | 1.10 | 14.8 | 22.6 |
| 11.0 million particles, FP64 | 135 | 18.3 | 7.4 | 8.3 |
| 11.0 million particles, FP32 | 101 | 8.6 | 11.7 | 13.1 |

In the runs over 400 steps the GPU sorted twice and the CPU eight times. The published GPU runs sorted after steps 80 and 280. The script
now counts from the restored state, so that they fall after steps 200 and 400. A repeat on the laptop gave the ratios 7.4 and 1.4 instead of 7.5 and 1.4
(`results/metal/repeat`).

The last column is larger because most of the CPU sort runs on one thread, and the CPU version needs a sort every 50
steps here. That is a weakness of this code, not of the processor, so the ratios without sorting are the fairer ones.

At 11 million particles in FP64, plasticity makes the CPU step 2.8 times longer and the H100 step 1.3 times.
The likely reason is that powers and logarithms are arithmetic, which the GPU has to spare.

The CPU and H100 times in these tables were measured with version 0.2.1. A later, smaller check is in `results/osc/cardinal_check` and
section 14 of the notes below. It has no CPU run with 11 million particles, so the last two rows were not repeated.

The node was used exclusively (`benchmarks/osc/cpu_node.slurm` and `metal.slurm`). The CPU code uses all cores but
seems to use no vector instructions: compiling without them changes nothing. That would explain why FP32 is hardly faster than FP64 there. A hand-vectorised CPU code
would narrow the gap, most of all in FP32.

What limited the first version, which two ideas failed, and why the final layout depends on sorting is
in [docs/optimization.md](docs/optimization.md). Timings of an earlier 2-D heat solver in Warp and Taichi
are in `results/heat`. They do not describe the present `thermal.py`. The Warp and Taichi solvers agree to 11 digits in displacement after 200 steps. The Taichi fields for this
check are not in the repository. Make them first, in an environment with Taichi 1.7.4:

```
python benchmarks/solid_taichi.py cpu 6 --out results/solid
python benchmarks/cross_check.py results/solid
```

## Use

Python 3.11 or newer. A CUDA GPU is optional: tests and examples fall back to the CPU, and the benchmark scripts take
`--device cpu` or `--devices cpu`. Tested with Warp 1.20.1 on Windows 11
(Python 3.14) and Red Hat Enterprise Linux 9 (Python 3.12). On CPUs with many cores, first build the
OpenMP runner. Without it Python threads do the same work with more overhead:

```
gfortran -O2 -fopenmp -shared -fPIC src/gpumpm/team.f90 -o src/gpumpm/libteam.so
```

```
pip install -e .[figures]
python -m unittest discover -s tests -t .
python examples/validate.py --out results/validation
python examples/taylor.py --cells 8 --out out/taylor          # quick look, seconds on a GPU
python examples/taylor.py --out results/taylor                # all four grids, about 10 minutes on a laptop GPU
python examples/taylor_checks.py --out results/taylor/checks.json
python examples/taylor.py --cells 16 --movie figures/taylor.gif
python examples/collide.py --out figures/collision.gif
python benchmarks/solid_profile.py --out results/solid
python benchmarks/solid_profile.py --device cpu --orders lattice --threads 1 2 4 6 12 --out results/solid
python benchmarks/form_cost.py --out results/solid/forms.csv
python benchmarks/metal_profile.py --cells 32 --threads 1 6 12 --out results/metal
python benchmarks/metal_profile.py --devices cpu --cells 8 --threads 4 --out out/metal        # without a GPU
python figures/make_figures.py
```

Runs overwrite files of the same name, and the figures are drawn from `results`. The OpenMP runner needs Linux.

```python
import numpy as np
from gpumpm import Elastic, MechanicalMPM
from gpumpm.scenes import bar, stable_dt

steel = Elastic(young=200e9, poisson=0.3, rho=7850.0)
dx = 1e-3
x, volume, axial, domain = bar(length=0.1, width=0.01, dx=dx)
v = np.zeros_like(x)
v[axial < 0.025, 0] = 10.0                     # the first 25 mm strike the rest at 10 m/s
solver = MechanicalMPM(x, volume, v, steel, dx, stable_dt(steel, dx), domain, precision="fp32")
solver.advance(200)
position, velocity, C, H = solver.state()      # H = F - I
stress = solver.cauchy(H)
```

![Two elastic balls colliding, cut through the middle and coloured by stress](figures/collision.gif)

*`examples/collide.py`: two soft elastic balls, 536,192 particles.*

## Soil and landslides

![Landslide, coloured by plastic strain](figures/landslide.gif)

*`examples/soil.py landslide`: a 20 m high slope of weak soil fails and slides on a rough bed. Plane strain, 229,920 particles.*

The law, the checks against theory and an experiment, and the limits are in [docs/soil.md](docs/soil.md).

## Add a material

Write three things in `materials.py`. The solver does not change:

1. A dataclass derived from `Material` with the constants.
2. A `History` struct with what each particle remembers. It starts at zero.
3. Two functions. `update(q, L, h, dt)` returns the new history for the velocity gradient `L`, and `stress(q, h)` returns the
   Kirchhoff stress.

For state output and energy checks, also give `jacobian`, `cauchy` and `energy` in NumPy. Test the law alone with
`material_point` first. `Hooke` in `tests/test_mechanical.py` is a complete example of about 50 lines. It runs on
the CPU and on CUDA, in FP64 and FP32. A material with a temperature sets `thermal = True` and runs in `ThermoMechanicalMPM`.
Gravity and a floor with friction are options of the solver, not part of a material.

## Layout

```
src/gpumpm/        materials.py (constitutive laws), grid.py (shape functions),
                   mechanical.py, thermal.py, thermomechanical.py,
                   team.py and team.f90 (CPU threads),
                   analytic.py (closed-form references), scenes.py
tests/             physics and consistency tests
examples/          validation cases, Taylor test and collision animation
benchmarks/        timing scripts
baselines/taichi/  original 2-D Taichi heat solver and a Taichi port of the 3-D solver
baselines/warp_v1/ frozen first 3-D version, the "before" of the benchmark
results/           raw data behind every figure and table
```

## Scope

- Boundaries are free surfaces, symmetry planes and one flat floor with Coulomb friction. A symmetry plane acts as a frictionless wall that
  the material cannot leave, so the Taylor run ends when the bar starts to rebound.
- Thermal properties are constant, there is no surface convection or radiation, outer surfaces of moving bodies are insulated, and elastic
  volume changes do not heat the material.
- With thermal expansion the energy sum is an estimate: the stored elastic energy leaves out the thermal part.
- Pressure is linear in ln J. There is no shock equation of state, damage or fracture.
- Particles must stay inside a dense grid, one cell away from its faces. The limit has an allowance for rounding that grows with
  the number of cells along that axis: 0.0001 cells for 100 cells in FP32. Positions given in FP32 get the FP32 allowance.
  `advance` raises an error, at the
  latest at the end of the call, if a position leaves it or is not finite. The other particles may have moved on by then, so the
  run cannot be continued. `state()` also checks velocity, deformation, plastic strain and temperature.
- The time step is checked against the wave speed at the start only.

## Origins and license

The solver code was written for this project. The particle-grid layout follows the
[`mpm128`](https://github.com/taichi-dev/taichi/blob/v1.7.4/python/taichi/examples/simulation/mpm128.py)
example of Taichi (Apache-2.0), and the method follows Hu et al., *A Moving Least Squares Material
Point Method with Displacement Discontinuity and Two-Way Rigid Body Coupling*, ACM Transactions on
Graphics 37(4), 2018. Warp (Apache-2.0) provides the kernel compiler, device arrays and radix sort.
The plasticity update follows Simo and Hughes, *Computational Inelasticity* (Springer, 1998).
What this repository adds is the heat solver, the coupled thermomechanical solver, the small-strain FP32 formulation, the validation
suite, and the profiling and optimisation of the transfers.

Licensed under [Apache-2.0](LICENSE).
