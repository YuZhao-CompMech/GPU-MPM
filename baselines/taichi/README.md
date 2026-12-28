# Explicit 2-D heat conduction in Taichi

[Solver](thermal.py) · [Checks](check.py) · [Local run](validation.txt)

Heat conduction on fixed material points in two dimensions. It uses the same FP64 Taichi kernels on CPU and CUDA. The grid is a fully occupied rectangle of square cells with constant material properties. Choose insulated walls or a single temperature prescribed on all four sides.

## Reproduce

Use Python 3.10 with [the two dependencies](requirements.txt). Run `python -B check.py --device cpu` in this directory. Use `--device cuda` to require CUDA or `--device both` to compare all particle temperatures over 12 steps. GPU fallback is disabled. No external dataset is required.

## Numerical design

Each cell has four stationary material points at tensor-product Gauss locations. Bilinear Q1 shape functions make the boundary nodes coincide with the walls. Capacity and reference stencils are constant. The solver scatters energy and volumetric heating, reconstructs nodal temperatures, evaluates gradients at material points, scatters the conductive power, and gathers explicit temperature increments. The increment transfer retains particle variations invisible to the grid. Grid convergence alone cannot certify particle accuracy.

The scalar stability guard uses a Fourier number of 0.25 for this specific grid. With exact Q1 integration, the cell conduction matrix has diagonal entries of 2/3 times conductivity times thickness. Each corner receives one quarter of the cell capacity. This gives a diagonal ratio of 8/3 times diffusivity divided by squared cell size, also at the edges. The increment transfer adds a mass projection, so the simple grid limit should be rechecked for different particles, stencils or materials.

## Validation scope

The tiny synthetic tests check a dense NumPy reference using the exact element matrix, insulation, uniform heating, wall constraints, step-size checks and the decay of a cosine mode. The stored run compares CPU and CUDA on a 6 by 4 grid. Timings include compilation and synchronization and are unsuitable for speedup estimates. No steady-state copper benchmark or mechanical deformation is included here.

## Provenance

[Taichi v1.7.4](https://github.com/taichi-dev/taichi/tree/v1.7.4) supplies the CPU/CUDA compiler and fields. The staged particle/grid kernel design follows its [mpm128 example](https://github.com/taichi-dev/taichi/blob/v1.7.4/python/taichi/examples/simulation/mpm128.py). This thermal implementation replaces the mechanical MLS/APIC transfer with scalar Q1 conduction and adds an independent reference. The [upstream license](LICENSE-Taichi.txt) is copied from the installed distribution.
