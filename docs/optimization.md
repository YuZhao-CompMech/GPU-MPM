# Optimisation log: 3-D elastic MPM step

Hardware: GTX 1650 Ti (4 GB, sm_75), Warp 1.20.1. Unless noted, times are GPU kernel times in ms
per step for 524,288 particles (8 per cell). Data: `results/solid/profile_cuda.csv`,
reproduced with `python benchmarks/solid_profile.py --out results/solid`. Sections 1 to 11 quote runs of version
0.2.0 and before. That version and its raw data were not published, so these numbers can differ from the files in `results`. Sections 12 to 16 describe later changes, and the
README quotes the newest runs. The prototype timings
marked (p) come from one-off experiments whose code is not part of this repository.

## 1. Where the time goes

First version, particles in lattice order:

| | P2G | G2P | grid update + clear |
|---|---|---|---|
| FP64 | 6.58 | 5.37 | 0.06 |
| FP32 | 4.82 | 0.53 | 0.03 |

The two precisions have different bottlenecks.

**FP32: atomic writes.** P2G and G2P touch the same 27 nodes and do similar arithmetic, but P2G is
nine times slower. Replacing its atomic adds by plain (and therefore wrong) writes cut it to
about 0.6 ms (p).

**FP64: arithmetic.** With plain writes, P2G still needs about 5 ms (p). This GPU runs FP64 at 1/32
of its FP32 rate, roughly 0.1 TFLOP/s, so every operation in the stencil loop counts.

## 2. What did not work

| Idea | P2G FP32 | P2G FP64 | Why |
|---|---|---|---|
| First version | 4.8 | 6.6 | |
| One thread per cell, 27-node private patch, then one atomic per node (p) | 6.0 | 10.6 | Eight times fewer atomics, but the patch lives in slow per-thread memory |
| One thread per cell, 27 colours, no atomics (p) | 5.5 | 9.4 | Only about 2,400 cells run at once, too few to hide memory latency |

Both reduce the number of atomics. Neither keeps this GPU busy.

## 3. What worked

**Store the grid by component.** The first version stored `(px, py, pz, m)` per node. Threads that
run in lockstep write the same component of neighbouring nodes, so only every fourth number in a
cache line was useful. With four separate component arrays, neighbouring writes share lines.

**Take one particle per cell in turn.** Sorting by cell alone puts eight particles that write to the
same nodes next to each other, and they queue. Ordering by (rank inside the cell, cell) keeps
memory local and avoids most of those collisions.

**Factor the stencil sums.** Momentum is linear in the node offset, so P2G steps through the stencil
by adding columns of the affine matrix instead of doing a matrix-vector product per node. G2P sums
along z, then y, then x.

| | P2G | G2P | full step |
|---|---|---|---|
| FP64 before | 6.58 | 5.37 | 12.02 |
| FP64 after | 4.80 | 3.14 | 7.94 |
| FP32 before | 4.82 | 0.53 | 5.36 |
| FP32 after | 1.50 | 0.56 | 2.06 |

## 4. The catch

The component layout only pays off for sorted particles. With random order it is *slower* than the
first version, because each particle now touches four times as many cache lines:

| Full step, FP32 | lattice | shuffled | sorted by cell | sorted, one per cell in turn |
|---|---|---|---|---|
| Before | 5.36 | 12.10 | | |
| After | 2.12 | 53.29 | 4.27 | 2.06 |

The solver therefore sorts once at the start by default and can repeat it every n steps
(`sort_every`). One sort takes about 5 ms here, as long as two to three steps.

## 5. Is FP32 accurate enough?

Not with the textbook variables. A 0.1 m/s wave in steel has strains near 2e-5 and displacements
of a few micrometres. Stored as F = I + H and x = X + u in FP32, most digits go to I and X. Storing
H and u directly fixes this at no cost. See the standing-wave case in the README.

## 6. A CPU baseline worth comparing with

Warp runs CPU kernels on one thread. The first multi-core baseline was a separate Taichi port, which
needed 199 ms per step for 1.77 million particles on six threads. Per thread it was about four times
slower than Warp, so it made the GPU look better than it is.

`MechanicalMPM(..., threads=n)` now runs the same Warp kernels on n threads. The timings below are from its
first form: particles are sorted by cell and cut into slabs at least four cells wide. Even slabs scatter
together, then odd slabs. A stencil reaches two cells past its slab, so slabs of one colour never
share a node, even after particles drift by one cell. The solver sorts again before that can happen. Section 10 describes the present form for large nodes. On the laptop the two
differ by no more than the scatter between runs, about 10 %.

| 1.77 million particles, ms per step | 1 thread | 2 | 4 | 6 | 12 |
|---|---|---|---|---|---|
| FP64 | 227 | 121 | 75 | 66 | 61 |
| FP32 | 242 | 136 | 78 | 60 | 50 |

Six cores give 3.4 to 4.8 times one thread. Data: `results/solid/profile_cpu.csv`.

## 7. Checks after every change

`tests/test_mechanical.py` compares the optimised solver with the frozen first version
(`baselines/warp_v1`) on a rotating, distorted block whose particles change cells. All fields agree
to 1e-11 (absolute, SI units) after 100 steps on CPU and GPU, with and without re-sorting.

## 8. The metal solver: a Newton loop that did not know when to stop

The Johnson-Cook update solves one scalar equation per particle and step. In the first version this
made G2P up to nine times slower than necessary. Kernel times for 171,628 particles,
ms per step:

| FP64 | P2G | G2P with stress update |
|---|---|---|
| Stop when the step is below 4 machine epsilons, linear hardening | 2.5 | 28.6 |
| Same, Johnson-Cook | 4.0 | 29.4 |
| Final stopping rule, linear hardening | 2.2 | 3.2 |
| Final stopping rule, Johnson-Cook | 3.6 | 11.8 |

Near the root the step is rounding noise. It rarely fell below the limit, so particles bisected until
the iteration cap. The loop now stops when the residual is at rounding level, or when a Newton step is
small enough (1e-8 relative in FP64, 1e-4 in FP32) that the next one, about its square, would not matter.

**A faster version that was wrong.** An intermediate rule checked the residual only after the next step
had been taken. For linear hardening Newton lands on the root at once, the next step fell outside
the bracket, and the solver returned the midpoint of the bracket instead. The Taylor bar still looked
plausible, 16.42 mm long instead of 16.20 mm. It was found because FP32 and FP64 runs disagreed and the
stress in a simple shear test was 19 % off. `test_stress_stays_on_the_hardening_line` now guards this.

In FP32 the stress update is cheap: 0.4 ms of a 2.0 ms step.

## 9. Does it carry over to data-centre GPUs?

The same code ran on one H100 and one A100 (40 GB, PCIe) with `benchmarks/osc/benchmark.slurm`.
Sorted particles, ms per step, and gain over the first version on the generator's order:

| 1.77 million particles | GTX 1650 Ti | A100 | H100 |
|---|---|---|---|
| FP32 | 6.74 (2.7×) | 0.91 (3.5×) | 0.50 (3.2×) |
| FP64 | 26.2 (1.6×) | 2.46 (2.5×) | 1.22 (2.8×) |
| FP64 / FP32 | 3.9 | 2.7 | 2.4 |
| Random order / sorted, FP32 | 59 | 4.7 | 5.0 |

- The gains are not specific to the laptop. They are larger on the data-centre GPUs in both precisions.
- FP64 costs less there, as expected from hardware with much stronger FP64 units.
- Random order hurts far less at this size. At 14.2 million particles in FP64 the penalty grows
  from 2.6 to 5.4 times on the H100 and from 2.4 to 6.6 times on the A100. A plausible reason is that the
  data no longer fits in the larger caches. This was not measured directly.
- P2G is still the largest kernel: 59 to 78 % of the kernel time in the sorted runs of this table.

The jobs also timed 24 CPU cores beside each GPU. In FP64 the solver gained nothing from 12 to 24
threads. The next section explains why, and compares the H100 with a whole CPU node.

## 10. From 12 threads to 96

14.2 million particles, FP64, ms per step on a node with two Xeon Max 9470 (8 memory domains, 104 cores,
of which a job can use 96). Data: `results/osc/cardinal_cpu`.

| | 12 threads | 24 | 48 | 96 |
|---|---|---|---|---|
| All data in one memory domain | 250 | 156 | | 154 |
| Data next to the thread that uses it | 204 | 103 | 54 | **30** |

**The limit was memory, not cores.** The first version filled all arrays from one thread. The operating
system then places every page next to that core, so all threads share the bandwidth of one domain. A
step moves roughly 700 bytes per particle in FP64, or 10 GB. At 156 ms that is about 60 GB/s. Forcing
all data into one domain (`numactl --membind=0`) brings the plateau back, as the first row shows.

What changed:

1. **Fixed shares.** Every thread owns the same particles during the whole step and is the first to write
   their arrays after a sort, so the pages land in its own domain.
2. **Tiles instead of slabs.** Columns of 4 × 4 cells in four colours give enough independent work for
   96 threads. Slabs gave at most 24 tasks per colour.
3. **An OpenMP runner.** Python threads cost about 20 µs per task, and needed 116 ms instead of 30 on 96
   cores. `team.f90` calls the recorded Warp kernels from one OpenMP region, with a barrier after each stage.
4. **Neighbouring threads on neighbouring cores.** Linux numbers the cores of this node round-robin over the
   domains. Ordering the OpenMP places by domain took a 96-thread step from 49 to 32 ms
   (`place_order.txt`).
5. **No subnormal numbers.** FP32 times varied by a factor of two between batches. Numbers below 1e-38
   are handled by slow microcode. Flushing them to zero removed the scatter.

**What the CPU version still lacks.** Turning the compiler's vectorisation off does not change its speed,
which suggests scalar code (the machine code was not inspected). FP32 gains only from smaller arrays. Particle work is also not perfectly
balanced: with columns, the busiest thread scatters 1.3 times the average at this size.

## 11. Johnson-Cook plasticity on the CPU

The first plastic runs on the 96-core node were misleading. A step without any yielding took 21.9 ms on
48 cores and 20.3 ms on 96. Timing every stage showed two causes:

- **The symmetry planes were folded by one thread.** The elastic benchmark has no symmetry planes, so it
  could not show this. The fold now runs on all threads.
- **Clearing the grid was slow.** A Warp launch over four indices computes each index with integer divisions
  on a CPU. An inner loop over the last index cut this stage from 21 to 6 ms on the laptop in FP64.

| Taylor test, 1.38 million particles, FP64, ms per step | 48 cores | 96 cores |
|---|---|---|
| Before | 43.2 | 27.3 |
| After | 33.2 | 18.1 |

With 11 million particles, 24, 48 and 96 cores need 506, 256 and 134 ms, a speed-up of 3.8 from four times
the cores. The H100 needs 20.1 ms.

On 96 cores and 1.38 million particles G2P, which contains the plastic update, now takes 14.0 of 18.4 ms, and P2G 3.9
(`results/osc/cardinal_metal/cpu/stages.txt`). Cubic tiles spread the particles more evenly between threads
(busiest thread 1.27 instead of 1.95 times the mean) but were not faster.

**Sorting is not in these times.** The CPU version must sort before a particle can cross half a cell, here
every 46 steps, and one sort takes about 0.7 s because most of it runs on one thread. That adds about 15 ms
per step on 96 cores. The H100 sorts in 2 ms, and need not sort that often. The comparison without sorting is therefore kind to the CPU.

## 12. Checks inside the time step

**Particles that leave the grid.** Both transfers test the stencil of a particle first, freeze a particle that fails (NaN included) and report it when the
batch ends. Without this, a long batch could index outside the arrays. The cost on the laptop GPU is about 2 % of an FP32 step and up to 7 % in FP64. On the
H100 the elastic step changed by about 1 % at most. The limit has an allowance for rounding of 8 machine epsilons per cell of the same axis, because
x · (1/dx) can round to 9.000000000000002 cells when 9 are allowed. The stencil itself still fits half a cell further out, so no index can leave the grid.

**Two CPU threads must never reach the same node.** Warp's `atomic_add` on a CPU is `old = *p; *p += value`, without any locking, so additions can be lost.
In a test where two threads shared 18 nodes, up to 1 % of the grid mass was missing after a step. The tiles prevent this as long as no particle drifts by more than
one cell. The next sort is planned from the present speeds, and this plan implies a speed limit. G2P compares every particle with it. The team stops after the step in
which one exceeds it, sorts, and goes on.

**Every thread reports in its own place.** Unordered plain writes to one address are a data race, even if all threads write the same value. So each CPU thread
has its own pair of flags, which are read together after the barrier at the end of a step. On a GPU the kernels use `atomic_max`.

**An OpenMP team of the wrong size does not start.** Tasks are assigned by thread number, so with fewer threads than asked for some would never run.

**What the check costs in small runs.** Reading the flag at the end of `advance` makes the CPU wait for the GPU. Switching
only this line off shows the cost, GTX 1650 Ti, FP32, CUDA graph replay, ms per step:

| Particles | Steps per call | With the check | Without |
|---|---|---|---|
| 6,912 | 1 | 0.12 to 0.14 | 0.05 to 0.07 |
| 6,912 | 20 | 0.055 to 0.073 | 0.051 to 0.069 |
| 131,072 | 1 | 0.67 to 0.70 | 0.56 to 0.58 |
| 1,048,576 | 1 | 4.4 to 4.5 | 4.2 to 4.3 |

About a fifth of it is the wait, the rest is the copy. Pinned host memory saved less than 0.015 ms per call. Batches of 20 steps or more make the cost small.

**Limits as kernel arguments.** Kernels that computed the position limits themselves made the FP32 Johnson-Cook step 6.5 % slower on the laptop GPU (2.09 to
2.23 ms with 171,628 particles, repeated in both orders). Passing the finished limits avoids this. The reason was not studied.

## 13. The same steps for CPU and GPU

In the first comparison with Johnson-Cook plasticity the GPU ran steps 41 to 140 after a common state, and the CPU steps 4 to 18. The plastic work per step
differed by 5 % at 1.38 million particles and 2 % at 11 million. Now both run the same 20 steps from a restored state, and the plastic strain per step agrees to
four digits.

| Taylor test, H100 against 96 cores | FP64 before | FP64 now | FP32 before | FP32 now |
|---|---|---|---|---|
| 1.38 million particles | 7.0 | 7.9 | 12.7 | 14.8 |
| 11.0 million particles | 6.7 | 7.4 | 11.4 | 11.7 |

The ratios probably rose because the GPU particles are now freshly sorted in every batch, as the CPU ones always were. In a run
of 400 steps, sorting included, they are 11.6 and 22.6, and 8.3 and 13.1.

## 14. Repeat on the cluster

After version 0.2.1, all tests that apply passed on Linux with gfortran on 96 cores and on an H100 (`results/osc/cardinal_check`). Compared with the times in
the README:

- **H100:** elastic steps and FP64 Johnson-Cook steps are within about 1 %. FP32 Johnson-Cook steps were 13 to 16 % faster (0.95 against 1.10 ms, and 7.2 against
  8.6 ms). The laptop shows no such change between the two versions, so the cause is open. The README keeps the older, slower times.
- **96 cores:** the elastic medians are within about 7 %, FP64 Johnson-Cook is within 1 %, and FP32 Johnson-Cook was 9 % faster. One of five elastic FP32
  batches with 14.2 million particles took 102 ms instead of about 30, which is unexplained.

## 15. Materials in a file of their own

`solid.py` and `metal.py` each held a solver together with its constitutive law. Now `materials.py` holds the laws, and `mechanical.py` and
`thermomechanical.py` call them. The history of a particle, such as H or the plastic strain, is one Warp struct instead of several arrays.
"Old" below is the version before this change.

**The results did not change.** From the same start, 300 steps of 14 cases on 1 and 6 CPU threads (elastic in both strain forms, Johnson-Cook
with and without conduction, FP64 and FP32) give the same bits in position, velocity, history, stress and energy, on the laptop and on Linux.
GPU results differ by as much as two runs of the old version, because atomic additions have no fixed order. The Taylor test gives the
published lengths on all four grids to 2e-6 mm.

**One GPU kernel became slower at first.** On the H100, the FP64 Johnson-Cook step went from 2.02 to 2.37 ms with 1.38 million particles, all of it in G2P
(0.65 to 0.99 ms). The laptop GPU showed nothing. The struct was not to blame as such: the old version already took 0.90 ms for G2P *without*
conduction, although that is less work. So small changes in the source move the compiled kernel between a fast and a slow variant. Five
rewrites with the same arithmetic were timed (`results/osc/cardinal_split/cuda/variants.txt`). Writing out the initial yield stress, instead
of calling the full flow-stress function once more before the Newton loop, was fast with and without conduction: 0.63 and 0.56 ms.
What exactly the compiler does differently was not studied, so time this kernel again after changes.

**Speed now, old and new in alternating processes.**

| | Old, ms | New, ms |
|---|---|---|
| H100, elastic, 14.2 million, FP64 / FP32 | 10.03 / 3.90 | 10.03 / 3.90 |
| H100, Johnson-Cook, 1.38 million, FP64 / FP32 | 2.02 / 0.96 | 2.01 / 0.93 |
| 96 cores, elastic, 14.2 million, FP64 / FP32 | 30.3 / 29.3 | 30.2 / 29.1 |
| 96 cores, Johnson-Cook, 1.38 million, FP64 / FP32 | 18.4 to 18.9 / 14.8 to 14.9 | 18.1 to 20.2 / 15.3 to 17.4 |

Single batches of the last row scatter up to a factor of two. In an earlier job that differed only in the yield-stress lines, the new version had taken
18.2 / 14.3 ms, so no clear difference can be read from them. On the laptop, the fastest batches of five processes each agree within 2 % in 14 cases on
GPU and CPU. The other tables in this repository are from version 0.2.1, those of the A100 from version 0.2.0.

## 16. Floor and heat conduction

- **Floor.** Checking the two contact conditions one by one (see [soil.md](soil.md)) costs no measurable time. A landslide step with 229,920 particles takes 1.4 to 1.8 ms
  in FP32 and 5.6 to 6.5 ms in FP64 on the laptop GPU. One CPU thread needs 15 ms for 57,360 particles.
- **Heat conduction.** The conduction functions of `thermal.py` also serve `thermomechanical.py`. Moving them there left the results of the 14 cases of section 15 on the CPU
  the same bit by bit. On the GPU they differ as much as two runs of one version. A Johnson-Cook step with 580,047 particles on the laptop takes as long as before, median
  in ms: GPU FP64 46 to 49, GPU FP32 5.6 to 5.9, six CPU threads in FP64 88 to 97.
- This version has not run on the cluster.
