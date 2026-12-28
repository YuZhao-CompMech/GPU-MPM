# Soil and landslides

Purely mechanical: Drucker-Prager soil under gravity on a rigid floor with friction. No water, no heat.

```
python examples/soil.py column        # collapse of a column, against an experiment
python examples/soil.py landslide     # a slope that fails, on four grids, with up to three time steps
python examples/soil.py transfers     # energy lost on the way to the grid and back
python examples/soil_figures.py       # figures and animation
```

## Parts

| Part | Where |
|---|---|
| `DruckerPrager` law | `materials.py` |
| `gravity`, `floor=(axis, coordinate, friction)`, `history` with start values | options of `MechanicalMPM` |
| Start stress of soil at rest | `DruckerPrager.at_rest` |

A slope is modelled as a level floor with tilted gravity, so the floor always lies on grid nodes.

### The law

Yield is `tau + alpha p = k`, with tau = sqrt(s:s / 2) and the mean stress p, tension positive. alpha and k are chosen so that the
strength in plane strain is that of Mohr-Coulomb with the given friction angle and cohesion. In other stress states, such as a
triaxial test, a Drucker-Prager cone matched in this way is weaker or stronger than Mohr-Coulomb. The match assumes that the strain
along the third axis is zero and all plastic, which holds once the soil flows. Elastic strain there shifts the strength by a few per
mille at first.

- The strains are split as in the Johnson-Cook law, and both sides of the yield condition are linear in the plastic shear, so the
  return is one division and needs no iteration.
- Plastic volume change follows the dilation angle, which is zero by default.
- Soil cannot be pulled beyond the tip of the cone. The law then keeps track of the volume that has opened. Pressure returns only
  when this gap has closed. Without that, soil that lands after a jump would push too early.
- Yield is checked with the Kirchhoff stress, which is J times the Cauchy stress. J is the current volume over the start volume. The output
  is Cauchy stress. J cancels for the friction angle. Cohesion and tension limit, as Cauchy stresses, are the given values divided by J:
  soil that has swollen by 10 % keeps 91 % of its cohesion. Cohesion is not lost when soil opens and closes again.

**Rotation.** The law takes I + dt L as the deformation of a step. For a prescribed rotation, its determinant is 1 + (angle per step)², so
the volume would grow step by step. This does not happen in the solver. Particles move by dt times the grid velocity, and I + dt L is consistent with
the local affine velocity that MLS-MPM fits to it, so the stress sees and corrects any change of volume. In a free block that turns by 20 rad, J − 1 stays at the
0.001 of the centrifugal stretch for two time steps, while the prescribed rotation would add 0.08 and 0.04. `material_point`, which has
no grid, passes the deformation of the exact flow, exp(dt L), to the law.

### Gravity and floor

Gravity enters the particle-to-grid transfer, before walls act. The floor then works on each column of nodes that ends on it:

1. The node on the floor must not move down. If it would, it is stopped.
2. The normal velocities of the nodes one cell above and below must not add up to a downward motion. If they would, they are folded as at a symmetry plane.
3. The impulses of 1 and 2 add up to the normal impulse N. Each is zero or pushes up, so the floor does not pull. Friction takes away
   the slip at the wall, as far as an impulse of mu N can.
4. Nothing else acts along the floor. Friction also evens out the slip between the nodes above and below, with at most mu N / 8, the share
   of the lower node in the shape functions at the wall. Without this, the light lower node slides away alone, and a block that should stick creeps.

With 1 and 2, a particle at the height h (in cells, below one half) falls at most h times as fast as the node above it. So nothing can cross
the floor as long as no node moves by a whole cell in a step. The two conditions must be checked one by one: in their
sum, soil that rises could hide soil that falls through. The velocities along the floor are not folded, because then even a smooth floor that is
hardly touched would slow down soil that passes other soil.

As in most MPM codes, contact is felt on the grid, so it begins up to 1.5 cells above the floor.

## Checks

Checks 1 to 4 run as tests in `tests/test_soil.py`. Steady flow, rotation, rest, block and floor run on the CPU and on CUDA, the other
material points on the CPU only.

1. **One material point.** Shear at constant volume reaches the Mohr-Coulomb strength within 0.1 %, with and without cohesion.
   Soil that flows in plane strain grows by sin ψ per unit of shear within 1 %, for dilation angles ψ of 0°, 10° and 30°. This expected value does
   not use the constants of the law. A rotation leaves the stress unchanged.
   With dilation at constant volume the pressure rises as the closed solution says, within 1 %. Pulled-apart soil carries the tension of the tip of
   the cone and nothing more, and presses again only after the gap has closed.
2. **Soil at rest.** A 5 m layer with its start stress moves by less than 0.01 mm. The largest stress error is 0.5 kPa,
   0.5 % of the stress at the bottom. In the top row of particles, which carries only 2.5 kPa, that is 20 % of the local stress. Below it the local
   error is at most 6 %.
3. **Block on a slope.** The acceleration is within 1 % of g (sin θ − μ cos θ). Below the friction angle the block stays.
4. **Floor.** Random clouds of particles do not cross it. The impulses obey the contact and friction laws, and the grid gains no energy.
   Without friction, or with a tiny normal impulse, the velocities along the floor stay.
5. **Column collapse** against an experiment, next section.

## Collapse of a column of rods

Nguyen, Bui and Fukagawa [1] let columns of aluminium rods collapse. The rods can only move in the plane, so this is true plane
strain, unlike sand between glass plates. They measured unit weight 20.4 kN/m³, friction angle 21.9°, E = 5.84 MPa and Poisson's
ratio 0.3. The simulation uses these numbers. Two inputs are assumptions:

- **Bed friction.** The paper does not give it. The runs use the friction angle of the rods, tan 21.9° = 0.40.
- **No dilation.** The paper gives a dilation angle of 5° to 7°. Rods that flow for a long time cannot keep dilating, but a constant angle
  in this law would let them, see the last table of this section.

No parameter was fitted to the measured shape.

![Surface at rest for three grids and the experiment](../figures/column_collapse.png)

Column of 200 mm × 100 mm. The error is the height difference at the 18 points read from their figure 12:

| Cell | Particles | Root mean square | In % of the column height | Largest | Run-out |
|---|---|---|---|---|---|
| 5 mm | 19,200 | 3.2 mm | 3.2 % | 5.5 mm | 422 mm |
| 2.5 mm | 76,800 | 2.0 mm | 2.0 % | 4.0 mm | 472 mm |
| 1.25 mm | 307,200 | 1.65 mm | 1.65 % | 4.7 mm | 498 mm |

Run-out is the farthest particle. The paper gives about 475 mm, so the finest grid runs 5 % too far. Heights here and below come from the current volume J V₀ of the particles
in slices of 5 mm, or 1 m for the landslide.

Taller columns run out less than in the experiment:

| h0 / d0 | Cell | d / d0 | experiment | h / h0 | experiment |
|---|---|---|---|---|---|
| 1 | 5 mm | 3.22 | 4.25 | 0.75 | 0.70 |
| 1 | 2.5 mm | 3.72 | 4.25 | 0.71 | 0.70 |
| 1 | 1.25 mm | 3.98 | 4.25 | 0.70 | 0.70 |
| 2 | 5 mm | 5.29 | 7.30 | 0.47 | 0.44 |
| 2 | 2.5 mm | 6.26 | 7.30 | 0.47 | 0.44 |
| 2 | 1.25 mm | 6.72 | 7.30 | 0.47 | 0.44 |

The experimental values are the fitted formulas of the paper. On the finest grid the final height is within 0.1 % and 5.6 % too large, and the run-out is
6 and 8 % too short. Refining the grid still lengthens it, so part of the gap is the grid. The rest was not studied. A constant
friction angle, the unknown bed friction and single rods that roll ahead are possible reasons.

What the unknown inputs do, on the 2.5 mm grid:

| Bed friction | Dilation angle | Surface error | Run-out |
|---|---|---|---|
| 0.20 | 0° | 4.7 mm | 718 mm |
| 0.30 | 0° | 2.0 mm | 556 mm |
| 0.40 | 0° | 2.0 mm | 472 mm |
| 0.60 | 0° | 3.1 mm | 395 mm |
| 1.00 | 0° | 3.4 mm | 362 mm |
| 0.40 | 3° | 5.1 mm | 521 mm |
| 0.40 | 6° | 12.7 mm | 573 mm |

With a constant dilation angle of 3° or 6° the volume at rest is 15 % or 33 % larger than at the start. Real rods stop dilating after a small strain.

On this grid the run-outs in FP64 and FP32 differ by less than 0.1 mm. A half and a quarter of the time step give 471 and 465 mm, with
surface errors of 2.4 and 2.7 mm. The landslide section explains why.

## Landslide

A made-up slope with round numbers for a weak soil, not a real site. Every value is at the top of `examples/soil.py`:

| | |
|---|---|
| Slope | 20 m high, 45°, 20 m of level ground behind the crest, smooth back wall |
| Soil | density 1900 kg/m³, E = 10 MPa, Poisson's ratio 0.3, friction angle 20°, cohesion 5 kPa, no dilation |
| Bed | friction tan 20° = 0.36 |
| Start | each column carries its own weight, horizontal stress 1 − sin φ times the vertical one. Released at t = 0 |
| Time | 15 s. The toe stops within 8 s |

![Landslide, coloured by plastic strain](../figures/landslide.gif)

The bands were level at the start:

![Bands that were level at the start](../figures/landslide_layers.png)

![Surface at rest on four grids](../figures/landslide_grids.png)

| Cell | Particles | Steps | Run-out | GPU time, GTX 1650 Ti, FP32 |
|---|---|---|---|---|
| 1 m | 14,280 | 4,950 | 18.3 m | 2 s |
| 0.5 m | 57,360 | 9,930 | 21.2 m | 5 s |
| 0.25 m | 229,920 | 19,830 | 23.1 m | 36 s |
| 0.125 m | 920,640 | 39,660 | 23.7 m | 279 s |

Run-out is how far the toe moves beyond the foot of the slope, where the soil is 0.5 m high. It grows by 2.9, 1.9 and 0.6 m from grid to
grid. Coarse grids stop too early, because the thin toe is only one cell high there.

From 8 s to 15 s the toe moves by less than 1 cm in every run. The slope behind it is not completely still: the fastest particle has 0.01 to 0.2 m/s
in this time, with less than 0.1 % of the largest kinetic energy. It is probably slow elastic swinging of the slope, which has no damping.

**Shorter time steps**, with the same grid and the same physical time:

| Cell | Time step as above | Half | Quarter |
|---|---|---|---|
| 1 m | 18.3 m | 17.8 m | 17.0 m |
| 0.5 m | 21.2 m | 20.4 m | 19.8 m |
| 0.25 m | 23.1 m | 22.9 m | 22.3 m |
| 0.125 m | 23.7 m | 23.8 m | |

On a coarse grid a shorter step gives a shorter run-out, by up to 7 %. The likely reason is the transfer. Each step carries the velocities
to the grid and back, which smooths them over a few cells, and more steps in the same time smooth more. `soil.py transfers` shows this
without any stress: a shear wave 12 cells long keeps 50 % of its energy after 200 steps and 25 % after 400 steps in the same time, a wave
48 cells long keeps 99.7 and 99.4 %. So on a fixed grid, the limit of ever shorter steps is not the right answer. Grid and step must be refined together,
as in the first table. The effect shrinks with the cell size, and on the finest grid half the step changes the run-out by 0.1 m.

The two finest grids give run-outs of about 22 to 24 m over the time steps tested, the finest one 23.7 to 23.8 m. So grid and time step matter less and less,
but full convergence has not been shown.

## Limits

- The friction angle does not depend on strain or speed. There is no softening, so real slides that weaken along a slip surface run farther.
- The width of a shear band depends on the grid, as in any model without an internal length.
- There is no water pressure.
- The slope starts with a guessed stress and fails at once. The run says nothing about when a slope fails or about its factor of safety.
- A stiff, tall, elastic block near its friction angle can keep vibrating and creep down the slope. This happened for a block half
  as high as long, at 30° with friction 0.6 and 0.7. It stopped for a flat block, for zero Poisson's ratio and for a three times
  smaller step. Elastic bodies under Coulomb friction are known to vibrate like this, and there is no damping here to stop it.
  In the soil runs plastic flow takes nearly all of the energy, and the toe stops.
- With a constant dilation angle the soil swells without end while it flows. Use zero for large deformation.
- `gravity` cannot be combined with heat conduction. The solver raises an error.

## Reference

[1] C. T. Nguyen, H. H. Bui, R. Fukagawa, "Failure mechanism of true 2D granular flows", Journal of Chemical Engineering of Japan 48
(2015), [doi:10.1252/jcej.14we358](https://doi.org/10.1252/jcej.14we358), [arXiv:1512.05180](https://arxiv.org/abs/1512.05180).
`results/soil/nguyen2015_profile.csv` holds the points read from the vector graphics of figure 12.
