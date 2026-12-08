# floatRigidBody_sweeps

Parameter sweeps of `floatRigidBody`, comparing moorFV's partitioned
(`FvBeamNewmark`) and monolithic (`beamFoamCoupled`) coupling of the box and
its mooring line. Like `rigidBodyEndTwist`, each case is run with both
couplings.

```sh
./Allrun [stiffness|period|outer|residual|animation]   # generate, run (NJOBS=10), summarise
./summarise.py [sweep ...]                    # summary only; all sweeps also go to summary.txt
./Allclean
../plot_floatRigidBody_sweeps.py              # plots (Spyder, or SAVE_FIGURES = True)
```

Each case runs serially on one core and takes about 75 minutes with ten
running at once.

## Setup (`base`)

`base` is `../floatRigidBody/floatRigidBody_monolithic`: a
0.1 × 0.05 × 0.05 m box floats half submerged in a 1 m tank of water
0.15 m deep. It is free to surge, heave and pitch. One line runs from the tank
floor at (0.25, −0.15) to the box at (0.45, −0.025):

- length 0.236 m
- radius 1 mm
- E = 5e6 Pa, so EA/L = 66.6 N/m
- no pretension

StokesII waves are 0.02 m high with a 1 s period, ramped up over 2 s. The run
lasts 10 s, with 3 PIMPLE outer correctors and the time step set by Courant
number (at most 2 ms).

`makeCases` changes only:

- **Solver type:** the `solver` type in `constant/dynamicMeshDict`.
- **Line stiffness:** E and G = E/2.8 in `beamInit/makeBeams`. `beamInit`
  rebuilds the line for each case.
- **Wave period:** `wavePeriod` in `constant/waveProperties`.
- **PIMPLE:** `nOuterCorrectors` (outer sweep); for the residual sweep also
  `momentumPredictor yes` and a `residualControl` block in
  `system/fvSolution`.
- **Writes:** the sweep cases write fields at 5 and 10 s only, because all
  results come from the function objects in `postProcessing`. The animation
  cases write compressed fields every 0.05 s.

The box mass in `constant/dynamicMeshDict` balances the base line's weight on
the box (0.00447 N). It is not changed for the other stiffnesses, because the
line's weight on the box changes very little with E.

## Sweeps

- `stiffness`: line E (and G) relative to base, 1 s waves. Values: 0.25, 1, 4,
  16, 64, 256, 1024
- `period`: wave period (s), base line. Values: 0.5, 0.6, 0.8, 1.0, 1.25, 1.5
- `outer`: PIMPLE outer correctors (`nOuterCorrectors`), base line and
  waves. Values: 1, 2, 3
- `residual`: up to 100 PIMPLE outer correctors, stopped by `residualControl`
  (`nOuter100`), base line and waves
- `timestep`: time step and PIMPLE outer correctors, with coupling
  relaxation. Not made or run by default: see below
- `animation`: none: base, for ParaView (`case.foam`)

- **Stiffness sweep:** the line's axial mode on the box, sqrt(EA/(L m)), goes
  from 12 to 740 rad/s. At the top of the range that is 8.5 ms per period, or
  4 to 8 time steps.
- **Period sweep:** the wavelength goes from 0.39 to 1.7 m, starting near the
  box's heave period (roughly 0.4 s). The longest period stops at an Ursell
  number of about 18, inside StokesII's range.
- **Outer corrector sweep:** whether the monolithic coupling, which solves
  the line and the box together, can run with fewer PIMPLE outer correctors
  than the partitioned one.
- **Residual sweep:** let PIMPLE iterate to convergence instead of a fixed
  number of correctors. It stops once the initial residual of the
  corrector's U solve is below 1e-5 (`tolerance 1e-5; relTol 0`), then runs
  one final corrector. The momentum predictor is switched on, as otherwise U
  is never solved and its residual never checked. p_rgh has the same
  tolerance, but OpenFOAM checks the last pressure solve of the corrector,
  which is converged to the p_rgh solver tolerance (about 1e-8), so in
  practice U decides. The tolerance comes from a probe with 12 correctors:
  the U residual falls from about 3e-2 to 1e-3, 3e-5 and 2e-6 in the first
  four correctors, then levels off near 1e-7 (the U solver's tolerance is
  1e-6).
- **Timestep sweep:** coupling relaxation stabilises one outer corrector, but
  the relaxed load lags, so the results may depend on the time step. Both
  couplings use relaxation 0.4: partitioned `accelerationRelaxation`, and
  monolithic `fluidRelaxation` (moorFV's `beamFoamCoupled`, which relaxes the
  fluid load only, the beam being implicit). Cases `n<nOuter>_Co<maxCo>`:
  1, 2 and 3 outer correctors at (maxCo, maxDeltaT) = (0.5, 0.002), (0.25,
  0.001) and (0.1, 0.0004). Base steps at maxDeltaT nearly all the time
  (Co ≤ 0.51), so both limits are cut together. Cases `n3_Co<maxCo>_r1` are
  unrelaxed with 3 correctors; the monolithic one at maxCo 0.1 is the
  reference that `summarise.py` compares every case with (heave difference
  and amplitudes for t ≥ 5 s). Fields are written at 10 s only and the solver
  log is gzipped as it runs (`log.interFoam.gz`).

  Run it with `./runTimestep` (`NJOBS`, default 8, runs at once; longest
  first). It needs a moorFV library with `fluidRelaxation` (moorFV 88f3636 or
  later) and stops if the first `libfiniteVolumeBeamMooring` on the library
  path lacks it. `MOORFV_LIBDIR=dir` puts a separately built copy first,
  e.g. while running cases have the installed one loaded. Estimated cost,
  scaling the `outer` sweep's run times by the number of steps: about
  50 CPU hours, about 7 h with 8 jobs (the longest case alone takes about
  5 h), and about 1.5 GB of disk.

## Output

`summary.txt` (from `summarise.py`) gives, for each case and coupling:

- status and the time reached
- time steps
- PIMPLE outer correctors per step (mean)
- beam Newton iterations per step (mean and max, over all outer correctors)
  and in total
- run time
- surge, heave and pitch amplitudes for t ≥ 5 s
- the largest line tension
- the largest partitioned−monolithic heave difference for t ≥ 5 s, relative to
  the heave amplitude

The Newton counts come from the `beamSolverIterations` function object.

## Results (30 Oct 2026)

`summary.txt` has the full table. 19 of 28 runs reached 10 s:

| Case             | Partitioned                | Monolithic     |
| ---------------- | -------------------------- | -------------- |
| Ex0.25           | finished, 12.1 Newton/step | finished, 12.8 |
| Ex1 (= T1)       | crashed 2.61 s             | finished, 12.6 |
| Ex4              | finished, 11.9             | crashed 6.75 s |
| Ex16             | crashed 6.29 s             | crashed 3.28 s |
| Ex64             | crashed 1.97 s             | crashed 6.09 s |
| Ex256            | finished, 11.5             | finished, 13.6 |
| Ex1024           | finished, 11.2             | finished, 13.5 |
| T0.5             | crashed 6.61 s             | crashed 3.74 s |
| T0.6             | finished, 12.2             | finished, 14.0 |
| T0.8             | finished, 12.1             | finished, 13.5 |
| T1.25            | finished, 11.9             | finished, 12.5 |
| T1.5             | finished, 11.9             | finished, 12.1 |
| animation (base) | finished, 12.0             | finished, 12.6 |

Every crash is the beam's Newton solve failing, either hitting 200
iterations or diverging. 8 of the 9 happen while the line is touching the
tank floor:

- **Contact chatter:** the number of line cells in contact flips between
  two values (for example 3, 4, 3) from one Newton iteration to the next.
- **Line on the floor:** most of the line is lying on the floor. This
  happens with the stiffer lines (Ex16, Ex64 monolithic) and in the short
  waves (T0.5). The line has no pretension, so it buckles when the box
  moves back towards the anchor.

Only Ex64 partitioned fails with no floor contact.

Whether a borderline case survives depends on the exact time steps:

- Ex1 partitioned crashes here but finishes in `animation/partitioned` and
  in `../floatRigidBody`. The only difference is the write interval, and
  `adjustableRunTime` shortens steps to land on write times.
- Ex1 and T1 are the same case and crash identically, so the runs are
  deterministic.

In the finished runs, monolithic takes 2–20% more Newton iterations per step
than partitioned. The difference is largest for the stiffest lines and the
0.6 s waves. Run times are within 7% of each other because the
CFD dominates. Where both couplings finish, the heave differs by 0.2–1.5% of
its amplitude, except at T0.6 (17%, the largest pitch response).

## Outer corrector results (1 Dec 2026)

Run with a newer build than the results above: the largest line tension is
0.028 N here against 0.11 N there, with the same heave and pitch, so compare
`outer` runs only with each other (`nOuter3` is the baseline).

| Outer correctors | Partitioned                         | Monolithic                          |
| ---------------- | ----------------------------------- | ----------------------------------- |
| 1                | finished, 4.7 Newton/step, 1398 s   | crashed 0.34 s                      |
| 2                | finished, 8.7 Newton/step, 2631 s   | finished, 8.7 Newton/step, 2610 s   |
| 3                | finished, 11.7 Newton/step, 3706 s  | finished, 12.7 Newton/step, 3658 s  |

- **One corrector:** monolithic crashes. From about 0.22 s the box's heave
  velocity changes sign and roughly doubles every 6 time steps, until the
  time step collapses: the added-mass instability of a light body (0.124 kg,
  half submerged) coupled explicitly to the fluid. `beamFoamCoupled` holds
  the fluid force fixed during its solve and does not apply
  `accelerationRelaxation`. `FvBeamNewmark` does (0.4 here), so partitioned
  finishes, with its heave within 2.9% of the 3-corrector run.
- **Two correctors:** monolithic heave is within 1.3% of the 3-corrector
  run (partitioned 4.4%), with about 30% less run time. The 3-corrector
  pair ran 2 cases at once, the others 4, so run times are approximate.
- Without fluid forces (`../rigidBodyEndTwist/moorFV`,
  `../rigidFlexibleManipulator/moorFV`), monolithic with one corrector
  matches three to round-off.

## residualControl results (3 Dec 2026)

Same build as the `outer` runs; heave difference is the largest difference
from `outer/nOuter3/monolithic` for t ≥ 5 s, over its heave amplitude.

| Run | Outer correctors per step (mean / max) | Newton total | Run time | Heave difference |
| --- | --- | --- | --- | --- |
| `nOuter100` partitioned (absolute tolerance) | 13.3 / 100 | 199059 | 16890 s | 1.7% |
| `nOuter100` monolithic (absolute tolerance) | 13.8 / 100 | 284223 | 17577 s | 1.3% |
| `relTol0.1` partitioned | 3.0 / 3 | 59711 | 3863 s | 3.5% |
| `relTol0.1` monolithic | 3.0 / 3 | 64408 | 3871 s | 0.014% |
| `outer/nOuter3` partitioned (for comparison) | 3 | 59678 | 3706 s | 3.5% |

- **Absolute tolerance (`nOuter100`):** stalls once the waves arrive. Ux and
  Uz converge in about 3 correctors, but Uy, across the tank where the flow is
  almost zero, levels off at 1e-4 to 1e-3, and OpenFOAM tests the largest
  component. About 360 steps ran all 100 correctors by t = 4.5 s. The U
  tolerance was raised from 1e-5 to 1e-4 while running (at t ≈ 5.27 s
  partitioned, 5.04 s monolithic; `residual/nOuter100/README_toleranceChange`),
  which cut most steps to 4 correctors, but some still hit 100. Result: 4.6 to
  4.8 times the run time of 3 correctors. The two couplings come closer (heave
  difference 2.3% against 3.5% with 3 correctors).
- **relTol 0.1:** every step stops after exactly 3 correctors (U always falls
  more than tenfold in the first one), so it reproduces the 3-corrector runs,
  about 5% slower because the momentum predictor is on.

## Timestep results (7 Dec 2026)

Run with moorFV 88f3636 (`fluidRelaxation`). All 24 runs reached 10 s.
Largest heave difference from the reference (`n3_Co0.1_r1` monolithic) for
t ≥ 5 s, over the reference heave amplitude, partitioned / monolithic:

| Case | maxCo 0.5 | maxCo 0.25 | maxCo 0.1 |
| --- | --- | --- | --- |
| 1 corrector, r = 0.4 | 7.1% / 7.2% | 3.5% / 3.1% | 0.9% / 0.9% |
| 2 correctors, r = 0.4 | 10% / 6.3% | 10% / 2.6% | 14% / 0.3% |
| 3 correctors, r = 0.4 | 6.8% / 5.1% | 5.4% / 2.3% | 6.2% / 0.3% |
| 3 correctors, unrelaxed | 4.2% / 4.2% | 2.5% / 2.1% | 0.9% / reference |
| Run time, 1 corrector / 3 unrelaxed (monolithic) | 1.7k / 5.6k s | 3.8k / 9.8k s | 8.8k / 23.3k s |

- **One corrector:** relaxation keeps monolithic stable at every time step
  (unrelaxed it crashes at 0.34 s, see above). Its error falls with the time
  step (7%, 3%, 0.9%), and the two couplings agree with each other to within
  0.2–1.0% of the amplitude.
- **Monolithic with 2 or 3 correctors:** converges to the reference as the
  time step falls (0.3% at maxCo 0.1); relaxation adds little error.
- **Partitioned with 2 or 3 correctors and relaxation:** does not converge
  with the time step. The box drifts further in surge than the reference,
  by 22 mm (2 correctors) and 9 mm (3 correctors) at 8–10 s for maxCo 0.1.
  Most of the heave difference is this drift: the box meets the
  1.09 m wave at a shifted phase, which accounts for 1.24 of the 1.39 mm
  (2 correctors) and 0.53 of the 0.61 mm (3 correctors). The heave amplitude
  itself is within 1%. Unrelaxed partitioned and one-corrector partitioned do
  not drift (under 1 mm), so the drift comes from relaxation combined with
  more than one corrector. The cause has not been found.
- **Cost:** one corrector at a smaller time step is cheaper for the same
  accuracy than three at a larger one (monolithic 0.9% in 8.8k s at maxCo 0.1,
  against 2.1% in 9.8k s for 3 unrelaxed correctors at maxCo 0.25).

Plots: `../plot_floatRigidBody_timestep.py` (histories of `n2_Co0.1`,
`n3_Co0.1` and `n1_Co0.1` against the reference, and the heave difference
against maxCo and run time).
