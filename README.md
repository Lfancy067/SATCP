<!-- SPDX-FileCopyrightText: 2026 Fan Liu -->
<!-- SPDX-License-Identifier: MIT -->

# SATCP: Secant–Approximate-Tangent Curvature Predictor

This repository accompanies the following manuscript.

> Fan Liu, Qinglin Duan, Dongyuan Gui, and Xida Fan. *A curvature-aware predictor with Newton information reuse for efficient arc-length tracing of geometrically nonlinear structural responses*. Manuscript submitted to *Computers & Structures*.

The MATLAB drivers implement SATCP and the exact tangent predictor (ETP) within Kadapa's `ArcLengthMethod` framework. The legacy FEniCS/DOLFIN solver implements SATCP for the two shell benchmarks in Sections 4.6 and 4.7.

The contribution of this work is the SATCP predictor and its integration into the MATLAB and FEniCS solvers. The benchmarks use established finite element formulations.

## Repository contents

```text
SATCP/
├── README.md
├── LICENSE.md
├── THIRD_PARTY_NOTICES.md
├── CITATION.cff
├── .gitignore
├── LICENSES/
│   ├── MIT.txt
│   ├── ArcLengthMethod-MIT.txt
│   ├── LGPL-3.0-or-later.txt
│   └── GPL-3.0-or-later.txt
├── results/
│   ├── README.md
│   ├── Example6_present.dat
│   ├── Example7_present_t12_7.dat
│   ├── Example7_present_t6.35.dat
│   ├── load_displacement12.7.pdf
│   ├── load_displacement6.35.pdf
│   └── semi_cylindrical_shell_load_displacement.pdf
├── Example6.py
├── Example7.py
├── Present_solver.py
├── main_arclength_ETP.m
├── solve_arclength_split.m
└── main_arclength_Present.m
```

### Source files

- `Present_solver.py`  
  Legacy FEniCS/DOLFIN implementation of the SATCP force-control arc-length solver.

- `Example6.py`  
  Pinched semi-cylindrical shell benchmark described in Section 4.6.

- `Example7.py`  
  Hinged cylindrical panel benchmark described in Section 4.7.

- `main_arclength_ETP.m`  
  MATLAB driver for ETP in Kadapa's `ArcLengthMethod` framework.
  
- `main_arclength_Present.m`  
  MATLAB driver for SATCP in Kadapa's `ArcLengthMethod` framework.

- `solve_arclength_split.m`  
  Shared Newton corrector for both MATLAB drivers. Each correction uses one tangent factorisation for two right-hand sides. SATCP retains the unit reference-load response from the last correction of an accepted step to construct the next predictor.

### Reference results

- `results/Example6_present.dat`  
  Load–displacement data for the pinched semi-cylindrical shell benchmark.

- `results/semi_cylindrical_shell_load_displacement.pdf`  
  Load–displacement curve for the pinched semi-cylindrical shell benchmark.

- `results/Example7_present_t12_7.dat`  
  Load–displacement data for the hinged cylindrical panel with a thickness of 12.7 mm.

- `results/load_displacement12.7.pdf`  
  Load–displacement curve for the hinged cylindrical panel with a thickness of 12.7 mm.

- `results/Example7_present_t6.35.dat`  
  Load–displacement data for the hinged cylindrical panel with a thickness of 6.35 mm.

- `results/load_displacement6.35.pdf`  
  Load–displacement curve for the hinged cylindrical panel with a thickness of 6.35 mm.

## Legacy FEniCS implementation

### Requirements

Both shell drivers require Python 3, legacy FEniCS/DOLFIN 2019.x, UFL, NumPy and MUMPS. The hinged panel driver (`Example7.py`) also requires Matplotlib.

Run the shell examples from the directory containing these three files.

```text
Example6.py
Example7.py
Present_solver.py
```

For the pinched semi-cylindrical shell, run

```bash
python3 Example6.py
```

For the hinged cylindrical panel, run

```bash
python3 Example7.py
```

By default, `Example7.py` runs the 12.7 mm panel with `END_ACCEPTED_ARC_LENGTH_BY_DS0 = 60.0`. For the 6.35 mm panel, set `t = Constant(6.35)` and `END_ACCEPTED_ARC_LENGTH_BY_DS0 = 40.0`. To save its load–displacement data, also set `SAVE_DAT = True` and `DATA_FILENAME = "Example7_present_t6.35.dat"`.

### Recovering the approximate-tangent predictor

To run the approximate-tangent predictor (ATP), set `phi_max=0.0` in the call to `force_control`. This suppresses the curvature rotation and uses the approximate tangent as the predictor direction. ATP uses the same corrector, convergence criterion, step-size rule and restart procedure as SATCP.

## MATLAB implementation

Both MATLAB drivers use the finite element routines and benchmark inputs from [Kadapa's `ArcLengthMethod` framework](https://github.com/chennachaos/ArcLengthMethod/tree/b250d639ce7bd497d568eb262b8df6cb723e273c).

1. Download or check out upstream commit `b250d639ce7bd497d568eb262b8df6cb723e273c`.
2. Copy `main_arclength_Present.m`, `main_arclength_ETP.m` and `solve_arclength_split.m` into the upstream working directory, replacing the upstream split corrector with the version supplied here.
3. In MATLAB, set that directory as the current folder and run `main_arclength_Present` for SATCP or `main_arclength_ETP` for ETP. Both drivers select the 215° circular arch by default. To select another benchmark, set `fname` near the top of the driver to the corresponding input filename.

To run ATP, set `phiMax = 0.0;` in `main_arclength_Present.m` and run that driver.

## Reproducibility scope

The MATLAB package provides SATCP and ETP. ATP is available in both MATLAB and Python by setting the maximum turning angle to zero. The Python package also includes the shell benchmark drivers and their SATCP reference paths. SHCEP, SEP and QEP are additional comparison predictors in the manuscript and have no separate drivers in this repository.

CPU times depend on the operating system, compiler, linear algebra backend and hardware. Compare timings obtained in the same computing environment.

## Licences

The following licences apply to the files in this repository.

| File or material | Licence |
|---|---|
| `Present_solver.py` | MIT |
| `main_arclength_Present.m` | MIT, retaining the upstream Kadapa notice |
| `main_arclength_ETP.m` | MIT, retaining the upstream Kadapa notice |
| `solve_arclength_split.m` | MIT, retaining the upstream Kadapa notice |
| `Example6.py` | LGPL-3.0-or-later |
| `Example7.py` | LGPL-3.0-or-later |
| Repository documentation | MIT |

`Example6.py` and `Example7.py` are adapted from the nonlinear Naghdi cylindrical-shell demonstration of FEniCS-Shells. Their file headers identify the upstream source and the modifications.

The complete licence texts and copyright notices are provided in `LICENSES/`. File-level SPDX identifiers and copyright notices govern individual files. See `LICENSE.md` and `THIRD_PARTY_NOTICES.md` for details.

## Citation

For the software citation, use [CITATION.cff](CITATION.cff). The associated manuscript can be cited as follows.

> Fan Liu, Qinglin Duan, Dongyuan Gui, and Xida Fan. *A curvature-aware predictor with Newton information reuse for efficient arc-length tracing of geometrically nonlinear structural responses*. Manuscript submitted to *Computers & Structures*.

## References and acknowledgements

The shell benchmark implementations draw on the following works:

1. J. S. Hale, M. Brunetti, S. P. A. Bordas, and C. Maurini, “Simple and extensible plate and shell finite element models through automatic code generation tools”, *Computers & Structures*, 209 (2018), 163–181.
2. D. N. Arnold and F. Brezzi, “Locking-free finite element methods for shells”, *Mathematics of Computation*, 66 (1997), 1–14.
3. P. Betsch, A. Menzel, and E. Stein, “On the parametrization of finite rotations in computational mechanics: a classification of concepts with application to smooth shells”, *Computer Methods in Applied Mechanics and Engineering*, 155 (1998), 273–305.
4. M. S. Alnæs et al., “The FEniCS Project Version 1.5”, *Archive of Numerical Software*, 3 (2015).

The MATLAB implementation is designed for integration with Chennakesava Kadapa's open-source `ArcLengthMethod` framework.
