# CLAUDE.md

## Project Overview

Adaptive Conformation Sampling is a research codebase implementing evolutionary algorithms for protein structure prediction (de novo conformation sampling). It accompanies the manuscript "Adaptive Stochastic Optimization to Improve Protein Conformation Sampling" by Ahmed Bin Zaman, Toki Tahmid Inan, Kenneth De Jong, and Amarda Shehu.

The project uses PyRosetta for molecular dynamics and energy scoring, implementing multiple Hybrid Evolutionary Algorithm (HEA) variants with different selection strategies and a Subpopulation Evolutionary Algorithm (SP-EA+).

**License:** MIT
**Dataset:** https://ieee-dataport.org/open-access/adaptive-conformation-sampling-dataset-zamantcbb21

## Directory Structure

```
.
├── configs/                    # INI configuration files for each algorithm
│   ├── hea_ad.ini             # HEA-AD (adaptive, dual targets)
│   ├── hea_tr.ini             # HEA-TR (truncation selection)
│   ├── hea_us.ini             # HEA-US (uniform stochastic)
│   ├── hea_fp.ini             # HEA-FP (fitness proportional)
│   ├── hea_qt.ini             # HEA-QT (quaternary tournament)
│   ├── spea.ini               # SP-EA+ (subpopulation-based)
│   └── relax_analysis.ini     # FastRelax analysis
├── modules/                    # Core Python modules
│   ├── __init__.py
│   ├── io.py                  # I/O utilities (FASTA parsing)
│   ├── population.py          # Population generation (single target)
│   ├── population_meta.py     # Population generation (2 targets)
│   ├── population_meta_4.py   # Population generation (4 targets)
│   ├── improvement.py         # Local search (single target)
│   ├── improvement_meta.py    # Local search (2 targets)
│   ├── improvement_meta_4.py  # Local search (4 targets)
│   ├── selection.py           # Selection operators (truncation, FP, QT, US)
│   ├── tribal_utility.py      # Leader clustering for subpopulations
│   └── tribal_competition.py  # Subpopulation competition operators
├── hea_ad.py                  # Main script: HEA-AD algorithm
├── hea_tr.py                  # Main script: HEA-TR algorithm
├── hea_us.py                  # Main script: HEA-US algorithm
├── hea_fp.py                  # Main script: HEA-FP algorithm
├── hea_qt.py                  # Main script: HEA-QT algorithm
├── spea.py                    # Main script: SP-EA+ algorithm
├── relax_analysis.py          # FastRelax energy bias analysis tool
├── README.md
└── LICENSE
```

## Dependencies

- **Python 3**
- **PyRosetta** — molecular dynamics, energy scoring, structure manipulation
- **NumPy** — numerical operations in selection operators
- **BioPython** (`Bio.PDB`) — used in `relax_analysis.py` only

There is no `requirements.txt`, `setup.py`, or `pyproject.toml`. Dependencies must be installed manually. PyRosetta requires a license from RosettaCommons.

## How to Run

Each algorithm is a standalone Python script that reads its configuration from an INI file in `configs/`:

```bash
python hea_ad.py    # runs HEA-AD using configs/hea_ad.ini
python hea_tr.py    # runs HEA-TR using configs/hea_tr.ini
python spea.py      # runs SP-EA+ using configs/spea.ini
```

Before running, update the INI config file to set correct paths for:
- FASTA file (`fastaPath`)
- PDB file(s) (`pdbPath`, `pdb1Path`, `pdb2Path`)
- Fragment files (`fragmentFile`)
- Output directory (`filePrefix`)

## Algorithm Variants

| Script | Selection Strategy | Targets | Key Feature |
|--------|-------------------|---------|-------------|
| `hea_ad.py` | Adaptive (switches between all 4) | 2 | Dynamically switches selection operator every 15 generations based on convergence rate |
| `hea_tr.py` | Truncation with elitism | 1 | Deterministic, retains top fraction of parents |
| `hea_us.py` | Uniform stochastic | 1 | Random uniform selection |
| `hea_fp.py` | Fitness proportional | 1 | Probability proportional to fitness |
| `hea_qt.py` | Quaternary tournament | 1 | 4-way tournament selection |
| `spea.py` | Truncation + tribal competition | 2 | Subpopulation-based with leader clustering and free-energy competition |

## Architecture and Data Flow

All algorithms follow this pipeline:

```
1. Initialize PyRosetta
2. Read INI config (configparser)
3. Load protein data (FASTA sequence + native PDB structures)
4. Convert to centroid representation
5. Create score function + fragment mover
6. Generate initial population (2-stage Metropolis Monte Carlo)
   Stage 1: Fixed moves from extended chain (score0)
   Stage 2: Successive failure-based MMC on stage 1 output (score1)
7. Evolutionary loop (until evaluation budget exhausted):
   a. Mutation via Molecular Fragment Replacement (MFR)
   b. Greedy local search (improvement)
   c. Selection
   d. Bookkeeping (track best RMSD, energy, coordinates)
8. Convert best poses back to full-atom representation
9. Write output PDB and metrics files
```

## Code Conventions

### Style
- **snake_case** for functions and variables
- **CamelCase** for class names
- Google-style docstrings with `Args:`, `Returns:`, `Raises:` sections
- File headers include `# author:` and `# since:` lines
- No linter or formatter configuration is present

### Patterns
- **Class-based modules**: `Population` and `Improvement` classes encapsulate algorithm state and bookkeeping (energy evaluations, best RMSD tracking)
- **Configuration externalization**: All runtime parameters live in INI files, not hardcoded
- **Bookkeeping pattern**: Classes track cumulative statistics (`total_energy_evals`, `min_ca_rmsd`, `last_op_energy_evals`) across operations
- **PyRosetta Mover pattern**: Fragment movers, switch movers, and trial movers are composed to build the mutation pipeline
- **Pose.assign()**: Deep copies of PyRosetta Pose objects use `.assign()` rather than Python copy

### Module Variants
The codebase uses parallel module variants for different target counts rather than parameterized generics:
- `population.py` / `population_meta.py` / `population_meta_4.py` — 1, 2, or 4 native targets
- `improvement.py` / `improvement_meta.py` / `improvement_meta_4.py` — matching local search variants

### Output Format
Each algorithm produces:
- `*_coordinates.txt` — C-alpha coordinates for all generated conformations (header: `num_coords num_decoys`)
- `*_.txt` — per-conformation metrics (lRMSD to target(s), Rosetta score4 energy)
- `*_rmsd.pdb` / `*_rmsd1.pdb` / `*_rmsd2.pdb` — lowest RMSD conformations as PDB files

## Configuration File Format

INI format with these standard sections:

```ini
[init]              # Input protein data, population size, evaluation budget
[initPopulation]    # Two-stage MMC parameters (moves, score functions, fragments, temperatures)
[improvement]       # Local search parameters (score function, fragment length, successive failures)
[selection]         # Selection parameters (elitism rate for truncation)
[tribal]            # (SP-EA+ only) RMSD cutoff, competition frequency, temperature
[output]            # Output directory path prefix
```

## Testing

There is no formal test suite, CI/CD pipeline, or automated testing infrastructure. This is a research codebase verified through empirical results. Running the algorithms requires PyRosetta and protein data files (FASTA, PDB, fragment files).

## Key Domain Concepts

- **Pose**: PyRosetta object representing a 3D protein conformation
- **lRMSD (least RMSD)**: C-alpha root-mean-square deviation measuring structural similarity to a native conformation
- **MFR (Molecular Fragment Replacement)**: Mutation operator that replaces backbone fragments
- **MMC (Metropolis Monte Carlo)**: Stochastic sampling with acceptance criteria
- **Centroid representation**: Coarse-grained protein model used during search (converted back to full-atom for output)
- **Score functions**: Rosetta energy functions (score0 through score4) with increasing complexity
- **Evaluation budget**: Total number of energy evaluations allowed before termination
