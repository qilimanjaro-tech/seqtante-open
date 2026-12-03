# Seqtante-open

Open-source version of Qilimanjaro calibration tools for analog superconducting devices. 


Seqtante-open is a library/CLI that provides tools for characterising and calibrating analog superconducting devices.

Its main feauture is an **automatic calibration workflows** for quantum processors using a **YAML file** to declare the calibration steps (nodes) and their **dependencies** (edges).
Under the hood it builds a directed acyclic graph (DAG), injects parameters between steps when needed, and executes everything in a **topological order** on a `qililab` platform.

This repository’s main entrypoint is:

```
seqtante-open/autocalibration.py
```

It implements:

* YAML loading and validation
* Graph construction with **NetworkX**
* A barrier that ensures **all 1-qubit (“1q”) steps finish before any 2-qubit (“2q”) step starts**
* Execution within a `qililab` platform session
* An optional graph image artifact (`img/calibration_graph.png`)
* Per-run data folder (`data/run_<timestamp>/`)

---

## Contents

- [Seqtante-open](#seqtante-open)
  - [Contents](#contents)
  - [Requirements](#requirements)
  - [Installation](#installation)
  - [Quick Start](#quick-start)
  - [CLI Usage](#cli-usage)
  - [License](#license)
  - [Acknowledgements](#acknowledgements)

---

## Requirements

* Python **3.11-3.13**
* [`qililab`](https://github.com/qilimanjaro-tech/qililab)
* [`ruamel.yaml`](https://pypi.org/project/ruamel.yaml/)
* [`networkx`](https://networkx.org/)
* [`qcodes`](https://github.com/QCoDeS/Qcodes)

Installable with `pip` as shown below.

---

## Installation

Releases are published to Qilimanjaro's internal CodeArtifact index, together with `qililab`, `qpysequence` and `qili-qprograms`. With that index configured, install an exact version:

```bash
uv pip install "seqtante-open==0.2.0"
```

The PDF report at the end of a run (ADR-0009) needs the `report` extra. Without it, the run logs a warning and finishes without a report:

```bash
uv pip install "seqtante-open[report]==0.2.0"
```

To see plots in a Jupyter notebook, also install the `notebook` extra in the kernel's environment. Plotly needs it to show figures there, for example a fit plot with no output folder, or qililab's plots in the same kernel. Without it, `fig.show()` fails with `Mime type rendering requires nbformat>=4.2.0`. The operator environment installs both extras:

```bash
uv pip install "seqtante-open[report,notebook]==0.2.1"
```

Every merge to `main` that passes Tests and Code Quality also publishes a development version, for example `0.1.3.dev2`, where `2` is the number of merges since the last release. Installers skip development versions unless you ask for one, so pin the exact version you need in the same way. `import seqtante_open; seqtante_open.__version__` shows the version installed. Quote it in bug reports and calibration records.

For development, clone the repository and sync the environment with [uv](https://docs.astral.sh/uv/):

Use uv 0.13.8 or newer. The project enables uv's experimental full build-dependency
hash checks. See the [CI build policy](.github/ci-builds/README.md) for the reviewed
source exception and build-tool update process.

```bash
git clone https://github.com/qilimanjaro-tech/seqtante-open.git
cd seqtante-open
uv sync
```

### Releases

The version comes from git tags, so there is no version to edit in `pyproject.toml`. To cut a release, run `towncrier build --version X.Y.Z`, merge that pull request, then publish a GitHub release whose tag is the bare version (for example `0.1.2`, no `v` prefix) on the merge commit. The Publish workflow builds the tagged commit and fails if the built version differs from the tag.

---

## Quick Start

1. Prepare a **runcard** (your `qililab` platform description), e.g. `platform.yaml`.
2. Write a **calibration YAML** that declares the steps and dependencies (see below).
3. Run:

```bash
python -m seqtante_open.autocalibration \
  --platform_path path/to/platform.yaml \
  --config_path   path/to/calibration.yaml
```

Artifacts:

* Databases entry per calibration experiment
* A timestamped data folder: `data/run_YYYY-MM-DD HH:MM:SS/`

## CLI Usage

```bash
python -m seqtante_open.autocalibration \
  --platform_path ./platforms/my_device.yaml \
  --config_path   ./calibrations/calibration.yaml
```

Options:

* `--platform_path` : path to `qililab` runcard / platform configuration
* `--config_path`   : path to the YAML calibration tree
* `--calibration`   : path to the run's calibration file, a serialized `Calibration` (ADR-0001). The nodes read and write it, and a dependency on a pipeline that is not run is satisfied from it
* `--pipelines`     : names of the pipelines to run. Omit it to run every enabled pipeline
* `--no-report`     : skip the PDF report at the end of the run (ADR-0009)

## Storage & database

The optional `storage.db_manager` block of the calibration YAML sets the database the run is recorded in:

```yaml
sample: "chip_name"
cooldown: "CD42"
storage:
  root_dir: "data"
  db_manager:
    path: "~/database.ini"
    database_name: "postgresql"
    database_schema: "autocal"
```

* `path` and `database_name` select the `.ini` file and its section. They default to `~/database.ini` and `postgresql`. Any other key raises a warning.
* `database_schema` declares which database the manager is connected to, and so the run type:
  * `autocal` records a calibration run and requires `cooldown` in the YAML.
  * `measurements` records a sequence run and requires `sequence_name` in the YAML.
  * `qaas` is not supported and raises an error.

  If it is not set here, the `database_schema` key of the `.ini` section is used. Set it in one of the two, since `qililab` falls back to `measurements`.

### Fitting results

Fits save their results on the measurement's database entry: the fitted parameters in `fitting_parameters` and the path of their representative plot in `fitting_path`. Two optional `storage` keys control it:

```yaml
storage:
  save_to_database: true                    # default: true
  parameters_to_save: ["t1", "readout_if"]  # default: all
```

* `save_to_database` turns every fitting write on or off.
* `parameters_to_save` lists the fitted parameters to save, out of the `FittedParameter` values in `seqtante_open.outputs`. When omitted, all of them are saved. Values are rounded to 6 decimals.

In the `extra` section of the log config, `RUN_ID` is replaced by the id of the current calibration or sequence run in the database.

## License

Apache 2.0.
See `LICENSE` for details.

---

## Acknowledgements

Built on top of:

* [`qililab`](https://github.com/qilimanjaro-tech/qililab) for platform and hardware control
* [`NetworkX`](https://networkx.org) for DAG plumbing
* [`ruamel.yaml`](https://yaml.readthedocs.io) for robust YAML I/O
