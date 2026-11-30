# seqtante_open 0.2.0 (2026-11-30)

## Features

- Every merge to `main` that passes Tests and Code Quality now publishes a development version (for example `0.1.3.dev2`) to CodeArtifact. The version is derived from git tags with hatch-vcs instead of being set in `pyproject.toml`. Dependency resolution no longer allows pre-releases by default, so sibling development versions are only used when pinned. ([PR #19](https://github.com/qilimanjaro-tech/seqtante-open/pull/19))
- Added the `database_schema` key to `storage.db_manager`, so Seqtante-Open can run on the measurements database as well as on the autocalibration one.

  - **database_schema** : `"autocal" | "measurements"`, optional.
    Database the manager is connected to, passed to qililab's `get_db_manager`. If it is not set, the `database_schema` key of the `.ini` section is used. If both are set and differ, this one is used and qililab raises a warning.

  - The experiment functions no longer pass `autocalibration` to `StreamArray`, so each measurement is saved in the table of the connected database, following its `database_schema`.
  - `FittingClass` loads measurements with `load_entry_by_id`, so fits work on both schemas, and gained a `platform` cached property that builds the `Platform` from the runcard stored with the measurement. It raises a `ValueError` if the measurement has no platform stored.

  ## **Example**
  ```yml
  storage:
    root_dir: "/path/to/output/directory"
    db_manager:
      path: "~/database.ini"
      database_name: "calibration"
      database_schema: "autocal"
  ```
  ([PR #23](https://github.com/qilimanjaro-tech/seqtante-open/pull/23))

- Added the calibration file: operating points per target, named pulses and experiment sections (ADR-0001). It replaces the temporary operating-point format and is the contract qili-experiments and qili-runtime read, so it is a one-way door. seqtante-open reads and writes it through `qili_qprograms.calibration`, the same module the qili-qprograms QPrograms read it with.

  - **Operating points** — `OperatingPoint` holds `flux` (a plain measured bias, ADR-0011; `Flux.on(axis)` reads the bias on `z` or `x`), the neighbours it parks in `parked_flux` (ADR-0010), and `drive`/`readout` frequencies; `readout.levels` tags the |0>/|1> levels with the readout pulse they were taken with (D8).
  - **Experiment sections** — under `experiments.<experiment>`, a target's section names its `operating_point` and the pulses it plays by name; any other key under the experiment is an experiment-wide setting, and a section keeps extra keys for the consumer that reads them. Target keys are validated (`q<n>`, `c<n>_<m>` with `n < m`); everywhere else unknown keys are rejected, so a typo fails the read.
  - **Pulse names** — a `lower_snake` purpose with the operating point as a `-`-joined suffix (`readout-reset`, `pi-reset`). Pulses live in `Calibration.waveforms`, operating points and sections in `Calibration.parameters`; reading the file checks that every pulse a section names exists on its bus, and `readout_levels_for` refuses readout levels taken with a different pulse than the consumer plays (D8).
  - **Bus aliases** — drive/readout are `<line>_<target>`, flux is axis-first (`flux_z_q14`), following qililab's flux bus naming, so crosstalk calibration and the bus sorter keep working (ADR-0008).
  - **Seeding** — `seed_calibration` assembles a fresh `Calibration` from the experimentalists' manual numbers (operating points, sections and the named pulses). No migration from the old QHC-1608 format.

  ### **Example**
  ```yml
  operating_points_version: 1
  operating_points:
    q14:
      reset:
        flux: {z: 0.615, x: 0.27}
        parked_flux: {c13_14: {z: 0.02}, c14_15: {z: -0.01}}
        drive:   {lo: 2.9e9,  if: -100e6}
        readout:
          lo: 6.38e9
          if: 63.4e6
          attenuation: 48
          levels:
            pulse: readout-reset
            level_0: {nominal: 0.0, std: 0.01}
            level_1: {nominal: 1.0, std: 0.02}
  experiments:
    rabi:
      q14: {operating_point: reset, pulses: {readout: readout-reset, drive: pi-reset}}
  ```
  ([PR #25](https://github.com/qilimanjaro-tech/seqtante-open/pull/25))

- Rewrote the calibration-tree parser for the tree of named steps (ADR-0003), with parameters resolved per target (ADR-0005). `CalibrationParser(calibration_config, platform).parse()` returns a `list[Pipeline]`, each with its `Step`s, and touches neither hardware nor the database.

  - A tree has top-level `targets` and `defaults`, and `pipelines` of uniquely named `steps`. A step names its `experiment` and its `analysis` (the experiment's default when left out). Every other key, `operating_point` and `loop` included, is a parameter resolved per target, and is left for the node to validate. A pipeline can set `after` (a step or a list of steps of other pipelines), `enabled` and its own `targets`.
  - Parameters resolve per target: `defaults.<experiment>`, then the step's own values, then every `overrides` entry whose `targets` include the target, in file order. An override naming a target the step doesn't run on logs a warning and is ignored for that target.
  - Targets are `QubitTarget` and `CouplerTarget` objects. Every name in the tree is validated, `all_q` and `all_c` expand in place from the runcard's analog settings (an empty list is an error), and repeats are dropped, keeping the first.
  - A malformed tree raises a `TreeParseError` whose message starts with the path, such as `pipelines.lz.steps.rabi_reset.analysis`. It is raised before the run is recorded in the database or the platform connects.

  ## **Example**
  ```yml
  targets: [q1, q14]
  defaults:
    two_tone: {freq_sweep: [-5e6, 5e6, 101], averages: 10000}
  pipelines:
    sweet_spot:
      steps:
        sweet_spot_flux: {experiment: two_tone_vs_flux, analysis: parabola_vertex, operating_point: sweet_spot, loop: z}
        two_tone_sweet_spot: {experiment: two_tone, operating_point: sweet_spot}
    lz:
      after: sweet_spot_flux
      targets: [q14]
      steps:
        rabi_reset:
          experiment: rabi
          analysis: readout_levels
          operating_point: reset
          overrides:
            - targets: [q14]
              amplitude_sweep: [0.02, 0.5, 25]
  ```
  ([PR #28](https://github.com/qilimanjaro-tech/seqtante-open/pull/28))

- Benchmark `thresholds` in the calibration tree carry their unit (ADR-0002), and the parser converts them to the unit the benchmark reports.

  - `thresholds` resolve per target like any other parameter, from `defaults.<experiment>`, the step and its `overrides`. An override replaces the whole `thresholds`, so it sets both `passed` and `warning`.
  - Each resolved value is a `Thresholds(passed, warning, unit, direction)`. A benchmark step without `thresholds` is accepted.
  - Time thresholds take `ns`, `us` (or `µs`) and `ms`. A dimensionless benchmark such as Landau-Zener takes a plain number.
  - These raise a `TreeParseError`: `thresholds` on an experiment that is not a benchmark, a missing or extra key, a missing or unknown unit, a unit on a dimensionless benchmark, a negative or non-finite value, `passed` equal to `warning`, and `passed` and `warning` in the wrong order for the benchmark's direction.

  ## **Example**
  ```yml
  defaults:
    t1: {thresholds: {passed: 50 us, warning: 20 us}}
  pipelines:
    t1:
      steps:
        t1_sweet_spot:
          experiment: t1
          operating_point: sweet_spot
          overrides:
            - targets: [q14]
              thresholds: {passed: 30 us, warning: 10 us}
  ```
  ([PR #29](https://github.com/qilimanjaro-tech/seqtante-open/pull/29))

- Added the `CalibrationNode` base and the experiment registry (ADR-0004). This is the first slice of the node base (task 5); the operating-point helper, the restore context manager and the three-phase lifecycle follow in later PRs, and the graph build that drives the nodes is QHC-1800.

  - **`NODE_REGISTRY`** replaces `experiment_functions_dict` as the one registry of experiments. A `CalibrationNode` subclass registers itself through `__init_subclass__` from its `experiment` name, declaring the analyses it supports and, for a benchmark, how it reports its value (unit and direction). The parser reads the registry to validate a step's `experiment` and `analysis` and to convert its thresholds to the benchmark's unit (ADR-0002). The four experiments still written as functions, and those with no implementation yet, stay as declarations the registry seeds, so a tree that names them still parses while they are ported (ADR-0007). The old `experiment_specs` module is removed; the parser imports the registry directly.
  - **`CalibrationNode`** is the base every experiment subclasses. It carries the class-level declarations (`experiment`, `analyses`, `applies_operating_point`, `parallel`, `benchmark`) and the graph contract (`idx`, `name`, `run`); the mid-level spines set no `experiment` and are not registered. `run` is a concrete stub on the base that raises until the three-phase lifecycle lands (task 5c).
  - **`RunContext`** carries the platform, the runcard path and the one `Calibration` a run reads, so a run deserialises the calibration once and hands the same object to every node (ADR-0001).
  ([PR #32](https://github.com/qilimanjaro-tech/seqtante-open/pull/32))

- Added the run helpers the node lifecycle builds on (ADR-0001, ADR-0006): the operating-point helper, the parameter-restore context manager, and the one crosstalk swap point. The second slice of the node base (task 5); the three-phase lifecycle that drives these follows in the next PR.

  - **`restoring_parameters`** is the context manager a node sets platform parameters through: it records each parameter's value before the first set and puts it back in its `finally`, even when the body raises. QProgram resets only what it sets itself, so this undoes a node's own `set_parameter` calls for every node, rather than a hand-written `finally` per experiment.
  - **`apply_operating_point`** places a target and the neighbours its point parks at their stored fluxes (ADR-0011), through the restore handle so the run undoes them. `operating_point_for` resolves a target's section to its operating point (ADR-0001).
  - **`crosstalk_session`** is the single place a run touches qililab's crosstalk API — install the matrix, zero flux at the start, zero bias at the end, and write a measured flux offset — so the crosstalk refactor (QHC-1735) changes one file, not every node.
  - **`park_lo_outside_sweep`** is scaffolded with its contract; the exact LO shift is pinned when it is wired into the sweep nodes (task 5c).
  ([PR #33](https://github.com/qilimanjaro-tech/seqtante-open/pull/33))

- Added the three-phase node lifecycle, benchmark verdicts and the two mid-level spines (ADR-0006, ADR-0002, ADR-0004). The final slice of the node base (task 5): every experiment now subclasses `CalibrationNode` and implements three phases that `run` drives.

  - **`CalibrationNode.run`** drives `execute_node`, `analyze` and `apply` for every live target, wrapped in the crosstalk session (flux zeroed at the start, bias at the end). A `forbidden`-parallel node runs one target at a time, placing that target's operating point right before it runs and undoing it right after (its own restore scope), so a point that parks a neighbour is never held while that neighbour is measured; an `allowed`/`required` node places the group's points together and measures the group in one `execute_node` call. It returns the targets that failed — a failed fit (`AnalysisError`) or any other exception fails that one target and the node moves on, restoring main's resilience — and a target already stopped by an earlier node is left out. A failed `apply` is rolled back (cached file and crosstalk offsets) so a half-written target is never saved, and a benchmark (per the registry spec) writes nothing back.
  - **`execute_node` / `analyze` / `apply`** are the three abstract phases (ADR-0006). `execute_node` measures and returns the measurement ids per target; `analyze` is read-only and returns an `AnalysisResult`, raising `AnalysisError` when the fit does not converge or falls below the tree's threshold; `apply` is the only writer and runs only for targets whose `analyze` succeeded. A node carries its fitted payload from `analyze` to `apply` in `AnalysisResult.fitted`, whose type each node fixes.
  - **Verdicts** (`verdicts.py`): `Verdict` (Passed/Warning/Failed), `BenchmarkDirection`, `BenchmarkThresholds`, `BenchmarkResult` and `verdict_for`, which scores a benchmark's value against the tree's thresholds in the node's direction. A `Failed` verdict is a result, not a step failure (ADR-0002, D17); `run` collects benchmark results on the node for the report, and a benchmark writes nothing back.
  - **`FixedFluxNode` and `FluxSweepNode`** are the two mid-level spines the experiment nodes subclass (ADR-0004); they set no `experiment` and are not registered. They fix whether the node is pinned to one operating point, and hold the code the two experiment shapes share as the nodes are ported (tasks 6–12).
  ([PR #34](https://github.com/qilimanjaro-tech/seqtante-open/pull/34))

- The calibration graph is built from the parsed tree and run with real dependencies (QHC-1800).

  - `CalibrationRun` builds the graph from the selected pipelines before connecting to the platform: one node per step, with edges from the order of steps within a pipeline and from each pipeline's `after`. Each step runs as its registered `CalibrationNode` (with the run context) once its experiment is ported, and through the legacy-function adapter until then (ADR-0007).
  - `--calibration` is the run's calibration file: a serialized `Calibration` (ADR-0001), deserialised once into the context the nodes share and used to satisfy an unselected dependency.
  - Pipeline selection: `--pipelines` runs only the named pipelines, and a pipeline with `enabled: false` never runs. Selecting an unknown or disabled pipeline, or a selection that runs nothing, is an error.
  - Failure handling is per target: a target that fails a step skips the rest of that target's pipeline and, transitively, any pipeline whose `after` names the failed step; other targets and other pipelines keep running. A run report records, per target, where and why it stopped.
  - A dependency on a step that is not run this time is satisfied from the calibration file, for every step's targets (ADR-0003): a target the file does not have the dependency step's operating point or section for fails that step, and stays blocked in the rest of its pipeline, with a report entry.
  - `after` cycles between pipelines are rejected with a clear error at build time, before the platform connects. From `connect` onward the run is closed out in a `finally` that zeroes the bias, ends the run entry and disconnects, so a failure never leaves the instruments on.
  - Pipeline-level keys are validated: an unknown pipeline key (such as a misspelt `enabled`), and `enabled`/`after`/`steps` written on a step, are errors.
  - `CalibrationNode` accepts `QubitTarget`/`CouplerTarget` targets (ADR-0001), which were previously skipped as an invalid type.
  ([PR #35](https://github.com/qilimanjaro-tech/seqtante-open/pull/35))

- Fits can save their results to the database, through qililab's `DatabaseManager.add_fitting`: the fitted parameters go in the `fitting_parameters` column of the measurement entry and the path of the representative plot in `fitting_path`. No existing fit uses it yet; the node tickets add the calls. Two new `storage` keys control it:

  - **save_to_database** : `bool`, optional, default `true`.
    Turns every fitting write on or off.

  - **parameters_to_save** : `list[str]`, optional.
    Fitted parameters to save, out of the `FittedParameter` values. If it is not set, all of them are saved.

  - `FittedParameter` is a `StrEnum` with the fitted parameter names agreed in QHC-1497 (`t1`, `t2`, `t2_echo`, `readout_fidelity`, `gate_fidelity_1q`, `gate_fidelity_2q`, `drive_if`, `drive_lo`, `readout_if`, `readout_lo`, `rabi_amplitude`, `drag_coefficient`, `cz_amplitude`, `flux_offset`, `sweet_spot_flux_offset_z`, `sweet_spot_flux_offset_x`, `thermal_population`, `fit_r2`, `fit_redchi`).
  - `FittingClass.add_fitted_parameter(parameter, value)` collects a `FittedParameter`, rounded to 6 decimals. `save_fitting_to_database()` writes the collected parameters and `save_fitting_path_to_database(filepath)` writes the plot path. `save_plot(fig, title, save_to_db=True)` calls the latter once the plot is written to a file.
  - The parameters and the path are written in separate calls, and neither overwrites the other, on both the `autocal` and `measurements` schemas. This needs qililab >= 0.36.0, where `DatabaseManager.add_fitting` no longer requires a path.
  - Before `output_controller.reset()`, which a calibration run calls, `save_to_database` is unset: a `FittingClass` used on its own writes nothing. `output_controller.fitting_saving_enabled`, which both save methods check, raises a warning the first time that happens.

  ## **Example**
  ```yml
  storage:
    root_dir: "/path/to/output/directory"
    db_manager:
      database_schema: "autocal"
    save_to_database: true
    parameters_to_save: ["t1", "readout_if", "fit_r2"]
  ```
  ([PR #36](https://github.com/qilimanjaro-tech/seqtante-open/pull/36))

- Added the PDF report, built in-process at the end of a run behind the optional `seqtante_open[report]` install extra (ADR-0009). Running calibrations never pulls in the report dependencies, and a missing extra logs a warning naming `pip install "seqtante_open[report]"` and lets the run finish normally — the database entry and the calibration file are already saved before the report is attempted.

  - **`seqtante_open.report`** — a separate, lazily-imported module (never imported by `outputs`) that renders a run's in-memory results to a PDF with reportlab: a header with the timestamp, Seqtante-Open and qililab versions and the run id; the benchmark table (value ± σ, verdict, and the threshold with its unit and direction); the steps that failed or were skipped with the reason; and a per-target section with operating points before and after, fit plots and the reset-point move log.
  - **`seqtante_open.run_results.RunResults`** — the in-memory record the run collects and the report reads, carrying no PDF dependency. The run populates the timestamp, versions, run id, whether the run was aborted, the failed/skipped steps and every benchmark result the nodes collected (value ± σ, verdict, thresholds and the fit plot), with a benchmark that was measured but could not be scored listed as "Not evaluated" and the reason; each recalibration step's fit plots under its target; operating points and the reset-point move log join the same record as the remaining experiment nodes are ported. An aborted run (an error or a Ctrl-C) is reported as partial rather than clean, and its database entry is now ended with the traceback, so it is recorded as not completed. An unreadable plot is replaced by a placeholder line rather than failing the whole report.
  - **`--no-report`** turns the report off for quick debugging runs; with it off the report module is never imported, so the run does not need the extra installed at all.
  ([PR #37](https://github.com/qilimanjaro-tech/seqtante-open/pull/37))

- Reconciled a benchmark's thresholds and direction onto one representation and moved benchmark scoring into the run.

  - **One direction type and one thresholds type.** `BenchmarkDirection` (the `verdicts.py` enum) is now the single direction type, and `node_registry.Direction` (the `"higher"`/`"lower"` literal) is removed. The parser now produces `verdicts.BenchmarkThresholds` -- which gains a `unit` field -- as the single thresholds type, and the parser's own `Thresholds` is removed.
  - **The run scores the benchmark.** A node's `analyze` reports the measured `value` and `uncertainty` on `AnalysisResult` (replacing its former pre-scored `benchmark` field); the run scores that value against the step's thresholds with `verdict_for` and builds the `BenchmarkResult`. A non-finite value, or thresholds whose unit or direction no longer match the benchmark, fails the target instead of being scored; a benchmark with no thresholds is logged and left unscored.
  - Thresholds are carried on the step apart from its experiment parameters, so acceptance policy and experiment parameters no longer share one dict.
  ([PR #38](https://github.com/qilimanjaro-tech/seqtante-open/pull/38))

- The `rabi` step runs as a `RabiNode` (`FixedFluxNode`): one Rabi amplitude sweep with two analyses, chosen per step (QHC-1806).

  - The QProgram is the shared `rabi_amplitude` experiment from `qili-qprograms` (QHC-1914), consumed as a dependency rather than copied: it plays the calibrated `pi-<operating_point>` pulse, normalised to unit amplitude, through a gain sweep that averages inside the hardware loop, and reads the `readout-<operating_point>` pulse, its weights and the drive/readout IFs from the calibration file. The node builds it and runs it directly, as `t1` does. The operating point's LOs, readout attenuation and drive source come from the shared `_set_operating_point_hardware` (`drive_power` for a Rohde & Schwarz source). A QCM-RF drive runs at `drive_gain` 1, and any other value fails the step before the hardware is touched: rabi sweeps the drive gain itself, so a static gain other than 1 would either scale the sweep (Qblox documents the two as multiplied) or do nothing, and the tree would not run what it says.
  - Step keys follow the qili-qprograms argument names: `drive_amplitude_sweep` (an `np.linspace` window), `averages`, `relax_duration` and `readout_ringup_time`; `min_r2` defaults to 0.9. The example tree's `rabi` defaults, ADR-0003's tree and the parser test fixture are updated to match. A tree that still sets `amplitude_sweep` parses, but every rabi step then fails with "sets no 'drive_amplitude_sweep'".
  - Each step runs at the `operating_point` it names (QHC-1936), so `rabi_reset` and `rabi_sweet_spot` share one `rabi` section and each measures at, and writes, its own point and `pi-<operating_point>` pulse.
  - `readout_levels` writes the |0>/|1> readout levels, with their uncertainties, onto the operating point, tagged with the `readout-<operating_point>` pulse they were taken with. `pi_amplitude` (the default analysis) writes the fitted pi amplitude into the `pi-<operating_point>` pulse in `Calibration.waveforms`: the pulse `rabi_amplitude` played, at the fitted gain (`qili_qprograms.waveforms.scaled(unit_amplitude(pulse), pi_amplitude)`), so any pulse shape works and its sign is kept. Both pulses must already exist (they come with the manual calibration): the node seeds none, and a missing one fails the step before any hardware is set.
  - `RabiAmplitudeModel` fits the rotated signal to `FittingClass.cosfunc` with its phase fixed at 0: the rotation is linear in the drive amplitude and starts from |0> at zero drive. The amplitude is signed, since `rotate_iq` may put |0> at the top or the bottom of the trace, and the fit starts from `FittingClass.oscillation_initial_guess`, a new shared helper: it scans the angular frequency, fitting the offset and the cosine by linear least squares at each, and keeps the best. An FFT peak could not resolve the example tree's window, which holds about 1.4 periods, and the local fit then settled a bin too high. |0> is the cosine at zero drive and |1> half a period on, whatever amplitude the window starts at; the pi amplitude is `pi / angular_frequency`, the first excited extremum. Uncertainties are propagated from the fit, and are NaN rather than 0 when lmfit cannot estimate the covariance. A flat trace has an undefined (NaN) R².
  - `analyze` runs fit -> checks -> save -> plot. A target fails, and nothing reaches the database, when the fit's R² is below the step's minimum (the shared `_require_r2`), when the pi amplitude is undefined or outside the swept window (the sweep stopped short of the excited level, so neither the pi amplitude nor |1> was measured), or when the value the step writes has no uncertainty estimate. The fitted `rabi_amplitude` and `fit_r2` are written to the measurement entry (QHC-1497, QHC-1791).
  ([PR #39](https://github.com/qilimanjaro-tech/seqtante-open/pull/39))

- The `two_tone` step runs as a `TwoToneNode` (`FixedFluxNode`) at the step's operating point (QHC-1805).

  - One two-tone pulsed-saturation sweep at the step's operating point, fit to a Lorentzian peak. The QProgram is `two_tone_saturation` from `qili-qprograms` (QHC-1916), which takes the `readout-<op>` pulse, its weights and the readout IF from the calibration file; the node runs it through the `TwoToneSaturationNode` spine it shares with `reset_point_search` (QHC-1807), which sets the drive/readout LOs, readout attenuation and drive source through the base node's shared `_set_operating_point_hardware` (`drive_power` for a Rohde & Schwarz source, `drive_gain` for a QCM-RF). Step parameters are named like the qili arguments (`drive_ringup_time`, `drive_ringdown_time`, `drive_n_sigmas`, `readout_ringup_time`) and default through the node's `defaults`; the drive window is `drive_if_sweep`, `np.linspace` arguments as offsets from the stored drive IF (QHC-1932), and `readout_amplitude`/`readout_duration` are no longer step parameters. The example tree's `two_tone` defaults follow. `apply` writes the fitted drive IF onto the step's operating point and leaves the LO (placed outside the sweep) untouched. The legacy `save_platform` write is gone: the run persists the calibration file (ADR-0001).
  - The fitted `drive_if`, `drive_lo` and `fit_r2` are written to the measurement entry (QHC-1497, QHC-1791).
  - `two_tone` now carries a `node_cls` in `NODE_REGISTRY` and is dropped from the legacy `experiment_functions_dict`. The Lorentzian fit is `LorentzianPeakModel`, shared with `reset_point_search` (QHC-1807) and built on the one `FittingClass.fit_lorentzian` (QHC-1932).
  - `LorentzianPeakModel`'s plot-title prefix is configurable, so each caller labels its own sweep: `two_tone`'s plot is titled with the operating point it measured (`Two tone (reset)`).
  - ADR-0003's example tree and the parser test's copy of it use `drive_if_sweep` and `flux_axis`, the keys the nodes read.
  - `two_tone` runs at the step's `operating_point` (QHC-1936), measures through `CalibrationNode._stream` (QHC-1932), and fails the target before any hardware is set when the `readout-<op>` pulse is missing (`_require_pulse`).
  ([PR #45](https://github.com/qilimanjaro-tech/seqtante-open/pull/45))

- The `t1` step runs as a `T1Node` (`FixedFluxNode`) benchmark at the sweet spot (QHC-1803).

  - One T1 saturation sweep at the step's operating point, fit to an exponential decay. `analyze` reports the relaxation time and its uncertainty in microseconds; the run scores it against the tree's thresholds (higher-is-better). `apply` writes nothing, as a benchmark does (ADR-0002).
  - The QProgram is the shared `t1_saturation` experiment from `qili-qprograms` (QHC-1913), consumed as a dependency rather than copied: it reads the readout pulse and the drive/readout intermediate frequencies for the operating point from the calibration file. The node builds it and runs it directly -- no `experiment_class` driver layer -- then streams the sweep. The operating point's LOs, readout attenuation and drive source are set by `FixedFluxNode._set_operating_point_hardware`, shared by every fixed-flux node, through the restore handle: a Rohde & Schwarz source takes `drive_power` (dBm) with IQ modulation and RF on, a QCM-RF takes `drive_gain` ([-1, 1]) with hardware modulation on, and a readout attenuation that is not a whole number of dB is rejected. The exponential-decay fit (`T1Fit`) reports T1 ± its standard uncertainty and the fit R².
  - Step keys are named like the `t1_saturation` arguments (`drive_ringup_time`, `drive_ringdown_time`, `drive_n_sigmas`, `readout_ringup_time`, `overlap_time`), with defaults in the node's `_DEFAULTS`. Idle durations are rounded, not truncated, so the stored time axis is the one played.
  - `analyze` runs fit -> checks -> save -> plot. It accepts a fit only when it is a physical decay (fitted rate `< 0`), its R² clears the step's minimum (a flat trace's undefined R² is rejected rather than crashing the fit), and its relative uncertainty is within the step's maximum; otherwise the target fails the step and nothing reaches the database.
  - The graph gives real nodes the same per-target `data_folder` (`<data_root>/<step>/<target>`) as legacy nodes, so their fits save plots there.
  - The fitted `t1` and `fit_r2` are written to the measurement entry (QHC-1497, QHC-1791). The `t1` benchmark reports in `us`.
  ([PR #46](https://github.com/qilimanjaro-tech/seqtante-open/pull/46))

- Added the `landau_zener` benchmark node (delivery task 11, QHC-1808). It runs the compartmentalized Landau-Zener sequence with the shared `generalized_linear_ramps` QProgram from `qili-qprograms` (SDK-402) and normalises the measured signal to a transition probability with the operating point's readout levels. It writes nothing, as a benchmark does. How the run is swept and scored is in [PR #57](https://github.com/qilimanjaro-tech/seqtante-open/pull/57).

  - The base biases the slow flux lines to the step's operating point (the `operating_point` it names, else its section's, QHC-1936), which is the idle point and the readout point. `reset_point` names the operating point held at the start of each repetition (the step's own by default). The tree also sets `relax_duration`, `averages`, the entry/exit ramp durations and move orders, and `readout_ringup_time`.
  - A missing `readout-<operating_point>` pulse, or readout levels that are missing, taken with another pulse (ADR-0001 D8) or equal, fails the target before anything is measured.
  - The fast-flux levels are corrected for AC crosstalk by qililab when it compiles: with the step's `ac_crosstalk` (a raw 2x2 array, as on BSC) set as `crosstalk_matrix_ac` on a copy of the calibration, or else the calibration's own `crosstalk_matrix_ac`. A step with neither, or with non-zero flux offsets on the fast-flux buses, fails the target before anything is measured.
  - **`CalibrationNode._stream_array`** and **`_measurement_id`**: the stream array every measurement is saved through and the id it saved, shared by `_stream` and by `landau_zener`, which executes its QPrograms itself.
  - **`CalibrationNode._set_readout_line`**: checks the readout attenuation and sets the readout LO and attenuation at the operating point, for a node that plays no drive; `_set_operating_point_hardware` calls it before arming the drive.
  ([PR #48](https://github.com/qilimanjaro-tech/seqtante-open/pull/48))

- The `t2` step runs as a `T2Node` (`FixedFluxNode`) benchmark at the sweet spot, consuming the shared `t2_ramsey` QProgram from `qili-qprograms` (QHC-1809, QHC-1928).

  - One T2 (Ramsey) DRAG sweep at the step's operating point, fit to a decaying oscillation. `analyze` reports the dephasing time and its uncertainty in microseconds; the run scores it against the tree's thresholds (higher-is-better). `apply` writes nothing, as a benchmark does (ADR-0002).
  - The QProgram is built by `qili_qprograms.experiments.t2_ramsey` (the port of Qilitools' `t2__drag` / `t2_single`, QHC-1683): it plays `pi-<operating_point>` at half amplitude twice around an idle wait, unrolling the idle sweep in one QProgram, and reads the `readout-<operating_point>` pulse, its weights and the drive/readout IFs from the calibration file. The node builds it and runs it directly, setting the operating point's LOs, readout attenuation and drive source through the base node's shared `_set_operating_point_hardware` (`drive_power` for a Rohde & Schwarz source, `drive_gain` for a QCM-RF), then streams the sweep. Optional step parameters default through the node's `defaults`.
  - The calibration tree recalibrates only `pi-<operating_point>` (rabi), so a stored `pi_half-<operating_point>` pulse fails the target before any hardware is set: `t2_ramsey` would play it instead of half the freshly calibrated pi pulse.
  - The fit (`T2Fit`) fits the trace both as a damped cosine and as a plain exponential decay and keeps the one with the lower BIC, so a Ramsey trace with no detuning is not fit to an oscillation seeded from noise. It reports T2 ± its standard uncertainty and the fit R².
  - The fitted `t2` and `fit_r2` are written to the measurement entry (QHC-1497, QHC-1791). The `t2` benchmark reports in `us`.
  - The node uses the helpers every node shares on `CalibrationNode` (QHC-1932, QHC-1936): it runs at the step's `operating_point` (`_operating_point_name`), and uses `_require_pulse` (a missing `readout-<operating_point>` fails the target before any hardware is set), `_sweep`, `_stream` (one acquisition per idle time), `_require_r2` and `_require_rel_uncertainty`. The idle window is `idle_duration_sweep`, as in `t1` and the qili-qprograms argument.
  ([PR #49](https://github.com/qilimanjaro-tech/seqtante-open/pull/49))

- The `sweet_spot_flux` step runs as a `TwoToneVsFluxNode` (`FluxSweepNode`) that stores the measured sweet-spot flux (QHC-1804).

  - The measurement is the shared `two_tone_vs_flux_saturation` experiment from `qili-qprograms` (SDK-403): a QDAC steps the flux of the step's `flux_axis` (`z` or `x`, required) and, at every flux, the drive IF is swept with a saturation drive. The node builds it and runs it directly, as the `t1` node does. The swept bias is read with qili-qprograms' `Flux.on(axis)` (qili-qprograms#19), so this builds on #51, which imports the calibration model from qili-qprograms.
  - `flux_sweep` and `drive_if_sweep` are `np.linspace` arguments for offsets from the operating point's stored flux on the swept loop and its stored drive IF, so the same tree recentres after every recalibration. The stored map holds the absolute fluxes (Φ0) and IFs (Hz) played.
  - The node places the operating point itself, right before the sweep: the unswept loop and the neighbours the point parks sit at their stored biases while the QDAC ramps the swept loop. The LOs, readout attenuation and drive source come from the shared `_set_operating_point_hardware`. The QDAC settle and pre-step times come from the QDAC low-pass filters unless the step sets both `flux_settle_duration` and `flux_pre_step_duration`; `repetitions` measures the map several times and stores the running average.
  - `analyze` (`parabola_vertex`) fits a Lorentzian per flux and a parabola through the qubit IFs, and fails the target when there is no vertex in the window or the parabola's R² is below `min_r2` (0.8 by default) or undefined. `apply` writes the vertex into the operating point's flux on the swept loop (ADR-0011); the crosstalk matrix and its offsets are not touched.
  - The fitted `sweet_spot_flux_z` / `sweet_spot_flux_x` (Φ0) and `fit_r2` are written to the measurement entry (QHC-1497, QHC-1791). They replace the unused `sweet_spot_flux_offset_z` / `_x` keys, since ADR-0011 stores the measured bias, not an offset correction.
  - Coupler targets fail the step: the shared experiment drives and reads the target itself, and has no readout-qubit mapping yet.
  - The legacy `two_tone_frequency_vs_flux_node` is no longer registered in `experiment_functions_dict`.
  - `FittingClass` guards every fitted value (QHC-1932): it is generic in its results type, `fit()` clears and then assigns `results`, and reading `results` before a fit has assigned one raises `RuntimeError`. `T1Fit` (`T1Results`) and the flux model (`SweetSpotResults`) keep their outputs there, read through properties (`T1`, `r_squared`, `center`, …), so no method checks for a fit itself; `T1Fit.results` is now the mapping, with the `curve_fit` parameters under `params`. The flux model's `fitted` reports whether it found a sweet spot. Its parabola R² is NaN, not 0, when the fitted IFs have no spread, as for every other fit.
  - Shared node helpers on `CalibrationNode` (QHC-1932), used by `t1` and `two_tone_vs_flux` here and by every other node as it lands:
    - `_sweep` / `_absolute_sweep`: a step's `np.linspace` window, optionally offset from an operating-point value, rejected under 2 points.
    - `_require_r2` / `_require_rel_uncertainty`: fail the target with `AnalysisError` against the step's `min_r2` / `max_rel_uncertainty`.
    - `_pulse` / `_require_pulse`: the `<purpose>-<operating_point>` pulse the shared QProgram plays (ADR-0008); a section naming another, or a pulse missing from `Calibration.waveforms`, raises `ValueError` before any hardware is set. `t1` and `two_tone_vs_flux` require their `readout` pulse.
    - `_stream`: builds the `StreamArray`, runs the QProgram `repetitions` times (at least 1, else `ValueError`) and writes the running average over the executions so far with `write_per_point`, `write_whole` or the node's own (the flux map's reordering). `experiments/results.py` goes.
    - `_section` and `_leaf_experiment`: a spine (no `experiment`) raises `TypeError` wherever a leaf is needed.
    - The step's `analysis` is passed to every node (`self.analysis`, the experiment's first by default).
  - Step keys follow the qili-qprograms argument names: `t1`'s `idle_sweep` is `idle_duration_sweep` and `two_tone_vs_flux`'s `loop` is `flux_axis`, which has no default, so a tree still on `loop` fails the step instead of sweeping `z`.
  - `FittingClass.save_plot` stores the plot's path on the measurement entry by default.
  ([PR #50](https://github.com/qilimanjaro-tech/seqtante-open/pull/50))

- A step runs at the `operating_point` it names in the calibration tree, and plays that point's `<purpose>-<point>` pulses, instead of always at its experiment section's point (QHC-1936). One target can now run the same experiment at two points: `rabi_reset` and `rabi_sweet_spot` measure at the reset and sweet-spot fluxes and write `pi-reset` and `pi-sweet_spot`. A step that names no point still runs at its section's.

  - `CalibrationNode._operating_point_name(target)` and `_operating_point(target)` resolve the point. Placing the flux, `_set_operating_point_hardware`, `_pulse` and the point each node passes to its qili QProgram all use it, in t1 and two_tone_vs_flux. A step naming a point the target does not have fails with the target's points listed.
  - A step's `pulses` is checked against the pulse the QProgram plays at its point. The section's `pulses` is checked too when the step runs at the section's point, and does not apply at any other point.
  - The tree parser rejects, wherever they are set (step, `defaults` or override), an `operating_point` that is not a name and `pulses` that is not a mapping of known roles (`drive`, `readout`, `flux`, `fast_flux`) to pulse names.
  - `operating_point_for`, `apply_operating_point` and `operating_point_flux_writes` take the point's name instead of the experiment: `(file, target, point)`.
  ([PR #52](https://github.com/qilimanjaro-tech/seqtante-open/pull/52))

- The `reset_point_search` step runs as a `ResetPointSearchNode`, a port of the experimentalists' reset-point-search calibration script (QHC-1807). It moves the qubit line into the tree's `[target_freq_min, target_freq_max]` window (required, no default) by stepping the flux and re-measuring, then writes the reset point's absolute `flux.z` and drive IF (ADR-0011). The crosstalk matrix is left alone.

  - Each measurement is the shared `two_tone_saturation` QProgram from `qili-qprograms` (QHC-1916), run through the new `TwoToneSaturationNode` spine. The spine sets the operating point's hardware with `_set_operating_point_hardware` and streams with `_stream`. Its drive level defaults to `drive_power` -40 dBm for a Rohde & Schwarz source and `drive_gain` 1 for a QCM-RF, as in the legacy two-tone node.
  - The node runs at the step's `operating_point` (QHC-1936): it searches from that point's flux and writes that point.
  - A rejected fit widens the span (the `drive_if_sweep` window, then 30 MHz, then 60 MHz). The flux steps are a probe, then a secant clipped to the maximum step. The node waits `flux_settle_duration` (ns) after placing the point, before the first sweep, and after each move, as the script does. The step fails after the move limit.
  - A `drive_if_sweep` that starts and stops at the same value, a missing target window, or a `target_freq_min` not below `target_freq_max` fails the target before anything is measured. `_sweep` rejects the first for every node. A retry span no wider than the sweep before it is skipped.
  - `LorentzianPeakModel` fits the two-tone line's rotated quadrature. It accepts a fit only if R² ≥ the step's `min_r2` and the sweep step < linewidth < span. It saves `drive_if` and `fit_r2` to the measurement entry, and each sweep's plot to its own file, named with the measurement id.
  - One Lorentzian fit (QHC-1932 item 5): `FittingClass.fit_lorentzian` is a bounded local least-squares fit started from `FittingClass.lorentzian_initial_guess`, which reads the baseline, centre, height and width off the trace. `LorentzianPeakModel`, `two_tone_vs_flux` (through `lorentzian_fit`) and the legacy two-tone fit all use it. It fits from a peak and from a dip and keeps the higher R², so a line near the window's edge, which pulls the edge baseline, is still found. A fit that did not converge is dropped, and so is one whose centre is within one sample spacing of either end of the window: the centre is bounded to the window, so a line just outside it would otherwise fit with its centre pinned on the edge. It replaces `lorentzian_fit`'s `differential_evolution` fit, which reported the grid point at the fitted extremum, and the script's start, whose width came from the stored IF and was zero for an IF of 0. The fit is deterministic, so `two_tone_vs_flux` no longer refits a poor trace up to 20 times.
  ([PR #54](https://github.com/qilimanjaro-tech/seqtante-open/pull/54))

- The `landau_zener` benchmark is scored against the closed-form theory curve (ADR-0012, QHC-1944). The node reads the target's `simulated_points` table from its `landau_zener` experiment section in the calibration file (`phi_x`, `z_start`, `z_end` in Φ₀; `min_gap` Δ and `detuning_span` Δε in GHz) and sweeps each row's z ramp over the step's `ramp_durations`. It reports the `rmse` similarity score S as the benchmark value, which the run scores against the tree's thresholds, higher-is-better.

  - One QProgram per (φx, T): the z ramp from `z_start` to `z_end` in T at the row's φx, between the entry and exit ramps. The measurement is one φx × T surface (`phi_x` outer, `ramp_duration` inner). A missing or malformed table (including non-finite values), or fewer than four, non-increasing or fractional durations, fails the target before anything is measured.
  - **`LandauZenerFit`** normalises the surface with the readout levels and compares it with `P_LZ = exp(−π²Δ²T/Δε)`: `S = 1 − D/D_ref` with D pooled over φx (trapezoid weights over φx and in log T), for the `rmse`, `rmse_excess` and `shape` variants. It also reports σ̂ and `fit_r2` from the decay fits, the gap ratio per φx and the uncertainty of S, and saves `score_s` and `rmse` (D) to the measurement entry.
  - `NODE_REGISTRY["landau_zener"]` is `higher_is_better`, so its thresholds need `passed` above `warning`. The example tree's `lz` step sets `ramp_durations` and illustrative thresholds.
  ([PR #57](https://github.com/qilimanjaro-tech/seqtante-open/pull/57))


## Bugfixes

- Fixed `FluxoniumSingleToneModel`, which could not complete a run:

  - `fit()` records its answer in `results`, where the `single_tone` node reads it from
    (`results["signal"]["fitted_if"]`). `results` existed only as an annotation and was never
    assigned, so the node raised `AttributeError` after every measurement.
  - `plot()` builds a `plotly` figure and hands it to `FittingClass.save_plot(fig, title)`. It was
    still matplotlib and passed the title in the figure slot, so it wrote no image, and the figure
    it left open leaked into whatever ran next in the same process.
  - `lo` can be omitted again: it falls back to the readout bus LO in the runcard stored with the
    measurement, the way the flux-swept sibling already did. Left unset it raised
    `TypeError: unsupported operand type(s) for +: 'int' and 'NoneType'`.

  `__init__` now reaches the trace through `get_xarray()` and exposes `readout_bus`, matching the
  other fits. The resonance is still the deepest point of the magnitude trace: only where it is
  stored, and how it is drawn, have changed.
  ([PR #12](https://github.com/qilimanjaro-tech/seqtante-open/pull/12))

- Updated Seqtante-Open to qililab 0.35.2, now required as `>=0.35.2,<0.36`, and fixed what the new version broke at runtime.

  - Fits read the stored runcard from `measurement.platform`. qililab exposes the `platform_before` column under that name now, so `FluxoniumSingleToneModel`, `FluxoniumSingleToneFluxModel`, `FluxoniumTwoToneModel` and `FluxoniumTwoToneFluxModel` raised `AttributeError` when `lo` was left unset.
  - The `offset_calibration`, `single_tone`, `two_tone` and `two_tone_vs_flux` nodes no longer pass `autocalibration=True`. `StreamArray` now warns on every call that sets the deprecated flag, and raises a `ValueError` when it doesn't match the manager's schema.
  - A missing `measurement_id` now raises qililab's `IndexError` listing the missing ids, instead of the `LookupError` from `FittingClass`.
  ([PR #23](https://github.com/qilimanjaro-tech/seqtante-open/pull/23))

- `CalibrationNode` logs its runs the way `LegacyNode` does, and its warnings no longer print raw colour tags (QHC-1939).

  - Every `CalibrationNode` warning that uses loguru markup is now logged with `colors=True`, so tags like `<r>` and `<i>` no longer show up as text in the console, `runtime_info.log` or `error.log`.
  - `CalibrationNode.run` logs `No valid targets for node: <name>` when every target is already stopped, and `Running node: <name>` otherwise. A `forbidden`-parallel node logs `Running experiment '<name>' on <target>` per target, and an `allowed`/`required` node logs `Running experiment '<name>' simultaneously on <targets>` once for the group, or `Running experiment '<name>' on <target>` when the group has one target.
  ([PR #58](https://github.com/qilimanjaro-tech/seqtante-open/pull/58))


## Improved Documentation

- `examples/config_files/calibration_tree.yml` replaces `anacard_calibration_tree.yml` and is written in the tree of named steps (ADR-0003). It shows the `storage` block, `defaults`, `overrides`, targets narrowed per pipeline, `after`, `enabled: false`, benchmark thresholds with units (ADR-0002) and pulse names by purpose and operating point (ADR-0008). A test parses it, so it stays in step with the parser. ([PR #30](https://github.com/qilimanjaro-tech/seqtante-open/pull/30))
- ADR-0012 settles the Landau-Zener open questions of ADR-0002: the theory curve is the closed-form two-level probability, computed from a per-qubit table of simulated points in the calibration file, and agreement is the similarity score S (three variants, the `rmse` one as the benchmark value, pending confirmation), pooled over φx. It supersedes ADR-0003's χ²ᵣ metric and its lower-is-better direction for Landau-Zener. ([PR #55](https://github.com/qilimanjaro-tech/seqtante-open/pull/55))

## Deprecations and Removals

- The run type is now decided by the database the `DatabaseManager` is connected to, following qililab 0.35.2's `database_schema`. Before, every run was recorded as a calibration run.

  - A run is recorded as a calibration run when the manager uses the `autocal` schema and as a sequence run when it uses `measurements`. Set `database_schema` in `storage.db_manager` or in the `.ini` section; if neither declares it, qililab falls back to `measurements`, so existing configs need `database_schema: "autocal"` to keep recording calibration runs.
  - `cooldown` is required in the calibration tree for the `autocal` schema, and `sequence_name` for the `measurements` schema. A missing one raises a `ValueError` before anything is written to the database.
  - The `qaas` schema raises a `ValueError`, since Seqtante-Open can't record runs in it.
  - The logger `extra` keyword `CALIBRATION_ID` is renamed to `RUN_ID`. Custom log configs that bind `CALIBRATION_ID` need to be updated.
  - `Outputs.add_calibration_run` and `Outputs.end_calibration` are replaced by `Outputs.start_run` and `Outputs.end_run`, which pick the entry from the schema. `Outputs.calibration_id` is replaced by the `Outputs.run_id` property, which returns the sequence or calibration id of the current run, or `-1` if none has started. The `Outputs.calibration_run` attribute, which holds either entry, is renamed to `Outputs.run`.
  - The `autocalibration` parameter is removed from `single_tone__frequency_vs_flux`, `single_tone__frequency_sweep`, `two_tone_frequency` and `two_tone__frequency_vs_flux`. qililab deprecated the flag; the schema of the `db_manager` decides the table instead.
  ([PR #23](https://github.com/qilimanjaro-tech/seqtante-open/pull/23))

- The `node_types` / `pipelines` tree format is gone, and trees written in it no longer load. This lands on the delivery branch, where nothing is deployed, and the run is wired back up by later tasks.

  - `overwrites` is replaced by `overrides`, with the same list shape. `simultaneous` is removed, since no fluxonium experiment runs in parallel.
  - Experiment variants written as `<experiment>-<suffix>` are replaced by named steps.
  - The parser no longer builds `CalibrationNode`s, so a run parses the tree but measures nothing until the graph is built from the pipelines (QHC-1800).
  - The parser no longer computes `data_folder` or passes the top-level `calibration_path` to each experiment, and `data_folder` cannot be set from the tree. The legacy nodes read both, so they fail until the node base provides them.
  ([PR #28](https://github.com/qilimanjaro-tech/seqtante-open/pull/28))

- Removed the file summary of calibrated parameters, replaced by saving the fitting results to the database.

  - The `storage.calibration_data` key (`file_path`, `file_type`) is no longer read, and the summary file is no longer written at the end of a calibration run. A config that still sets it is not rejected; the key is ignored.
  - Removed `CalibrationData`, `CalibrationDataConf`, `Outputs.store_parameter` and the `Outputs.calibration_data` property. `CalibrationParameter` is replaced by `FittedParameter`, whose fidelity keys are `gate_fidelity_1q` and `gate_fidelity_2q` instead of `1q_gate_fidelity` and `2q_gate_fidelity`.
  ([PR #36](https://github.com/qilimanjaro-tech/seqtante-open/pull/36))

- Renamed and removed step keys are not rejected. The tree parser does not check a step's keys against the ones its node reads (ADR-0005 adds that with the Pydantic settings), so a key no node reads is ignored without a warning.

  - A renamed key whose new name has no default fails the step, since the new key is missing: `amplitude_sweep` (rabi, now `drive_amplitude_sweep`), `idle_sweep` and `elapsed_sweep` (t1 and t2, now `idle_duration_sweep`), `sweep_start` / `sweep_stop` / `sweep_step` (two_tone, now `drive_if_sweep`) and `loop` (two_tone_vs_flux, now `flux_axis`).
  - A renamed key whose new name has a default is ignored, and the step runs with the default: `ringup_time` (landau_zener, `readout_ringup_time` 0), `sweep_start` / `sweep_stop` / `sweep_step` (reset_point_search, `drive_if_sweep` `[-10e6, 10e6, 51]`) and `flux_settle_s` (reset_point_search, `flux_settle_duration` 5 s).
  - `overwrites` and `simultaneous` written on a step are ignored the same way.
  ([PR #59](https://github.com/qilimanjaro-tech/seqtante-open/pull/59))


## Misc

- Added a `Tests` workflow: the suite runs on 3.11 and 3.13 for a pull request, fills in 3.12 on
  `main`, and measures coverage on 3.13. Dependencies are installed from CodeArtifact through the
  `qilimanjaro` index with a short-lived OIDC token.

  Test-suite maintenance, no change to the package:

  - The node tests built their stand-in `Calibration` as a `SimpleNamespace`, which stopped
    carrying what the nodes need once they began stamping a per-measurement `data_folder` into a
    copy of it. They use a real `Calibration` now, and assert that every measurement gets its own
    stamped copy while the shared one is left untouched.
  - `FluxoniumTwoToneModel` had no `FittingTestCase`, which `test_registry` fails on. Added one, a
    qubit peak at a known IF.
  - `SEED` seeds the global `numpy` RNG just before `fit()`, as well as the `DATA` builder. The
    Lorentzian fits run `differential_evolution`, which draws its population from that RNG, so an
    unseeded fit answered differently depending on what ran before it. Seeded there rather than
    inside `lorentzian_fit`, because `FluxoniumTwoToneFluxModel.fit` retries a poor trace by
    fitting it again, which only works while consecutive fits differ. See
    `tests/experiments/fitting/README.md`.
  ([PR #12](https://github.com/qilimanjaro-tech/seqtante-open/pull/12))

- Typed the whole package so that `ty check ./src/seqtante_open` passes.

  - Added `ty` to the `dev` dependency group and annotated the codebase: return types on the `FittingClass` model functions, class-level attribute declarations on the fit classes (replacing the `self.attr = None` blocks in `__init__`), `TypedDict`s for the `storage` section of the calibration config, and an `ExperimentFunction` protocol describing the signature every entry of `experiment_functions_dict` must implement.
  ([PR #13](https://github.com/qilimanjaro-tech/seqtante-open/pull/13))

- Added a `Code Quality` workflow, which runs `ruff check` and `ruff format --diff` over the repository.
  ([PR #14](https://github.com/qilimanjaro-tech/seqtante-open/pull/14))

- Refreshed `uv.lock` to clear the Dependabot security alerts on the delivery branch (QHC-1920): Pillow 12.3.0 → 13.0.0, certifi 2026.7.22 → 2026.10.23, and the other flagged transitive packages (urllib3, tornado, werkzeug, virtualenv, filelock, setuptools, msgpack, soupsieve, autobahn, opentelemetry-api). Raised `requires-python` to `>=3.11.5` so soupsieve resolves to the patched 4.1.1 on every supported interpreter (the fixed `>=4.0.0` line does not support Python 3.11.0–3.11.4); CI already tests 3.11/3.12/3.13.
  ([PR #47](https://github.com/qilimanjaro-tech/seqtante-open/pull/47))

- Dependencies:

  - qililab is required as `>=0.36.0,<0.38`, replacing the `>=0.35.2,<0.36` of PR #23. 0.36.0 is the first version whose `DatabaseManager.add_fitting` does not require a path, which the fitting saves need (PR #36). 0.37 is accepted so the release installs next to qililab 0.37.0, as in the EuroQCS delivery environment (PR #60).
  - `qili-qprograms` `>=0.1.0,<0.2.0` is a new requirement, installed from the `qilimanjaro` index. The QPrograms and the calibration-file model come from it.
  - `pydantic>=2.0` is a new requirement.
  - The optional `report` extra installs `reportlab>=4.2.0` and `pillow>=10.0.0`, for the PDF report (ADR-0009).
  ([PR #59](https://github.com/qilimanjaro-tech/seqtante-open/pull/59))


# seqtante_open 0.1.0 (2026-08-26)

## Features

- Ported the calibration engine from [seqtante](https://github.com/qilimanjaro-tech/seqtante) at `v0.2.4`, and narrowed it to the experiments this package ships.

  ### Running a calibration

  `CalibrationRun` replaces the module-level `main()` in `autocalibration.py`, which is now an argparse shim over it. Constructing the object runs the calibration: build the platform, compile the tree, connect, walk the graph, close out.

  ```python
  from seqtante_open import CalibrationRun

  CalibrationRun(platform_path="runcard.yml", config_path="calibration_tree.yml")
  ```

  ### Calibration trees

  - **`all_q` and `all_c` targets.** A pipeline can now say `targets: [all_q, all_c]` and the parser expands them from the runcard's `analog.qubits` and `analog.topology`. Raises if the runcard has no `analog` section.
  - **`calibration_path`** declared at the top of the tree is propagated into every experiment's parameters, so experiments that read or update a `Calibration` file no longer need it repeated per node.
  - **`simultaneous`** is honoured. It was present but disabled upstream, so pipelines that declared parallel targets ran serially.
  - **Targets are strings.** Every experiment takes `"q1"` / `"c1_2"` tokens, and `CalibrationNode` rejects anything else with a warning rather than silently running it.

  ### Fitting

  `FittingClass` gains the pieces a fit needs to go from a measurement id to a labelled plot:

  - **`get_xarray()`** builds the measurement's `S21` map as an `xarray.DataArray`, one named dimension per sweep loop, with the loop metadata carried in each coord's `attrs`. Handles both the complex VNA layout and the trailing I/Q axis Qblox and QM return.
  - **`convert_plot_units()`** rescales and relabels those axes for plotting (Hz->MHz for IF, Hz->GHz for LO, A->mA). Reads the `attrs` `get_xarray()` writes, so the two are meant to be used together.
  - **`decibels()`** for `20*log10(|S21|)`.
  - **`save_plot(fig, title)`** now takes a plotly figure and renders it through kaleido, which needs no display. It writes a PNG under the fit's `path` and returns that path, or shows the figure when there is no path. Format, scale and engine are module constants (`RENDER_FORMAT`, `RENDER_SCALE`, `RENDER_ENGINE`) rather than call-site arguments. The previous implementation was matplotlib-only and returned nothing, so a fit could not register the file it had just written.

  `target` on a fit is a string token, and the base class no longer carries the `qubit_idx` / `control_qubit_idx` / `target_qubit_idx` triple.
  ([PR #4](https://github.com/qilimanjaro-tech/seqtante-open/pull/4))

- Added Offset Calibration (registered as `offset_calibration` in the calibration tree) single-tone-vs-flux experiment along with its fitter as an available fluxonium node.
  It sweeps the readout IF against the bias of one flux loop at a time, finds the flux-symmetry point of the resonator trace and accumulates the fitted offset into the `CrosstalkMatrix` flux offsets of the `Calibration`, which is written back to `calibration_path` when the node ends.

  Both qubit and coupler targets are accepted. Each target is measured once per flux loop the runcard declares (`analog.qubit_loops` / `analog.coupler_loops`), x loop first, then z with the x loop parked at `x_loop_readout_flux` so the resonator stays readable. A coupler has no readout line of its own, so it is read through a qubit: by default the lowest-index qubit of its token (`c1_2` -> `q1`).

  The `Calibration` at `calibration_path` must already carry a `CrosstalkMatrix`; the node raises otherwise.
  The parameters used are:
  ### **Required**

  Written under the node's parameters; any of these can also be overridden per target via `overwrites:`.

  - **if_sweep** : `tuple[float, float, int]`.
    `np.linspace` args (start, stop, num) for the readout IF sweep. Relative: the
    bus's current `Parameter.IF` is added to it.

  - **flux_sweep** : `tuple[float, float, int]`.
    `np.linspace` args (start, stop, num) for the flux sweep, in `phi_0`. Absolute:
    applied to the swept flux bus as `Parameter.FLUX`.

  - **readout_amp** : `float`.
    Readout pulse amplitude.

  - **duration** : `int`.
    Readout pulse duration in ns.

  - **averages** : `int`.
    Number of hardware averages.

  ### **Optional**

  - **x_loop_readout_flux** : `float`, default `None`.
    Bias held on the qubit's x loop while another loop is swept, in `phi_0`. Ignored on
    runcards with a single qubit loop. Read per qubit first, then from the node's
    parameters.

  - **coupler_readout_qubit** : `dict[str, str]`, default `{}`.
    Which qubit reads out a given coupler, e.g. `{c1_2: q2}`. Any coupler not listed is
    read through the lowest-index qubit of its token.

  - **minimum_wait_after_step** : `float`, default `None`.
    Settling wait after each QDAC flux step, in ns. Replaces the value computed from the
    platform's QDAC low-pass filters. Must be set together with `qdac_stop_ro_before_step`.

  - **qdac_stop_ro_before_step** : `float`, default `None`.
    How long readout stops before each QDAC step, in ns. Must be set together with
    `minimum_wait_after_step`.

  ## **Example**
  ```yml
  offset_calibration:
    if_sweep: [-1.5e6, 1.5e6, 201]
    flux_sweep: [-1, 1, 51]
    readout_amp: 0.075
    duration: 2000
    averages: 1000
    x_loop_readout_flux: 0.3
    coupler_readout_qubit:
      c1_2: q2
  ```
  ([PR #6](https://github.com/qilimanjaro-tech/seqtante-open/pull/6))

- Added Two Tone vs Flux (registered as `two_tone_vs_flux` in the calibration tree) qubit-spectroscopy-vs-flux experiment along with its fitter as an available fluxonium node.
  It sweeps the drive IF against the bias of one flux loop at a time, fits a Lorentzian to the rotated signal quadrature of every flux row and then a parabola through those fitted IFs: the vertex is the flux sweet spot, and its negative is accumulated into the `CrosstalkMatrix` flux offsets of the `Calibration`, which is written back to `calibration_path` when the node ends.

  Rows whose Lorentzian never reaches `r² >= 0.9` are dropped, and the parabola is only accepted when at least three rows survive and its vertex falls inside the swept flux range. A target whose fit is rejected leaves the flux offsets untouched instead of writing a meaningless one.

  Both qubit and coupler targets are accepted, measured once per flux loop the runcard declares (`analog.qubit_loops` / `analog.coupler_loops`), x loop first, then z with the x loop parked at `x_loop_readout_flux`. A coupler has no drive or readout line of its own, so it is driven and read through a qubit: by default the lowest-index qubit of its token (`c1_2` -> `q1`).

  The drive LO is taken from the `Calibration`'s `LO` entry for the target when there is one, and from the drive bus otherwise.
  The `Calibration` at `calibration_path` must already carry a `CrosstalkMatrix`; the node raises otherwise.
  The parameters used are:
  ### **Required**

  Written under the node's parameters; any of these can also be overridden per target via `overwrites:`.

  - **freq_sweep** : `tuple[float, float, int]`.
    `np.linspace` args (start, stop, num) for the drive IF sweep. Relative: the
    bus's current `Parameter.IF` is added to it.

  - **flux_sweep** : `tuple[float, float, int]`.
    `np.linspace` args (start, stop, num) for the flux sweep, in `phi_0`. Absolute:
    applied to the swept flux bus as `Parameter.FLUX`.

  - **drive_amplitude** : `float`.
    Drive pulse amplitude.

  - **drive_duration** : `int`.
    Drive pulse duration in ns.

  - **readout_amplitude** : `float`.
    Readout pulse amplitude.

  - **readout_duration** : `int`.
    Readout pulse duration in ns.

  - **averages** : `int`.
    Number of hardware averages.

  - **relax_duration** : `int`.
    Relaxation wait between shots in ns.

  ### **Optional**

  - **drive_gain** : `float`, default `1`.
    Output level of the drive source: power in dBm on a Rohde & Schwarz LO, gain on a
    QCM-RF.

  - **ringup_time** : `int`, default `0`.
    Time of the pulse needed to excite the resonator for readout (ns).

  - **overlap_time** : `int`, default `0`.
    Overlap between the end of the drive pulse and the start of the readout pulse (ns).

  - **x_loop_readout_flux** : `float`, default `None`.
    Bias held on the qubit's x loop while another loop is swept, in `phi_0`. Ignored on
    runcards with a single qubit loop. Read per qubit first, then from the node's
    parameters.

  - **coupler_readout_qubit** : `dict[str, str]`, default `{}`.
    Which qubit drives and reads out a given coupler, e.g. `{c1_2: q2}`. Any coupler not
    listed uses the lowest-index qubit of its token.

  ## **Example**
  ```yml
  two_tone_vs_flux:
    freq_sweep: [-300e6, 300e6, 301]
    flux_sweep: [-1, 1, 51]
    drive_amplitude: 0.5
    drive_duration: 4000
    readout_amplitude: 0.075
    readout_duration: 2000
    averages: 1000
    relax_duration: 200000
    drive_gain: 0.8
    overlap_time: 4000
    x_loop_readout_flux: 0.3
  ```
  ([PR #7](https://github.com/qilimanjaro-tech/seqtante-open/pull/7))

- Added Two Tone (registered as `two_tone` in the calibration tree) qubit spectroscopy experiment along with its fitter as an available fluxonium node.
  It sweeps the drive IF at zero flux, rotates the IQ plane so the response collapses onto one quadrature, fits a Lorentzian to it and writes the fitted IF back into the drive bus. The runcard and the `Calibration` are saved when the node ends.

  Only qubit targets are measured; coupler tokens in `targets` are skipped, since a coupler has no drive line of its own. The drive LO is taken from the `Calibration`'s `LO` entry for the target when there is one, and from the drive bus otherwise.
  The `Calibration` at `calibration_path` must already carry a `CrosstalkMatrix`; the node raises otherwise.
  The parameters used are:
  ### **Required**

  Written under the node's parameters; any of these can also be overridden per target via `overwrites:`.

  - **freq_sweep** : `tuple[float, float, int]`.
    `np.linspace` args (start, stop, num) for the drive IF sweep. Relative: the
    bus's current `Parameter.IF` is added to it.

  - **drive_amplitude** : `float`.
    Drive pulse amplitude.

  - **drive_duration** : `int`.
    Drive pulse duration in ns.

  - **readout_amplitude** : `float`.
    Readout pulse amplitude.

  - **readout_duration** : `int`.
    Readout pulse duration in ns.

  - **averages** : `int`.
    Number of hardware averages.

  - **relax_duration** : `int`.
    Relaxation wait between shots in ns.

  ### **Optional**

  - **drive_gain** : `float`, default `1`.
    Output level of the drive source: power in dBm on a Rohde & Schwarz LO, gain on a
    QCM-RF.

  - **ringup_time** : `int`, default `0`.
    Time of the pulse needed to excite the resonator for readout (ns).

  - **overlap_time** : `int`, default `0`.
    Overlap between the end of the drive pulse and the start of the readout pulse (ns).

  ## **Example**
  ```yml
  two_tone:
    freq_sweep: [-300e6, 300e6, 301]
    drive_amplitude: 0.5
    drive_duration: 4000
    readout_amplitude: 0.075
    readout_duration: 2000
    averages: 1000
    relax_duration: 200000
    drive_gain: 0.8
    overlap_time: 4000
  ```
  ([PR #8](https://github.com/qilimanjaro-tech/seqtante-open/pull/8))

- Added Single Tone (registered as `single_tone` in the calibration tree) resonator spectroscopy experiment along with its fitter as an available fluxonium node.
  It sweeps the readout IF at zero flux, fits a Lorentzian to the rotated signal quadrature and writes the fitted IF back into the readout bus.
  The parameters used are:
  ### **Required**

  Written under the node's parameters; any of these can also be overridden per target via `overwrites:`.

  - **if_sweep** : `tuple[float, float, int]`.
    `np.linspace` args (start, stop, num) for the readout IF sweep. Relative: the
    bus's current `Parameter.IF` is added to it.

  - **readout_amplitude** : `float`.
    Readout pulse amplitude.

  - **readout_duration** : `int`.
    Readout pulse duration in ns.

  - **averages** : `int`.
    Number of hardware averages.

  - **relax_duration** : `int`.
    Relaxation wait between shots in ns.

  ### **Optional**

  - **ringup_time** : `int`, default `0`.
    Time of the pulse needed to excite the resonator for readout (ns).

  ## **Example**
  ```yml
  single_tone:
    if_sweep: [-1.5e6, 1.5e6, 201]
    readout_amplitude: 0.075
    readout_duration: 2000
    averages: 4000
    relax_duration: 200000
  ```
  ([PR #9](https://github.com/qilimanjaro-tech/seqtante-open/pull/9))

## Improved Documentation

- Added the licence to the pyproject and filled place-holder on `LICENCE`.

  Added **`towncrier`** as our changelog system. Each PR now adds a news fragment under **changes/** instead of editing a shared file, and `towncrier` build compiles them into `CHANGELOG.md` at release time.
  ([PR #5](https://github.com/qilimanjaro-tech/seqtante-open/pull/5))

## Misc

- Added a test suite. There was none before.

  ### Fixtures

  `tests/experiments/conftest.py` provides three, available to every test under `tests/experiments/`:

  - **`platform`** -- a real `Platform` built offline from a runcard the test module names via a module-level `RUNCARD_PATH`. Parameters are genuine; nothing connects, so no hardware is touched.
  - **`mock_db_manager`** -- replaces the `output_controller.db_manager` singleton with a `MagicMock`.
  - **`mock_recorder`** -- patches callables with recording stubs. Stubs are autospecced by default, so a call that would not match the real signature raises `TypeError` instead of being recorded. A test cannot keep asserting on a parameter the production code has renamed or dropped.

  ### Testing a fit class

  `FittingTestCase` in `tests/experiments/fitting/harness.py` gives a fit class inherited tests for `__init__`, `fit` and `plot` from four declarations:

  ```python
  class TestT1Fit(FittingTestCase):
      FIT_CLASS = T1Fit
      DATA = "t1_fit.h5"  # a committed .h5, or a builder called at test time
      INIT = {"measurement_id": 1, "target": "q1"}
      EXPECTED = {"optimized_params.thresh.1": pytest.approx(DECAY_RATE, rel=0.02)}
  ```

  The suite covers a constructor that blows up on the data, an output already populated before `fit()` runs (which would make `EXPECTED` meaningless), every `EXPECTED` path after `fit()`, a `plot()` that writes nothing or leaks an open matplotlib figure, a `plot()` that silently does nothing when `path` is `None`, a public method beyond `fit`/`plot` with no test of its own, and `INIT` drifting from a renamed constructor argument. Both matplotlib and plotly display paths are counted. `python -m tests.experiments.fitting.data.make_data` rewrites every committed `.h5` from its builder. See `tests/experiments/fitting/README.md`.

  ### The registry discovers both sides

  `test_registry.py` checks that every fit class has a case and that each case sits at the mirror of its fit class's module. Both sides come from subclass discovery rather than a hand-maintained list, so a fit class landing without a test fails on its own. It also catches a case pointed at something that has `fit`/`plot` but never inherited `FittingClass`.

  ### The harness reads runcards with ruamel

  `default_platform_before()` loads the test runcard with `ruamel.yaml`, the loader `qililab.data_management.build_platform` uses. PyYAML reads YAML 1.1, where an exponent with no decimal point and no sign is a string, so `ramp_rate: 2e7` arrived as `"2e7"` in the harness and as `20000000.0` everywhere else. `build_platform(default_platform_before()).to_dict()` now equals `build_platform(runcard=path).to_dict()`.
  ([PR #4](https://github.com/qilimanjaro-tech/seqtante-open/pull/4))

- Updated dependencies (all the added deps where already installed second-hand):
  - qililab {==0.32.0 (pypl)} -> {>=0.35.0(AWS code artefact)}
  - scikit-optimize (removed)
  - kaleido {==0.2.1} -> {>=1.2.0}
  - networkx (added) {>=3.1}
  - numpy (added) {>=1.26}
  - plotly (added) {>=6.0.0}
  - qcodes (added) {}
  - ruamel-yaml (added) {>=0.18.10}
  - scipy (added) {>=1.15}
  - xarray (added) {>=1.15}

  dev group:
  - h5py (added) {>=3.13.0}
  - towncrier (added) {>=25.8.0}

  Updated **python** version to 3.11-3.13.

  Added the **publish** workflow to build the wheels and publish them in AWS code artefact when making a release.
  ([PR #5](https://github.com/qilimanjaro-tech/seqtante-open/pull/5))


## 0.0.1

### Improvements

- First release.

## 0.0.2

### Bug fixes

- Improve readme.