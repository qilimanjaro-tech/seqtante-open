"""Tests for the ``landau_zener`` benchmark node (QHC-1808, QHC-1921, ADR-0012).

The node runs the full three-phase ``run`` with the real ``generalized_linear_ramps`` QProgram from
``qili-qprograms`` (a spy records its arguments), and a platform that executes nothing: ``StreamArray``,
the scoring fit, the DB and the calibration save are stubbed. The tests check that the node reads the
target's simulated-points table, builds one QProgram per (phi_x, ramp duration) at the step's operating
point, compiles them with the AC crosstalk of the fast-flux lines, sets the readout line, hands the fit
the readout levels and each row's Delta and Delta-epsilon, and reports the ``rmse`` S as the value the run
scores (higher is better).
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
from qili_qprograms.bus_alias import Role
from qili_qprograms.calibration.io import write_calibration_file
from qili_qprograms.calibration.model import (
    CalibrationFile,
    DriveFreqs,
    ExperimentSection,
    Flux,
    Measured,
    OperatingPoint,
    ReadoutFreqs,
    ReadoutLevels,
)
from qili_qprograms.targets import ExperimentTarget
from qililab import IQPair, Parameter, Square
from qililab.qprogram.calibration import Calibration
from qililab.qprogram.crosstalk_matrix import CrosstalkMatrix

from seqtante_open.controllers.node_registry import BenchmarkDirection
from seqtante_open.controllers.verdicts import BenchmarkThresholds, Verdict
from seqtante_open.experiments.fitting.landau_zener_fit import Score
from seqtante_open.experiments.nodes import LandauZenerNode
from seqtante_open.experiments.nodes import landau_zener as lz_module
from tests.experiments.nodes.harness import ExecutingPlatform, FakeStreamArray, build_context, stub_output_and_save

Q1 = ExperimentTarget.from_str("q1")
DC_FLUX_BUSES = ["flux_z_q1", "flux_x_q1"]
FAST_FLUX_BUSES = ["fast_flux_z_q1", "fast_flux_x_q1"]
READOUT_BUS = "readout_q1"
READOUT_LO = 7e9
READOUT_IF = 1e8
READOUT_ATT = 50.0
IDLE = (0.1, 0.2)
SWEET_SPOT = (0.0, 0.5)
#: Past z_end of every row, so the exit ramp does not cross the anticrossing back (QHC-1999).
FAR_SIDE = (0.4, 0.2)
FAR_SIDE_LO = 7.2e9
LEVEL_0 = 0.0
LEVEL_1 = 1.0
IQ_ANGLE = -0.9
THRESHOLD = 0.25
RESET_PULSE = "readout-reset"
READOUT_PULSE = "readout-far_side"
#: |1> at the reset point, distinct from the far side's, to tell which levels normalised the signal.
RESET_LEVEL_1 = 0.5
AC_CROSSTALK = [[1.0, 0.1], [0.05, 1.0]]

#: The table as it is seeded, out of phi_x order; the node sweeps it sorted. Neither ramp starts or ends
#: at the reset point's flux, so both need the entry and exit ramps. Both ramps run up in z, between the
#: reset point (z = 0.1) and the far side (z = 0.4).
SIMULATED_POINTS = [
    {"phi_x": 0.25, "z_start": 0.15, "z_end": 0.3, "min_gap": 0.065, "detuning_span": 1.85},
    {"phi_x": 0.2, "z_start": 0.12, "z_end": 0.28, "min_gap": 0.05, "detuning_span": 1.9},
]
RAMP_DURATIONS = [10, 20, 40, 80]
SCORE = Score(value=0.9, uncertainty=0.02, distance=0.04, reference=0.4)

PARAMS = {
    "ramp_durations": RAMP_DURATIONS,
    "relax_duration": 1_000,
    "averages": 1_000,
    "entry_ramp_duration": [40, 60],
    "exit_ramp_duration": 50,
    "ac_crosstalk": AC_CROSSTALK,
    "readout_point": "far_side",
}


class LandauZenerPlatform(ExecutingPlatform):
    """The shared :class:`ExecutingPlatform` with no instruments, recording each execution's calibration and parameters.

    It declares no instrument: the node plays no drive, so asking for one is an error.
    """

    def __init__(self) -> None:
        super().__init__(instruments={})
        self.runs: list[dict] = []

    def execute_qprogram(self, qprogram, calibration=None, **kwargs):
        self.runs.append({"calibration": calibration, "values": dict(self.values)})
        return super().execute_qprogram(qprogram, calibration=calibration, **kwargs)

    def results(self) -> dict:
        return {READOUT_BUS: [SimpleNamespace(array=np.array([0.5, -0.5]), threshold=[THRESHOLD])]}


class FakeLandauZenerFit:
    """Scripted stand-in for ``LandauZenerFit``: no DB load, records its arguments, scores :data:`SCORE`."""

    last: ClassVar[dict] = {}
    saves: ClassVar[int] = 0
    score = SCORE

    def __init__(self, measurement_id, target, level_0, level_1, iq_angle, min_gap, detuning_span, path=None):
        type(self).last = {
            "measurement_id": measurement_id,
            "target": target,
            "level_0": level_0,
            "level_1": level_1,
            "iq_angle": iq_angle,
            "min_gap": list(min_gap),
            "detuning_span": list(detuning_span),
        }

    def fit(self):
        return {}

    def save_fitting(self):
        type(self).saves += 1

    def plot(self):
        return None


def _point(
    flux: tuple[float, float],
    levels_pulse: str,
    level_1: float = LEVEL_1,
    readout_lo: float = READOUT_LO,
    iq_angle: float | None = IQ_ANGLE,
) -> OperatingPoint:
    return OperatingPoint(
        flux=Flux(z=flux[0], x=flux[1]),
        drive=DriveFreqs(lo=2.9e9, if_=-0.1e9),
        readout=ReadoutFreqs(
            lo=readout_lo,
            if_=READOUT_IF,
            attenuation=READOUT_ATT,
            levels=ReadoutLevels(
                pulse=levels_pulse,
                level_0=Measured(nominal=LEVEL_0, std=0.0),
                level_1=Measured(nominal=level_1, std=0.0),
                iq_angle=iq_angle,
            ),
        ),
    )


def _add_readout_pulse(calibration: Calibration, name: str) -> None:
    calibration.add_waveform(
        READOUT_BUS, name, IQPair(I=Square(amplitude=0.1, duration=1000), Q=Square(amplitude=0.0, duration=1000))
    )


def _calibration(
    readout_levels_pulse: str = READOUT_PULSE,
    simulated_points: list | None = SIMULATED_POINTS,
    level_1: float = LEVEL_1,
    section_readout_point: str | None = None,
    iq_angle: float | None = IQ_ANGLE,
) -> Calibration:
    """The reset point idles and resets; ``far_side``, past every row's z_end, reads out with its own levels.

    ``readout_levels_pulse``, ``level_1`` and ``iq_angle`` are ``far_side``'s; ``reset`` keeps levels for its
    own pulse with |1> at 0.5, so a test can tell which point's levels normalised the signal.
    """
    calibration = Calibration()
    # The run needs a DC crosstalk matrix to set the slow flux (separate from the AC one on the fast lines).
    calibration.crosstalk_matrix = CrosstalkMatrix.from_array(buses=DC_FLUX_BUSES, matrix_array=np.eye(2))
    _add_readout_pulse(calibration, RESET_PULSE)
    _add_readout_pulse(calibration, READOUT_PULSE)
    extra = {} if simulated_points is None else {"simulated_points": simulated_points}
    if section_readout_point is not None:
        extra["readout_point"] = section_readout_point
    write_calibration_file(
        calibration,
        CalibrationFile(
            operating_points_version=1,
            operating_points={
                "q1": {
                    "reset": _point(IDLE, RESET_PULSE, RESET_LEVEL_1),
                    "sweet_spot": _point(SWEET_SPOT, "readout-sweet_spot"),
                    "far_side": _point(
                        FAR_SIDE, readout_levels_pulse, level_1, readout_lo=FAR_SIDE_LO, iq_angle=iq_angle
                    ),
                },
            },
            experiments={
                "landau_zener": {
                    "q1": ExperimentSection(
                        operating_point="reset",
                        pulses={Role.readout: RESET_PULSE},
                        **extra,
                    )
                }
            },
        ),
    )
    return calibration


def _make(
    calibration: Calibration, platform: LandauZenerPlatform, thresholds: BenchmarkThresholds | None = None, **params
) -> LandauZenerNode:
    return LandauZenerNode(
        name="lz",
        idx=0,
        targets=[Q1],
        parameters={Q1: {**PARAMS, **params}},
        context=build_context(calibration, platform),
        thresholds={Q1: thresholds} if thresholds else None,
    )


@pytest.fixture
def builds(monkeypatch) -> list[dict]:
    """Spy on the real QProgram builder; stub the stream, the fit and the output/save."""
    recorded: list[dict] = []
    real_build = lz_module.generalized_linear_ramps

    def spy(**kwargs):
        recorded.append(kwargs)
        return real_build(**kwargs)

    monkeypatch.setattr(lz_module, "generalized_linear_ramps", spy)
    monkeypatch.setattr(lz_module, "LandauZenerFit", FakeLandauZenerFit)
    monkeypatch.setattr(FakeLandauZenerFit, "last", {})
    monkeypatch.setattr(FakeLandauZenerFit, "saves", 0)
    stub_output_and_save(monkeypatch)
    return recorded


def test_sweeps_each_phi_x_row_over_the_ramp_durations_and_reports_the_score(builds):
    calibration = _calibration()
    platform = LandauZenerPlatform()
    node = _make(calibration, platform)

    failed = node.run({})

    assert failed == []
    # One QProgram per (phi_x, T): rows sorted by phi_x, durations inner, idling and resetting at the step's
    # operating point and reading out at the step's readout point, past every row's z_end.
    rows = sorted(SIMULATED_POINTS, key=lambda row: row["phi_x"])
    assert len(builds) == len(rows) * len(RAMP_DURATIONS)
    expected = [(row, duration) for row in rows for duration in RAMP_DURATIONS]
    for build, (row, duration) in zip(builds, expected, strict=True):
        assert build["calibration"] is calibration
        assert build["target"] == "q1"
        assert (build["idle_operating_point"], build["reset_point"], build["readout_point"]) == (
            "reset",
            "reset",
            "far_side",
        )
        # The z ramp alone, from z_start to z_end at the row's phi_x, played in T (ADR-0012).
        path = build["flux_path"]
        assert (path.start, path.end, path.duration) == (
            (row["z_start"], row["phi_x"]),
            (row["z_end"], row["phi_x"]),
            duration,
        )
        assert (build["averages"], build["relax_duration"], build["readout_ringup_time"]) == (1_000, 1_000, 0)
        assert build["readout_pulse_key"] == READOUT_PULSE
        # A YAML [z, x] ramp duration reaches the QProgram as its (z, x) pair; the move order is defaulted.
        assert build["entry_ramp_duration"] == (40, 60)
        assert build["exit_ramp_duration"] == 50
        assert (build["entry_ramp_move_first"], build["exit_ramp_move_first"]) == ("z", "both")
    # Each QProgram ran with the step's AC crosstalk on the fast-flux lines, on a copy of the calibration.
    assert platform.executions == len(builds)
    for execution in platform.runs:
        compiled_with = execution["calibration"]
        assert compiled_with is not calibration
        assert set(compiled_with.crosstalk_matrix_ac.matrix) == set(FAST_FLUX_BUSES)
        assert compiled_with.crosstalk_matrix_ac.matrix["fast_flux_z_q1"]["fast_flux_x_q1"] == pytest.approx(0.1)
        # The readout line sits at the readout point's LO and attenuation; no drive is touched.
        assert execution["values"][READOUT_BUS, Parameter.LO_FREQUENCY] == int(FAR_SIDE_LO)
        assert execution["values"][READOUT_BUS, Parameter.OUT0_ATT] == int(READOUT_ATT)
        assert all(alias != "drive_q1" for alias, _ in execution["values"])
    assert calibration.crosstalk_matrix_ac is None
    # The stream is the phi_x-by-T surface: IQ and the threshold per point, phi_x the outer loop.
    stream = FakeStreamArray.last
    assert stream is not None
    assert stream.kwargs["shape"] == (2, 4, 3)
    assert list(stream.kwargs["loops"]) == ["phi_x", "ramp_duration"]
    assert stream.kwargs["loops"]["phi_x"]["array"] == [0.2, 0.25]
    assert stream.kwargs["loops"]["ramp_duration"]["array"] == RAMP_DURATIONS
    assert ((1, 3, 2), THRESHOLD) in stream.writes
    # analyze scored with the readout point's levels and each row's Delta and Delta-epsilon, in sweep order.
    assert FakeLandauZenerFit.last == {
        "measurement_id": FakeStreamArray.measurement_id,
        "target": "q1",
        "level_0": LEVEL_0,
        "level_1": LEVEL_1,
        "iq_angle": IQ_ANGLE,
        "min_gap": [0.05, 0.065],
        "detuning_span": [1.9, 1.85],
    }
    assert FakeLandauZenerFit.saves == 1
    # No thresholds in this step: the value is reported, but left unscored.
    (unscored,) = node.unscored_benchmarks
    assert (unscored.value, unscored.uncertainty, unscored.reason) == (SCORE.value, SCORE.uncertainty, "no thresholds")


@pytest.mark.parametrize(
    ("passed", "warning", "verdict"),
    [(0.8, 0.5, Verdict.passed), (0.95, 0.85, Verdict.warning), (0.99, 0.95, Verdict.failed)],
)
def test_the_score_is_judged_higher_is_better(builds, passed, warning, verdict):
    thresholds = BenchmarkThresholds(
        passed=passed, warning=warning, unit=None, direction=BenchmarkDirection.higher_is_better
    )
    node = _make(_calibration(), LandauZenerPlatform(), thresholds=thresholds)

    assert node.run({}) == []

    (result,) = node.benchmark_results
    assert result.verdict is verdict


def test_the_reset_point_can_be_another_operating_point(builds):
    _make(_calibration(), LandauZenerPlatform(), reset_point="sweet_spot").run({})

    assert {build["reset_point"] for build in builds} == {"sweet_spot"}
    assert {build["readout_point"] for build in builds} == {"far_side"}


def test_without_a_step_matrix_the_calibrations_ac_crosstalk_is_used(builds):
    calibration = _calibration()
    calibration.crosstalk_matrix_ac = CrosstalkMatrix.from_array(buses=FAST_FLUX_BUSES, matrix_array=np.eye(2))
    platform = LandauZenerPlatform()

    failed = _make(calibration, platform, ac_crosstalk=None).run({})

    assert failed == []
    assert all(execution["calibration"] is calibration for execution in platform.runs)


@pytest.mark.parametrize(
    "params",
    [
        pytest.param({"ac_crosstalk": None}, id="no_ac_crosstalk"),
        pytest.param({"entry_ramp_duration": None}, id="ramp_needs_an_entry_ramp"),
        pytest.param({"ramp_durations": [10, 20, 40]}, id="too_few_durations"),
        pytest.param({"ramp_durations": [10, 40, 20, 80]}, id="durations_not_increasing"),
        pytest.param({"ramp_durations": [10, 20.5, 40, 80]}, id="fractional_duration"),
        pytest.param({"ramp_durations": [2, 20, 40, 80]}, id="duration_under_4_ns"),
        pytest.param({"readout_point": "nowhere"}, id="unknown_readout_point"),
        pytest.param({"return_crossing": "diabatic"}, id="unknown_return_crossing"),
    ],
)
def test_an_unrunnable_step_fails_the_target_before_measuring(builds, params):
    platform = LandauZenerPlatform()

    failed = _make(_calibration(), platform, **params).run({})

    assert failed == ["q1"]
    assert platform.executions == 0
    assert FakeStreamArray.last is None


@pytest.mark.parametrize(
    "simulated_points",
    [
        pytest.param(None, id="no_table"),
        pytest.param([], id="empty_table"),
        pytest.param([{**SIMULATED_POINTS[0], "min_gap": -0.01}], id="negative_gap"),
        pytest.param([{**SIMULATED_POINTS[0], "z_end": SIMULATED_POINTS[0]["z_start"]}], id="no_ramp"),
        pytest.param([{**SIMULATED_POINTS[0], "flux": 0.1}], id="unknown_key"),
        pytest.param([SIMULATED_POINTS[0], {**SIMULATED_POINTS[1], "phi_x": 0.25}], id="repeated_phi_x"),
        pytest.param([{**SIMULATED_POINTS[0], "min_gap": math.inf}], id="infinite_gap"),
        pytest.param([{**SIMULATED_POINTS[0], "detuning_span": math.inf}], id="infinite_span"),
        pytest.param([{**SIMULATED_POINTS[0], "phi_x": math.nan}], id="nan_phi_x"),
        pytest.param([{**SIMULATED_POINTS[0], "z_end": math.nan}], id="nan_z_end"),
        pytest.param([{**SIMULATED_POINTS[0], "z_start": -math.inf}], id="infinite_z_start"),
    ],
)
def test_a_missing_or_malformed_table_fails_the_target_before_measuring(builds, simulated_points):
    """Without a usable table there is no ramp to sweep and no theory to score against (ADR-0012)."""
    platform = LandauZenerPlatform()

    failed = _make(_calibration(simulated_points=simulated_points), platform).run({})

    assert failed == ["q1"]
    assert platform.executions == 0
    assert FakeStreamArray.last is None


def test_ac_crosstalk_with_flux_offsets_is_refused(builds):
    calibration = _calibration()
    matrix = CrosstalkMatrix.from_array(buses=FAST_FLUX_BUSES, matrix_array=np.eye(2))
    matrix.flux_offsets["fast_flux_z_q1"] = 0.01
    calibration.crosstalk_matrix_ac = matrix
    platform = LandauZenerPlatform()

    failed = _make(calibration, platform, ac_crosstalk=None).run({})

    assert failed == ["q1"]
    assert platform.executions == 0


def test_refuses_readout_levels_taken_with_a_different_pulse_before_measuring(builds):
    # Levels stored under a different pulse than the QProgram plays -> ADR-0001 D8 refusal, before the sweep.
    platform = LandauZenerPlatform()
    node = _make(_calibration(readout_levels_pulse="readout-other"), platform)

    failed = node.run({})

    assert failed == ["q1"]  # the target fails the step; no benchmark is recorded
    assert platform.executions == 0
    assert FakeStreamArray.last is None
    assert FakeLandauZenerFit.last == {}
    assert node.benchmark_results == ()


def test_refuses_readout_levels_without_an_iq_angle_before_measuring(builds):
    """Levels written before the angle was stored can't be matched to the signal's frame."""
    platform = LandauZenerPlatform()
    node = _make(_calibration(iq_angle=None), platform)

    failed = node.run({})

    assert failed == ["q1"]
    assert platform.executions == 0
    assert FakeStreamArray.last is None


def test_refuses_equal_readout_levels_before_measuring(builds):
    """Equal |0> and |1> levels leave nothing to normalise by, so the target fails before the sweep."""
    platform = LandauZenerPlatform()
    node = _make(_calibration(level_1=LEVEL_0), platform)

    failed = node.run({})

    assert failed == ["q1"]
    assert platform.executions == 0
    assert FakeStreamArray.last is None


def test_a_step_naming_another_point_idles_reads_out_and_normalises_there(builds):
    """The section names ``reset``; a step naming ``sweet_spot`` and no readout point runs there (QHC-1936)."""
    calibration = _calibration()
    _add_readout_pulse(calibration, "readout-sweet_spot")

    # Reading out where it resets, the exit ramp crosses back, so the step states it is adiabatic.
    node = _make(
        calibration,
        LandauZenerPlatform(),
        operating_point="sweet_spot",
        readout_point=None,
        return_crossing="adiabatic",
    )
    failed = node.run({})

    assert failed == []
    assert {(build["idle_operating_point"], build["readout_point"]) for build in builds} == {
        ("sweet_spot", "sweet_spot")
    }
    # Normalised with sweet_spot's levels, not reset's.
    assert FakeLandauZenerFit.last["level_1"] == LEVEL_1


def test_a_missing_readout_pulse_fails_the_target_before_measuring(builds):
    platform = LandauZenerPlatform()

    # No readout-sweet_spot pulse is stored.
    failed = _make(_calibration(), platform, readout_point="sweet_spot", return_crossing="adiabatic").run({})

    assert failed == ["q1"]
    assert builds == []
    assert platform.executions == 0


def test_reading_out_before_z_end_without_stating_the_return_crossing_fails_before_measuring(builds):
    """The reset point is before z_start, so reading out there makes the exit ramp cross back (QHC-1999)."""
    platform = LandauZenerPlatform()
    node = _make(_calibration(), platform, readout_point=None)

    with pytest.raises(ValueError, match=r"before z_end of the ramp at phi_x \[0.2, 0.25\].*return_crossing"):
        node.execute_node([Q1])
    assert node.run({}) == ["q1"]
    assert builds == []
    assert platform.executions == 0


def test_a_stated_adiabatic_return_crossing_reads_out_before_z_end_and_is_logged(builds, warnings_log):
    platform = LandauZenerPlatform()

    failed = _make(_calibration(), platform, readout_point=None, return_crossing="adiabatic").run({})

    assert failed == []
    assert {build["readout_point"] for build in builds} == {"reset"}
    assert all(run["values"][READOUT_BUS, Parameter.LO_FREQUENCY] == int(READOUT_LO) for run in platform.runs)
    assert FakeLandauZenerFit.last["level_1"] == RESET_LEVEL_1
    assert any("crosses the anticrossing back to the readout point 'reset'" in message for message in warnings_log)


def test_a_reset_point_past_z_start_fails_even_with_the_return_crossing_stated(builds):
    """The entry ramp would cross the anticrossing before T is timed, which no statement makes single-passage."""
    platform = LandauZenerPlatform()
    node = _make(_calibration(), platform, reset_point="far_side", return_crossing="adiabatic")

    with pytest.raises(ValueError, match="entry ramp would cross the anticrossing"):
        node.execute_node([Q1])
    assert platform.executions == 0


def test_the_sections_readout_point_is_used_when_the_step_names_none(builds):
    failed = _make(_calibration(section_readout_point="far_side"), LandauZenerPlatform(), readout_point=None).run({})

    assert failed == []
    assert {build["readout_point"] for build in builds} == {"far_side"}


def test_the_sections_readout_point_is_ignored_when_the_step_runs_at_another_point(builds):
    """As the section's pulses, its readout point belongs to the section's operating point (``reset``)."""
    calibration = _calibration(section_readout_point="far_side")
    _add_readout_pulse(calibration, "readout-sweet_spot")

    node = _make(
        calibration,
        LandauZenerPlatform(),
        operating_point="sweet_spot",
        readout_point=None,
        return_crossing="adiabatic",
    )

    assert node.run({}) == []
    assert {build["readout_point"] for build in builds} == {"sweet_spot"}


def test_a_ramp_down_in_z_resets_above_z_start_and_reads_out_below_z_end(builds):
    """The sides follow each row's ramp direction, not a fixed z: here the far side resets and reset reads out."""
    descending = [{**row, "z_start": row["z_end"], "z_end": row["z_start"]} for row in SIMULATED_POINTS]

    failed = _make(
        _calibration(simulated_points=descending), LandauZenerPlatform(), reset_point="far_side", readout_point="reset"
    ).run({})

    assert failed == []
    assert {(build["reset_point"], build["readout_point"]) for build in builds} == {("far_side", "reset")}


@pytest.mark.parametrize(
    ("z", "before_start", "past_end"),
    [
        pytest.param(0.0, True, False, id="before_start"),
        pytest.param(0.1, True, False, id="at_start"),
        pytest.param(0.2, False, False, id="inside"),
        pytest.param(0.3, False, True, id="at_end"),
        pytest.param(0.4, False, True, id="past_end"),
    ],
)
@pytest.mark.parametrize("descending", [False, True], ids=["up", "down"])
def test_the_side_of_a_ramp_a_z_flux_is_on(z, before_start, past_end, descending):
    point = lz_module.SimulatedPoint(phi_x=0.2, z_start=0.1, z_end=0.3, min_gap=0.05, detuning_span=1.9)
    if descending:
        # Mirror the ramp and z about 0.2: the same geometry, ramping down.
        point = point.model_copy(update={"z_start": 0.3, "z_end": 0.1})
        z = round(0.4 - z, 12)

    assert lz_module._before_start(z, point) is before_start
    assert lz_module._past_end(z, point) is past_end


@pytest.mark.parametrize("key", ["reset_point", "readout_point"])
def test_an_unknown_reset_or_readout_point_is_refused_as_an_unknown_operating_point_is(builds, key):
    node = _make(_calibration(), LandauZenerPlatform(), **{key: "nowhere"})

    with pytest.raises(ValueError, match=rf"step 'lz': q1 {key} 'nowhere' is not one of its operating points"):
        node.execute_node([Q1])


def test_an_unknown_readout_point_in_the_section_is_refused(builds):
    node = _make(_calibration(section_readout_point="nowhere"), LandauZenerPlatform(), readout_point=None)

    with pytest.raises(ValueError, match="readout_point 'nowhere' is not one of its operating points"):
        node.execute_node([Q1])
