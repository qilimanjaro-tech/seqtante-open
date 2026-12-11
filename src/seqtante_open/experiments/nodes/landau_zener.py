# Copyright 2026 Qilimanjaro Quantum Tech
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The ``landau_zener`` node: a compartmentalized Landau-Zener benchmark, scored against theory (ADR-0012).

The measurement is the shared ``generalized_linear_ramps`` experiment from ``qili-qprograms`` (SDK-402),
consumed as a dependency, as the ``t1`` node does (QHC-1803). Each row of the target's simulated-points
table fixes a φx and a linear z ramp from ``z_start`` to ``z_end``; the step's ``ramp_durations`` are the
durations T that ramp is played in. One QProgram is built per (φx, T), as ``generalized_linear_ramps``
plays one path: each repetition holds the fast flux at the reset point, ramps onto the row's start,
plays the z ramp in T, ramps to the readout point and reads out. φx is the outer loop of the stored
measurement and T the inner one, so the data is one φx-by-T surface. The base biases the slow flux lines
to the step's operating point (the idle point) before ``execute_node``; the fast-flux levels are relative
to it.

``analyze`` normalises the surface with the readout levels and scores it against the closed-form theory
curve with :class:`~seqtante_open.experiments.fitting.landau_zener_fit.LandauZenerFit`. It returns the
``rmse`` similarity score S as the benchmark value, which the run scores against the tree's thresholds;
``apply`` writes nothing, as a benchmark does (ADR-0002).

Where the inputs come from:

- The calibration file: the slow flux lines are biased to the step's operating point. The readout point
  gives the readout pulse (``readout-<readout_point>``), its weights, IF, LO and attenuation, and the
  |0>/|1> readout levels. The experimentalists choose it per chip and qubit (QHC-1999): the step's ``readout_point``, else the
  section's ``readout_point`` when the step runs at the section's operating point, else the step's
  operating point. The reset point is the operating point the step's ``reset_point`` names (the step's own
  by default). The simulated points are the ``simulated_points`` table of the target's ``landau_zener``
  experiment section (ADR-0012), seeded by hand from offline simulations.
- The step's tree parameters: the ramp durations, the entry/exit ramp durations, the reset hold, the
  averages, the readout ring-up and ``return_crossing``.
- The geometry: the score is against a single passage (ADR-0012), so before measuring every row is
  checked against the reset and readout points' z flux. The reset point must be on ``z_start``'s side of
  the row's ramp, so the entry ramp does not cross the anticrossing. A readout point on the same side
  makes the exit ramp cross it back; that is refused unless the step sets ``return_crossing: adiabatic``,
  the experimentalists' statement that they made the exit ramp adiabatic where it crosses.
- The AC crosstalk on the fast-flux lines: qililab corrects the levels for it when it compiles the
  QProgram. The step's ``ac_crosstalk`` (a raw 2x2 array over the ``z``/``x`` fast-flux buses) is used
  when set; otherwise the calibration's ``crosstalk_matrix_ac``.
"""

from __future__ import annotations

import copy
import itertools
import math
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from loguru import logger
from pydantic import BaseModel, ConfigDict, PositiveFloat, TypeAdapter, ValidationError, model_validator
from qili_qprograms.bus_alias import Role, bus_alias
from qili_qprograms.experiments import generalized_linear_ramps
from qili_qprograms.flux_path import FluxPath
from qililab.qprogram.crosstalk_matrix import CrosstalkMatrix

from seqtante_open.controllers.calibration_node import AnalysisResult, FixedFluxNode
from seqtante_open.controllers.verdicts import AnalysisError
from seqtante_open.experiments.fitting.landau_zener_fit import (
    DURATION_LOOP,
    PHI_X_LOOP,
    LandauZenerFit,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from qili_qprograms.calibration.model import ReadoutLevels
    from qili_qprograms.targets import Target
    from qililab import QProgram
    from qililab.qprogram.calibration import Calibration

THEORY_AGREEMENT = "theory_agreement"

#: Stream/experiment name the sweep is stored under.
_EXPERIMENT_NAME = "generalized_linear_ramps"

#: The fewest ramp durations a step may sweep: the decay fit behind sigma_hat has three free parameters (ADR-0012).
_MIN_RAMP_DURATIONS = 4
#: The shortest ramp a QProgram can play, in ns.
_MIN_RAMP_DURATION = 4
#: The ``return_crossing`` the step may state: ``adiabatic``, the exit ramp's crossing back is made adiabatic.
_RETURN_CROSSINGS = ("adiabatic",)

#: Defaults for the optional step parameters (the node's ``defaults``); every one is overridable in the
#: tree. The measurement keys are named like the ``generalized_linear_ramps`` arguments.
#: ``ramp_durations``, ``averages`` and ``relax_duration`` have no default. The entry ramp is needed unless
#: a row's ramp starts at the reset point's flux, and the exit ramp unless it ends at the readout point's.
#: ``readout_point`` ``None`` falls back to the section's, then to the step's operating point; ``return_crossing``
#: ``None`` refuses a readout point that makes the exit ramp cross the anticrossing back (QHC-1999).
LANDAU_ZENER_DEFAULTS: Mapping[str, Any] = {
    "reset_point": None,
    "readout_point": None,
    "return_crossing": None,
    "entry_ramp_duration": None,
    "entry_ramp_move_first": "z",
    "exit_ramp_duration": None,
    "exit_ramp_move_first": "both",
    "readout_ringup_time": 0,
    "ac_crosstalk": None,
}


class SimulatedPoint(BaseModel):
    """One row of a target's ``simulated_points`` table (ADR-0012): where the ramp runs, and Δ and Δε for P_LZ.

    ``phi_x``, ``z_start`` and ``z_end`` are in Φ₀, in the calibration file's ``flux.x``/``flux.z``
    convention; ``min_gap`` (Δ) and ``detuning_span`` (Δε) are in GHz. Every value must be finite: an
    infinite Δ or Δε would still give a finite S, so a seeding mistake would read as a Failed verdict.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    phi_x: float
    z_start: float
    z_end: float
    min_gap: PositiveFloat
    detuning_span: PositiveFloat

    @model_validator(mode="after")
    def _ramps(self) -> SimulatedPoint:
        if self.z_start == self.z_end:
            raise ValueError(f"z_start and z_end are both {self.z_start}, so there is no ramp")
        return self


_SIMULATED_POINTS = TypeAdapter(list[SimulatedPoint])


class LandauZenerNode(FixedFluxNode[None]):
    """A compartmentalized Landau-Zener transition, scored against the closed-form theory curve (ADR-0012).

    The benchmark unit (dimensionless) and direction (higher-is-better) come from the ``landau_zener``
    entry in ``NODE_REGISTRY``. The value is the ``rmse`` similarity score S, with its uncertainty.
    """

    experiment = "landau_zener"
    analyses = (THEORY_AGREEMENT,)
    defaults = LANDAU_ZENER_DEFAULTS

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        #: Each target's |0>/|1> readout levels, checked by :meth:`_run_sweep` before it measures.
        self._levels: dict[Target, ReadoutLevels] = {}
        #: Each target's simulated points, in the order :meth:`_run_sweep` swept them (φx ascending).
        self._points: dict[Target, list[SimulatedPoint]] = {}

    def execute_node(self, targets: list[Target]) -> dict[Target, list[int]]:
        """Run the Landau-Zener sweep on each target at its operating point; return its measurement id."""
        return {target: [self._run_sweep(target)] for target in targets}

    def _run_sweep(self, target: Target) -> int:
        """Build one QProgram per (φx, ramp duration), set the readout line, run them and stream the surface.

        The table, the ramp durations, the readout pulse and levels are checked and every QProgram is built
        before anything is measured (``run`` has already biased the slow flux lines), so a missing or
        malformed table, an over-long ramp, or levels the signal cannot be normalised with fail the target
        without measuring. It executes the QPrograms itself rather than through :meth:`_stream`, which
        repeats one QProgram compiled with the run's calibration: here each point is its own QProgram,
        compiled with the AC crosstalk of :meth:`_with_ac_crosstalk`, and stores the threshold. The
        stream array is the shared :meth:`_stream_array`.

        Raises:
            ValueError: if the table is missing or malformed (:meth:`_simulated_points`), the ramp
                durations are not usable (:meth:`_ramp_durations`), a ramp overruns the Qblox waveform
                memory (raised by the QProgram), a reset or readout point is not one of the target's
                operating points or is on the wrong side of a row's ramp (:meth:`_check_crossings`), the readout levels are missing or were taken with another
                pulse (:meth:`_readout_levels`), or no AC crosstalk is available for the fast-flux lines.
        """
        points = self._simulated_points(target)
        durations = self._ramp_durations(target)
        operating_point = self._operating_point_name(target)
        reset_point = self._reset_point_name(target, operating_point)
        readout_point = self._readout_point_name(target, operating_point)
        self._check_crossings(target, points, reset_point, readout_point)

        # Before measuring: the readout pulse the QProgram plays must be stored, with levels taken with it.
        readout_pulse = self._require_pulse(target, Role.readout, "readout", readout_point)
        self._levels[target] = self._readout_levels(target, readout_point)
        calibration = self._with_ac_crosstalk(target)
        qprograms = [
            [
                self._build(
                    target, operating_point, reset_point, readout_point, readout_pulse, self._ramp(point, duration)
                )
                for duration in durations
            ]
            for point in points
        ]

        self._set_readout_line(target, readout_point)

        platform = self.context.platform
        readout_bus = bus_alias(target, Role.readout)
        stream_array = self._stream_array(
            target,
            qprograms[0][0],
            experiment_name=_EXPERIMENT_NAME,
            shape=(len(points), len(durations), 3),
            # The loop names are the ones LandauZenerFit reads back; φx is the outer loop (ADR-0012).
            loops={
                PHI_X_LOOP: {
                    "array": [point.phi_x for point in points],
                    "units": "phi_0",
                    "bus": bus_alias(target, Role.fast_flux, "x"),
                    "parameter": PHI_X_LOOP,
                },
                DURATION_LOOP: {
                    "array": durations,
                    "units": "ns",
                    "bus": bus_alias(target, Role.fast_flux, "z"),
                    "parameter": DURATION_LOOP,
                },
            },
            calibration=calibration,
        )
        with stream_array:
            for k, row in enumerate(qprograms):
                for i, qprogram in enumerate(row):
                    result = platform.execute_qprogram(qprogram, calibration=calibration).results[readout_bus][0]
                    stream_array[k, i, :2] = result.array.T
                    stream_array[k, i, 2] = result.threshold[0]
        self._points[target] = points
        return self._measurement_id(stream_array)

    def _simulated_points(self, target: Target) -> list[SimulatedPoint]:
        """The target's ``simulated_points`` table (ADR-0012), sorted by φx.

        It is a field of the target's ``landau_zener`` experiment section, kept by qili-qprograms as a
        section-specific extra and validated here.

        Raises:
            ValueError: if the section or its table is missing or empty, a row is malformed, or two rows
                share a φx.
        """
        section = self._section_or_none(target)
        raw = (section.model_extra or {}).get("simulated_points") if section is not None else None
        if not raw:
            raise ValueError(
                f"{target}: the calibration file has no simulated_points table under "
                f"experiments.{self.experiment}.{target}, so there is no ramp to sweep or theory to score "
                "against (ADR-0012)"
            )
        try:
            points = _SIMULATED_POINTS.validate_python(raw)
        except ValidationError as error:
            raise ValueError(f"{target}: the simulated_points table is malformed: {error}") from error
        points.sort(key=lambda point: point.phi_x)
        phi_x = [point.phi_x for point in points]
        if len(set(phi_x)) != len(phi_x):
            raise ValueError(f"{target}: the simulated_points table has more than one row per phi_x: {phi_x}")
        return points

    def _reset_point_name(self, target: Target, operating_point: str) -> str:
        """The operating point ``target`` resets at: the step's ``reset_point``, else ``operating_point``.

        Raises:
            ValueError: if the step names a point ``target`` does not have.
        """
        named = self._param(target, "reset_point")
        return operating_point if named is None else self._checked_point_name(target, "reset_point", named)

    def _readout_point_name(self, target: Target, operating_point: str) -> str:
        """The operating point ``target`` reads out at, which the experimentalists choose per chip (QHC-1999).

        The step's ``readout_point``, else the section's ``readout_point`` when the step runs at the
        section's operating point (as the section's pulses apply), else ``operating_point``.

        Raises:
            ValueError: if the step or the section names a point ``target`` does not have.
        """
        named = self._param(target, "readout_point")
        if named is None:
            section = self._section_at(target, operating_point)
            named = (section.model_extra or {}).get("readout_point") if section is not None else None
        return operating_point if named is None else self._checked_point_name(target, "readout_point", named)

    def _check_crossings(
        self, target: Target, points: list[SimulatedPoint], reset_point: str, readout_point: str
    ) -> None:
        """Refuse a reset or readout point that makes the sweep pass the anticrossing more than once (QHC-1999).

        The score is against a single passage, the z ramp timed by T (ADR-0012). Each row's ramp runs from
        ``z_start`` to ``z_end`` across the anticrossing, so the side of the ramp a point's z flux is on
        says whether a ramp to or from it crosses. The entry ramp must not: the reset point is at or
        before ``z_start``. The exit ramp crosses back when the readout point is before ``z_end``, and
        then the node measures a double passage whose interference the theory curve does not describe.
        Where to read out is the experimentalists' call per chip, so that is allowed when the step sets
        ``return_crossing: adiabatic``, their statement that they made the exit ramp's crossing adiabatic;
        it is logged. The check assumes the anticrossing stays within [``z_start``, ``z_end``] as x moves.

        Raises:
            ValueError: if ``return_crossing`` is not ``None`` or ``adiabatic``; if the reset point is past
                ``z_start`` for some row; or if the readout point is before ``z_end`` for some row and
                ``return_crossing`` is not set.
        """
        return_crossing = self._param(target, "return_crossing")
        if return_crossing is not None and return_crossing not in _RETURN_CROSSINGS:
            raise ValueError(
                f"{target}: return_crossing must be one of {', '.join(_RETURN_CROSSINGS)} or unset; got {return_crossing!r}"
            )
        z_reset = self._operating_point(target, reset_point).flux.z
        z_readout = self._operating_point(target, readout_point).flux.z
        entering = [point.phi_x for point in points if not _before_start(z_reset, point)]
        if entering:
            raise ValueError(
                f"{target}: the reset point '{reset_point}' (z = {z_reset:g}) is past z_start of the ramp at "
                f"phi_x {entering}, so the entry ramp would cross the anticrossing before the ramp T is timed; "
                "name a reset_point on z_start's side (QHC-1999)"
            )
        returning = [point.phi_x for point in points if not _past_end(z_readout, point)]
        if not returning:
            return
        if return_crossing is None:
            raise ValueError(
                f"{target}: the readout point '{readout_point}' (z = {z_readout:g}) is before z_end of the ramp "
                f"at phi_x {returning}, so the exit ramp crosses the anticrossing back and the node would measure "
                "a double passage, not the single one the score assumes (ADR-0012). Name a readout_point past "
                "z_end, or make the exit ramp adiabatic where it crosses and set return_crossing: adiabatic "
                "(QHC-1999)"
            )
        logger.warning(
            "{}: the exit ramp crosses the anticrossing back to the readout point '{}' at phi_x {}; the score "
            "relies on the step's return_crossing: {}",
            target,
            readout_point,
            returning,
            return_crossing,
        )

    def _ramp_durations(self, target: Target) -> list[int]:
        """The step's ``ramp_durations``: the durations T of the z ramp, in ns, as whole numbers.

        Raises:
            ValueError: if there are fewer than four (the decay fit has three free parameters), one is not
                a whole number of ns or is shorter than 4 ns, or they are not strictly increasing.
        """
        raw = list(self._param(target, "ramp_durations"))
        if len(raw) < _MIN_RAMP_DURATIONS:
            raise ValueError(
                f"{target}: ramp_durations has {len(raw)} values; the score needs at least {_MIN_RAMP_DURATIONS}"
            )
        if any(not float(duration).is_integer() or duration < _MIN_RAMP_DURATION for duration in raw):
            raise ValueError(f"{target}: ramp_durations must be whole numbers of ns, at least 4 ns; got {raw}")
        durations = [int(duration) for duration in raw]
        if any(later <= earlier for earlier, later in itertools.pairwise(durations)):
            raise ValueError(f"{target}: ramp_durations must be strictly increasing; got {durations}")
        return durations

    @staticmethod
    def _ramp(point: SimulatedPoint, duration: int) -> FluxPath:
        """The z ramp of ``point`` played in ``duration`` ns at its φx: T is this ramp alone (ADR-0012)."""
        return FluxPath.from_waypoints([(point.z_end, point.phi_x, duration)], start=(point.z_start, point.phi_x))

    def _build(
        self,
        target: Target,
        operating_point: str,
        reset_point: str,
        readout_point: str,
        readout_pulse: str,
        flux_path: Any,
    ) -> QProgram:
        """The ``generalized_linear_ramps`` QProgram for one flux path.

        It idles at ``operating_point`` and reads out with ``readout_pulse``.
        """
        return generalized_linear_ramps(
            calibration=self.context.calibration,
            target=str(target),
            idle_operating_point=operating_point,
            reset_point=reset_point,
            readout_point=readout_point,
            flux_path=flux_path,
            averages=self._param(target, "averages"),
            relax_duration=self._param(target, "relax_duration"),
            readout_ringup_time=self._param(target, "readout_ringup_time"),
            entry_ramp_duration=self._ramp_duration(target, "entry_ramp_duration"),
            entry_ramp_move_first=self._param(target, "entry_ramp_move_first"),
            exit_ramp_duration=self._ramp_duration(target, "exit_ramp_duration"),
            exit_ramp_move_first=self._param(target, "exit_ramp_move_first"),
            readout_pulse_key=readout_pulse,
        )

    def _readout_levels(self, target: Target, point_name: str) -> ReadoutLevels:
        """The readout point's |0>/|1> readout levels, checked to be taken with the pulse the QProgram plays.

        Raises:
            ValueError: if the readout point stores no readout levels, stores them for another readout
                pulse (ADR-0001, D8), stores them without the IQ angle they were taken in, or stores equal
                levels, which cannot normalise the signal.
        """
        # The pulse generalized_linear_ramps plays at its readout point.
        readout_pulse = self._pulse(target, Role.readout, "readout", point_name)
        levels = self._operating_point(target, point_name).readout.levels
        if levels is None:
            raise ValueError(f"{target}: operating point '{point_name}' stores no readout levels to normalise with")
        if levels.pulse != readout_pulse:
            raise ValueError(
                f"{target}: the readout levels at operating point '{point_name}' were taken with pulse "
                f"'{levels.pulse}', but the QProgram plays '{readout_pulse}'; refusing to use them"
            )
        if levels.iq_angle is None:
            raise ValueError(
                f"{target}: the readout levels at operating point '{point_name}' have no iq_angle, so the signal "
                "cannot be rotated into their frame; rerun the rabi readout_levels step at that point"
            )
        if levels.level_0.nominal == levels.level_1.nominal:
            raise ValueError(
                f"{target}: the readout levels at operating point '{point_name}' are equal "
                f"({levels.level_0.nominal}), so they cannot normalise the signal"
            )
        return levels

    def _ramp_duration(self, target: Target, key: str) -> int | tuple[int, int] | None:
        """The step's ``key`` ramp duration; a YAML list ``[z, x]`` becomes the ``(z, x)`` pair the QProgram takes."""
        duration = self._param(target, key)
        return tuple(duration) if isinstance(duration, list) else duration

    def _with_ac_crosstalk(self, target: Target) -> Calibration:
        """The calibration the QProgram is compiled with, holding the AC crosstalk of the fast-flux lines.

        With the step's ``ac_crosstalk`` set, a shallow copy of the run's calibration carrying it as
        ``crosstalk_matrix_ac`` (the run's calibration is left as it was); otherwise the run's own, which
        must hold a ``crosstalk_matrix_ac``: without one qililab would fall back to the DC matrix, which
        does not cover the fast-flux buses.

        Raises:
            ValueError: if there is no AC crosstalk, or it has non-zero flux offsets on the fast-flux buses
                (qililab would subtract them from levels already relative to the idle point).
        """
        calibration = self.context.calibration
        fast_flux_buses = [
            bus_alias(target, Role.fast_flux, "z"),
            bus_alias(target, Role.fast_flux, "x"),
        ]
        ac_crosstalk = self._param(target, "ac_crosstalk")
        if ac_crosstalk is not None:
            calibration = copy.copy(calibration)
            calibration.crosstalk_matrix_ac = CrosstalkMatrix.from_array(
                buses=fast_flux_buses, matrix_array=np.asarray(ac_crosstalk, dtype=float)
            )
        matrix = calibration.crosstalk_matrix_ac
        if matrix is None:
            raise ValueError(
                f"{target}: no AC crosstalk for the fast-flux lines; set the step's ac_crosstalk or the "
                "calibration's crosstalk_matrix_ac"
            )
        if any(matrix.flux_offsets.get(bus, 0) != 0 for bus in fast_flux_buses):
            raise ValueError(
                f"{target}: the AC crosstalk has non-zero flux offsets on {fast_flux_buses}; the fast-flux levels "
                "are already relative to the idle point, so they must be zero"
            )
        return calibration

    def analyze(self, target: Target, measurements: list[int]) -> AnalysisResult[None]:
        """Score the surface against the theory curve, save ``score_s``/``rmse``, plot, and report the ``rmse`` S.

        The |0>/|1> readout levels and their IQ angle are the readout point's and the Δ, Δε the table's,
        both checked by :meth:`_run_sweep` before it measured. Fit, then the check, then save, then plot:
        an undefined score never reaches the DB.

        Raises:
            AnalysisError: when the ``rmse`` S is undefined: a non-finite point in the data, or a zero
                reference distance. The target then fails the step.
        """
        levels, points = self._levels[target], self._points[target]
        model = LandauZenerFit(
            measurement_id=measurements[-1],
            target=str(target),
            level_0=levels.level_0.nominal,
            level_1=levels.level_1.nominal,
            iq_angle=cast("float", levels.iq_angle),
            min_gap=[point.min_gap for point in points],
            detuning_span=[point.detuning_span for point in points],
            path=self.parameters[target].get("data_folder"),
        )
        model.fit()
        score = model.score
        if not math.isfinite(score.value):
            raise AnalysisError(
                f"{target}: the Landau-Zener score is undefined (S = {score.value}, D = {score.distance}, "
                f"D_ref = {score.reference}); a non-finite point in the data or a zero reference distance"
            )
        model.save_fitting()
        plot = model.plot()
        uncertainty = score.uncertainty if math.isfinite(score.uncertainty) else None
        return AnalysisResult(value=score.value, uncertainty=uncertainty, plots=(plot,) if plot else ())

    def apply(self, target: Target, result: AnalysisResult[None]) -> None:
        """A benchmark writes nothing to the calibration file; the run records the verdict (ADR-0002)."""


def _before_start(z: float, point: SimulatedPoint) -> bool:
    """Whether ``z`` is at or before the start of ``point``'s ramp, on the side the ramp leaves from."""
    return (z - point.z_start) * (point.z_end - point.z_start) <= 0


def _past_end(z: float, point: SimulatedPoint) -> bool:
    """Whether ``z`` is at or past the end of ``point``'s ramp, on the side the ramp arrives at."""
    return (z - point.z_end) * (point.z_end - point.z_start) >= 0
