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

"""The ``two_tone_vs_flux`` node: the flux sweet spot of one loop, from a two-tone map (ADR-0007, QHC-1804).

The second vertical slice and the root of every pipeline in the EuroQCS tree (``sweet_spot_flux``). One
two-tone saturation map runs per target: a QDAC steps the flux of the step's ``flux_axis`` (``z`` or ``x``)
across a window around the operating point's stored bias, and at every flux the drive IF is swept around
the operating point's stored drive IF. A Lorentzian per flux and a parabola through the qubit IFs give
the sweet spot as the parabola's vertex (``parabola_vertex``).

``apply`` writes that vertex where the step's ``apply_to`` says (ADR-0011, QHC-2009): by default, as a
measured flux bias, into the operating point's flux on the swept loop, leaving the crosstalk offsets
untouched; with ``crosstalk_offset`` (z loop only), into the crosstalk flux offset of the z bus, so the
theoretical sweet spot z = 0.5 lands on the vertex and every operating point of the qubit moves with it.
The fitted ``sweet_spot_flux_<loop>`` and ``fit_r2`` go to the DB (QHC-1497, QHC-1791).

The measurement is the shared ``two_tone_vs_flux_saturation`` experiment from ``qili-qprograms``
(SDK-403), consumed as a dependency, as the ``t1`` node does (QHC-1803).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from qili_qprograms.bus_alias import Role, bus_alias
from qili_qprograms.experiments import two_tone_vs_flux_saturation
from qili_qprograms.targets import QubitTarget
from qililab import Parameter

from seqtante_open.controllers.calibration_node import AnalysisResult, FluxSweepNode
from seqtante_open.controllers.verdicts import AnalysisError
from seqtante_open.experiments.fitting import FluxoniumTwoToneFluxModel
from seqtante_open.experiments.utils.qdac_utils import get_qdac_out_trigger, qdac_step_timings

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy as np
    from qili_qprograms.bus_alias import Axis
    from qili_qprograms.targets import Target
    from qililab.result import StreamArray

PARABOLA_VERTEX = "parabola_vertex"

#: Where ``apply`` writes the sweet spot (QHC-2009): the operating point's flux, or the crosstalk flux offset.
ApplyTo = Literal["operating_point", "crosstalk_offset"]
APPLY_TO_CHOICES: tuple[ApplyTo, ...] = ("operating_point", "crosstalk_offset")

#: The theoretical z sweet spot, in Φ0, that ``apply_to: crosstalk_offset`` moves onto the measured vertex.
#: Not an operating point: the ``sweet_spot`` point may sit slightly to a side of it.
NOMINAL_SWEET_SPOT_Z = 0.5

#: Stream/experiment name the map is stored under.
_EXPERIMENT_NAME = "two_tone_vs_flux_saturation"

#: Defaults for the optional step parameters (the node's ``defaults``); every one is overridable in the
#: tree. The measurement keys are named like the ``two_tone_vs_flux_saturation`` arguments. ``flux_axis``,
#: ``flux_sweep``, ``drive_if_sweep``, ``averages``, ``relax_duration``, ``drive_duration`` and
#: ``drive_amplitude`` have no default (``flux_axis`` so a tree still on the old ``loop`` key fails rather
#: than silently sweeping ``z``), and the drive instrument decides which of ``drive_power`` (Rohde & Schwarz, dBm) or
#: ``drive_gain`` (QCM-RF, [-1, 1]) the step must set.
TWO_TONE_VS_FLUX_DEFAULTS: Mapping[str, Any] = {
    "drive_ringup_time": 200,
    "drive_ringdown_time": 200,
    "drive_n_sigmas": 4,
    "overlap_time": 0,
    "readout_ringup_time": 0,
    # Times the whole map is measured; the stored map is the running average over them.
    "repetitions": 1,
    # QDAC settle wait after each step and idle time before the next, in ns. ``None`` computes them from
    # the QDAC low-pass filters (``qdac_step_timings``); set both or neither.
    "flux_settle_duration": None,
    "flux_pre_step_duration": None,
    # Minimum R² the parabola through the per-flux qubit IFs must reach to pass the step.
    "min_r2": 0.8,
    # Where apply writes the sweet spot, one of APPLY_TO_CHOICES.
    "apply_to": "operating_point",
}


def _write_map(stream_array: StreamArray, averaged: Sequence[np.ndarray]) -> None:
    """Write the averaged map, one acquisition shaped (IQ, flux, drive IF), as the stored (flux, drive IF, IQ)."""
    stream_array[()] = averaged[0].transpose(1, 2, 0)


@dataclass(frozen=True)
class SweetSpotFlux:
    """What ``analyze`` hands ``apply``: the measured sweet-spot bias on one loop, in Φ0."""

    loop: Axis
    flux: float


class TwoToneVsFluxNode(FluxSweepNode[SweetSpotFlux]):
    """A two-tone map against one flux loop, fit to a parabola whose vertex is the sweet spot (QHC-1804).

    A :class:`FluxSweepNode`: ``run`` does not place the operating point, the node does, right before the
    sweep, so the loop it does not sweep and the neighbours the point parks sit at their stored biases
    while the QDAC ramps the swept loop.
    """

    experiment = "two_tone_vs_flux"
    analyses = (PARABOLA_VERTEX,)
    defaults = TWO_TONE_VS_FLUX_DEFAULTS

    def execute_node(self, targets: list[Target]) -> dict[Target, list[int]]:
        """Run the two-tone map on each target around its operating point; return its measurement id."""
        return {target: [self._run_map(target)] for target in targets}

    def _run_map(self, target: Target) -> int:
        """Place the point, set its hardware, build the QDAC-ramped two-tone QProgram, run it and stream it.

        The flux and drive-IF windows are offsets from the operating point's stored flux on the swept loop
        and its stored drive IF, so the same tree recentres on every recalibration. The stored map holds
        the absolute fluxes (Φ0) and drive IFs (Hz) that were played.

        Raises:
            ValueError: if the target is a coupler, the loop is not ``z``/``x``, ``apply_to`` is not valid
                (:meth:`_apply_to`), or the operating point stores no bias on the swept loop.
        """
        if not isinstance(target, QubitTarget):
            raise ValueError(
                f"{target}: two_tone_vs_flux runs on qubits only; a coupler has no drive line of its own "
                "and the shared experiment has no readout-qubit mapping"
            )
        loop = self._loop(target)
        self._require_pulse(target, Role.readout, "readout")
        operating_point = self._operating_point(target)
        fluxes = self._absolute_sweep(target, "flux_sweep", operating_point.flux.on(loop))
        drive_ifs = self._absolute_sweep(target, "drive_if_sweep", operating_point.drive.if_)
        self._apply_to(target, loop)

        platform = self.context.platform
        readout_bus = bus_alias(target, Role.readout)
        settle, pre_step = qdac_step_timings(
            platform,
            self._param(target, "flux_settle_duration"),
            self._param(target, "flux_pre_step_duration"),
        )
        qprogram = two_tone_vs_flux_saturation(
            calibration=self.context.calibration,
            target=str(target),
            operating_point=self._operating_point_name(target),
            flux_sweep=fluxes,
            drive_if_sweep=drive_ifs,
            averages=self._param(target, "averages"),
            relax_duration=self._param(target, "relax_duration"),
            drive_duration=self._param(target, "drive_duration"),
            drive_amplitude=self._param(target, "drive_amplitude"),
            drive_ringup_time=self._param(target, "drive_ringup_time"),
            flux_settle_duration=math.ceil(settle),
            readout_time_of_flight=int(platform.get_parameter(alias=readout_bus, parameter=Parameter.TIME_OF_FLIGHT)),
            flux_axis=loop,
            drive_ringdown_time=self._param(target, "drive_ringdown_time"),
            drive_n_sigmas=self._param(target, "drive_n_sigmas"),
            overlap_time=self._param(target, "overlap_time"),
            flux_pre_step_duration=math.ceil(pre_step),
            qdac_trigger_channel=get_qdac_out_trigger(platform),
            readout_ringup_time=self._param(target, "readout_ringup_time"),
        )

        # The unswept loop and the parked neighbours sit at their stored biases; the QDAC ramps the swept one.
        self._place_operating_point(target)
        self._set_operating_point_hardware(target)
        return self._stream_map(target, qprogram, fluxes, drive_ifs, loop)

    def _stream_map(self, target: Target, qprogram: Any, fluxes: np.ndarray, drive_ifs: np.ndarray, loop: Axis) -> int:
        """Run the map ``repetitions`` times and stream the running average; return the measurement id."""
        flux_bus = bus_alias(target, Role.flux, loop)
        return self._stream(
            target,
            qprogram,
            experiment_name=_EXPERIMENT_NAME,
            # The loop names are the ones FluxoniumTwoToneFluxModel reads back.
            loops={
                "flux": {"array": fluxes, "units": "phi_0", "bus": flux_bus, "parameter": Parameter.FLUX.value},
                "IF_frequency": {
                    "array": drive_ifs,
                    "units": "Hz",
                    "bus": bus_alias(target, Role.drive),
                    "parameter": "IF_frequency",
                },
            },
            shape=(len(fluxes), len(drive_ifs), 2),
            write=_write_map,
            repetitions=self._param(target, "repetitions"),
            # The swept bus keeps the z and x maps of one qubit apart in the DB (ADR-0007).
            optional_identifier=flux_bus,
        )

    def analyze(self, target: Target, measurements: list[int]) -> AnalysisResult[SweetSpotFlux]:
        """Fit the map, check it, save ``sweet_spot_flux_<loop>``/``fit_r2``, plot, and return the vertex.

        Fit, then the acceptance checks, then save, then plot: a rejected fit never reaches the DB.

        Raises:
            AnalysisError: when fewer than three fluxes give a qubit line, the parabola has no vertex inside
                the swept window, or its R² is below the step's minimum or undefined. The target then
                fails the step.
        """
        loop = self._loop(target)
        operating_point = self._operating_point(target)
        model = FluxoniumTwoToneFluxModel(
            measurements[-1],
            target=str(target),
            # The graph sets data_folder to <data_root>/<step>/<target>; None shows the plot instead.
            path=self.parameters[target].get("data_folder"),
            lo=operating_point.drive.lo,
            flux_bus=bus_alias(target, Role.flux, loop),
        )
        model.fit()
        if not model.fitted:
            raise AnalysisError(f"{target} two-tone vs flux on '{loop}': no sweet spot inside the swept window")

        self._require_r2(target, model.r_squared)

        model.save_fitting(loop)
        plot = model.plot()
        return AnalysisResult(fitted=SweetSpotFlux(loop=loop, flux=model.center), plots=(plot,) if plot else ())

    def apply(self, target: Target, result: AnalysisResult[SweetSpotFlux]) -> None:
        """Store the measured sweet spot on the swept loop where the step's ``apply_to`` says (ADR-0011).

        ``operating_point``: the vertex becomes the operating point's flux on the loop; the crosstalk
        offsets are left untouched, so no other operating point moves. ``crosstalk_offset`` (z only): the
        operating point keeps its flux, and :data:`NOMINAL_SWEET_SPOT_Z` minus the vertex is added to the z bus's
        offset, so z = 0.5 lands where the vertex was measured and every operating point of the qubit
        moves with it (QHC-2009).
        """
        # analyze returns a vertex or raises, so apply always has one; the guard is a type narrow.
        if result.fitted is None:
            return
        loop = result.fitted.loop
        if self._apply_to(target, loop) == "crosstalk_offset":
            # qililab biases with M^-1 (flux - offsets): adding this shift makes z = 0.5 give the vertex's bias.
            self.crosstalk.add_flux_offset(
                bus_alias(target, Role.flux, loop), NOMINAL_SWEET_SPOT_Z - result.fitted.flux
            )
            return
        operating_point = self._operating_point(target)
        if loop == "z":
            operating_point.flux.z = result.fitted.flux
        else:
            operating_point.flux.x = result.fitted.flux

    def _apply_to(self, target: Target, loop: Axis) -> ApplyTo:
        """The step's ``apply_to``, checked before anything is measured.

        Raises:
            ValueError: if it is not one of :data:`APPLY_TO_CHOICES`, or it is ``crosstalk_offset`` and the loop is
                not ``z`` or the z bus is not in the crosstalk matrix.
        """
        apply_to = self._param(target, "apply_to")
        if apply_to not in APPLY_TO_CHOICES:
            raise ValueError(
                f"step '{self.name}': {target} apply_to must be one of {APPLY_TO_CHOICES}, not {apply_to!r}"
            )
        if apply_to == "crosstalk_offset":
            if loop != "z":
                raise ValueError(
                    f"step '{self.name}': {target} apply_to crosstalk_offset needs flux_axis z, not {loop!r}"
                )
            flux_bus = bus_alias(target, Role.flux, loop)
            if flux_bus not in self.context.calibration.crosstalk_matrix.flux_offsets:
                raise ValueError(
                    f"step '{self.name}': {target} apply_to crosstalk_offset needs {flux_bus} in the crosstalk matrix"
                )
        return apply_to
