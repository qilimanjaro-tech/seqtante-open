---
status: accepted
---

# Sweet-spot recalibration stores the measured flux bias by default, and the tree can choose a crosstalk-offset correction

> **Where this lives now (QHC-1933).** The calibration-file model, its I/O, the pulse-name grammar, bus aliases and targets are implemented in [qili-qprograms](https://github.com/qilimanjaro-tech/qili-qprograms) (`qili_qprograms.calibration`, `qili_qprograms.bus_alias`, `qili_qprograms.targets`), because its QPrograms read the calibration file. seqtante-open imports them. A change to the format is a qili-qprograms PR plus a `uv.lock` bump here.

ADR-0001 proposed that sweet-spot recalibration corrects the crosstalk flux offset, so the sweet spot sits at its nominal flux and every operating point of the qubit moves with it, and noted the operators instead store the absolute flux today — leaving the choice to its own ADR. We decided to **keep the operators' approach**: by default, sweet-spot recalibration does **not** modify the crosstalk offset. *(Amended 2026-12-11, QHC-2009: a tree can choose the offset correction instead, on the z loop; see The decision.)* It records where the qubit's sweet spot is at that moment, as a measured flux bias, which may differ from one day to the next. Confirmed by Gonzalo Troncoso on the EuroQCS December final-design review (2026-11-02).

## The decision

- The sweet-spot operating point stores the **measured flux bias** (`flux.z`, `flux.x`) found by the recalibration, as a value in the calibration file.
- By default, sweet-spot recalibration leaves the crosstalk matrix and its offset untouched. There is then no coupling whereby recalibrating the sweet spot shifts the other operating points of the qubit. *(Amended 2026-12-11, QHC-2009.)*
- `flux.z` is therefore read and written as a plain measured value; the calibration-file model (QHC-1799) stores it as such, with no offset-correction arithmetic.
- The tree can choose the offset correction instead, on the z loop: a `two_tone_vs_flux` step with `apply_to: crosstalk_offset` leaves the operating point's flux as it is and adds `0.5 − vertex` to the crosstalk flux offset of the qubit's z bus. z = 0.5 is the theoretical sweet spot: the offset puts the zero of the frequency's derivative back there, and every operating point of the qubit moves with it. The default stays `apply_to: operating_point`, the measured bias above. An operating point does not have to sit at z = 0.5; a tree may keep one slightly to a side. *(Added 2026-12-11, QHC-2009.)*

## Considered options

- **Correct the crosstalk offset** (ADR-0001's proposal): rejected. It would make every operating point of a qubit depend on the sweet-spot calibration, and it does not match how the operators work; the sweet-spot bias is not stable enough day to day to treat as a fixed nominal with an offset. *(Amended 2026-12-11, QHC-2009: now available as an option the tree chooses, on the z loop; see Let the tree choose.)*
- **Store the measured flux bias** (operators' approach): chosen. Each recalibration records the bias it measured, standing on its own.
- **Let the tree choose** *(added 2026-12-11, QHC-2009)*: chosen as an option on top of the default. `landau_zener` has to cross the anticrossing at z = 0.5. A flux drift written only into the sweet spot's flux leaves the other operating points and the ramps uncorrected, so a tree running it sets the drift on the offsets instead. Agreed with Oscar.

## Consequences

- The calibration-file model (QHC-1799) stores `flux.z` as a measured value — no absolute-vs-offset ambiguity, no offset-correction machinery.
- Two-tone vs flux (task 7) and the reset-point search (task 9) write the measured sweet-spot bias; they do not touch the crosstalk matrix. Two-tone vs flux with `apply_to: crosstalk_offset` is the one writer of the z offset; it leaves the operating point and the matrix's coefficients alone. *(Amended 2026-12-11, QHC-2009.)*
- This supersedes the sweet-spot/offset-correction point in ADR-0001, which anticipated being settled here.
