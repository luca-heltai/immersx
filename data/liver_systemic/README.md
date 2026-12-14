# Z-Anatomy systemic inputs for IRCAD liver cases

The IRCAD11 and IRCAD12 parameter templates use signed proper hepatic artery
flow from systemic vessel 94 and static cranial inferior vena cava pressure
from vessel 7298 (vertex 6810 at the hepatic confluence). The systemic model
is driven by signed MOX aortic-valve flow. The portal reservoir remains an
assumed 8 mmHg; it is not an extracted waveform.

The four CSV templates are byte-for-byte copies of `cases/<case>/inflow.csv`
and `cases/<case>/venous.csv` in the
[Z-Anatomy liver release](https://github.com/luca-heltai/immersx/releases/tag/z-anatomy-liver-v1).
They preserve SI units, native times and negative arterial flows. No scaling,
sign change, clipping, phase shift, periodic repetition or extrapolation is
applied. `normal_pressure` has 801 samples over 0–8 s;
`severe_hypertension` has 1,165 samples over 0–11.636 s. These replace the
older hepatic terminal sums and constant caval reservoir in the runnable
IRCAD templates. Historical result and plotting snapshots retain their
original inputs.

CMake removes `.in` when copying these files into `<build>/data/liver_systemic/`.
The generated `normal_pressure.prm` and `severe_hypertension.prm` select both
boundary CSVs. The common IRCAD decks include the normotensive selection.
To use hypertension, include the generated `severe_hypertension.prm` after
the case deck in a private parameter file and set the IDA interval inside
0–11.636 s. Neither boundary selection changes solver tolerances, material
reference pressures or network resistances.

`provenance.json.in` records the release archive SHA-256, native input hashes,
systemic result fingerprints and extracted port-table hashes from the release's
`provenance/driving.json`. See the
[MetricFlowX systemic tutorial](https://luca-heltai.github.io/metric-flow-x/tutorials/z_anatomy_systemic.html)
for the MOX inflow, systemic fit and downstream probes.

The source geometry derives from **Z-Anatomy — The libre 3D atlas of anatomy —
CC BY-SA 4.0**, revision `44ccea2c004249e4c62f160c5d2eb88eb31d5f88`, and
**BodyParts3D — The Database Center for Life Science — CC BY-SA 2.1 Japan**.
The release distributes the derived anatomy and solver fields under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The upstream credits are preserved in [LICENSE-Z-ANATOMY.txt](LICENSE-Z-ANATOMY.txt).
The IRCAD organ geometries retain their separate attribution and licence.
