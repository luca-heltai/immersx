# Z-Anatomy liver perfusion

Replay the ImmersX–MetricFlowX simulation of a Z-Anatomy liver perfused by a
hepatic artery, a portal vein, and a hepatic venous tree. The calibrated
systemic circulation supplies arterial flow and caval pressure for the
normotensive and severe hypertensive profiles. Both profiles use the same
tissue mesh and vascular network.

![Triangular surface of the tetrahedral liver grid](images/liver-grid.webp)

## Download and open the saved fields

Download the archive and checksum from the [liver asset release](https://github.com/luca-heltai/immersx/releases/tag/z-anatomy-liver-v1).
From the download directory, run:

```sh
shasum -a 256 -c z-anatomy-liver-v1.sha256
zstd -dc z-anatomy-liver-v1.tar.zst | tar -xf -
```

In ParaView, use **File → Load State** to open
`z-anatomy-liver-v1/replay/normal_pressure/replay.pvsm`. When ParaView asks for
data locations, choose **Search files under specified directory** and select
the directory containing the state. Apply the same steps to
`replay/severe_hypertension/replay.pvsm`. The organ views, vessel tubes and
slice come from the campaign's ParaView states. The three PVD collections in
each case also open directly. They contain tissue displacement, vascular
flow and pressure, and vessel-wall pressure jump. Each profile includes
11 native states, sampled at startup, mid-run, and across the last recorded
cardiac cycle. See `replay.json` for their exact times.

![Hepatic vessel pressure in the saved normotensive case](images/liver-pressure.webp)

## Follow the systemic inputs

The systemic runs use the detailed Z-Anatomy arterial–venous network and the
signed aortic-valve flow from the respective MOX cardiac solution. The organ
reads the following columns in [driving.csv](https://github.com/luca-heltai/immersx/blob/master/tutorials/z_anatomy_liver/driving.csv).

| Column | Meaning |
| --- | --- |
| `case` | `normal_pressure` or `severe_hypertension` |
| `time_s` | Time in seconds on the systemic clock, beginning at zero |
| `inflow_m3_s` | Signed physical flow $Q=Au$ at the proper hepatic artery, detailed vessel 94 |
| `venous_pressure_Pa` | Static pressure in the cranial IVC at the hepatic confluence, detailed vessel 7298, vertex 6810 |

The 801 normotensive points cover 0–8 s. The 1,165 severe points cover
0–11.636 s. The CSV retains the native systemic samples and the sign of the
arterial flow. Compare it to the unmodified port traces in the release's
`provenance/systemic/` directory. [Trace and solver fingerprints](https://github.com/luca-heltai/immersx/blob/master/tutorials/z_anatomy_liver/provenance.json) ·
[Virtual Human campaign](https://github.com/dealii-X/dealii-X/issues/41)

The portal reservoir is prescribed at 8 mmHg (1066.576 Pa). The tissue uses a
Robin coefficient of 30,000 Pa/m and a separate downward dome traction. The
traction is a spatially localized, contact-clipped harmonic fit to MOX
subcardiac motion. Its continuous expression stays in each parameter deck.
The accompanying `heart-traction-driver.json` records the fit and its geometry.
The systemic-to-organ driving table covers the haemodynamic boundary data.

## Read the mesh, model and results

The release includes the smoothed and remeshed atlas geometry, the
12,786-tetrahedron tissue mesh and the native CCO archive. CCO assigns one
arterial terminal per tetrahedron and pairs it with portal and hepatic
venous terminals at the same perfusion territory. The archived network has
76,718 physical segments and 12,786 three-way beds. The flow grid has
76,805 cells after discretization. The growth run allowed geometrical
crossings. The coverage audit flagged one venous terminal outside the tissue.

ImmersX couples a Kelvin–Voigt tissue to the native one-dimensional
MetricFlowX flow equations and the vessel-wall pressure multiplier. IDA
advances the coupled system. The normotensive trajectory used DG0 and
HLL–HDG. The severe trajectory used a Lax–Friedrichs flux with a conservative
numerical area-flux balance at junctions. Its MetricFlowX patch and source
fingerprints are included for provenance.

The original normotensive trajectory saved 1,602 states through 8.000 s and
the severe trajectory saved 2,329 through 11.636 s. Both had positive
deformation determinants at every audited tissue output. In the last
normotensive cycle, the absolute physical-port and numerical balance
residuals were 2.40% and 0.227% of integrated arterial-plus-portal inflow.
The severe output ends 0.364 ms before the nominal end of cycle 16. In its
last recorded window the corresponding residuals were 35.89% and 0.0393%.
The physical ports and the numerical flux therefore give substantially
different volume-balance diagnostics for the severe case. The archived
audit contains the signed values and precise integration windows.
[Liver campaign and audit links](https://github.com/luca-heltai/immersx/issues/540)

## Prepare the solver inputs

From an ImmersX checkout, select one profile and prepare an external working
directory. Replace the asset and output paths with your own.

```sh
python3 tutorials/z_anatomy_liver/prepare_case.py normal_pressure \
  --assets /path/to/z-anatomy-liver-v1 --output /path/to/liver-normal
```

The script verifies the two extracted histories against the exact archived
inputs. It writes the two-column tables required by the existing inflow
and venous-reservoir readers, the relocated `parameters.prm`, and a
`parse.prm` with parse-only mode enabled. Both tables come from the single
`driving.csv`. Substituting `severe_hypertension` selects the archived severe
deck. Parameter parsing checks the deck without loading the mesh.
Reproducing the severe trajectory also requires the recorded conservative
MetricFlowX implementation. The replay above uses saved results.

## Attribution

The anatomy is derived from Z-Anatomy and BodyParts3D. The meshes, replay
data and derived figures are distributed under CC BY-SA 4.0 with the upstream
attribution included in the release.
[Z-Anatomy atlas and credits](https://github.com/Z-Anatomy/Models-of-human-anatomy/blob/44ccea2c004249e4c62f160c5d2eb88eb31d5f88/License.txt) ·
[BodyParts3D](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html) ·
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
