# Z-Anatomy brain with MRE materials

Replay a regional Z-Anatomy brain coupled to dedicated arterial and venous
trees. The tutorial follows the progression from the coarse pilot to the
27,154-tetrahedron sulcus-resolving mesh. It includes the two calibrated
systemic profiles and the paired experiment with an intact or open superior
boundary.

![Surface triangles of the sulcus-resolving brain grid](assets/z-anatomy-brain-mre/brain-grid.webp)

## Download and open the saved fields

Download the [ZIP archive](https://github.com/luca-heltai/immersx/releases/download/z-anatomy-brain-mre-v1/z-anatomy-brain-mre-v1.zip) and extract it, or run the
[downloader](https://github.com/luca-heltai/immersx/blob/master/tutorials/z_anatomy_brain_mre/download.sh) from an ImmersX checkout.

```sh
sh tutorials/z_anatomy_brain_mre/download.sh /path/to/working-directory
```

The script downloads and extracts the ZIP. Each case already includes its
parameter files and boundary CSVs. The archive also includes the mesh, network
and ParaView replays.

Use **File → Load State** in ParaView and open
`z-anatomy-brain-mre-v1/replay/normal_pressure/replay.pvsm`. When ParaView
asks for data locations, choose **Search files under specified directory**
and select the directory containing the state. The original CORAL/MRE
camera, central coronal section and displacement colour map are retained.
The `severe_hypertension` directory has the same views for the severe
profile. The states in `intact` and `open_superior` display displacement
magnitude on the tissue and pressure on the vessels. They warp both grids
at true scale using the solid displacement, sampled onto the vessels for
display. The `movies/` directory includes the original comparisons.

Each replay contains nine synchronized native states. The `solid.pvd`,
`flow.pvd` and `pressure_jump.pvd` files also open directly. The `replay.json`
alongside them lists the precise saved times and the size of the original
series. Use the same time and colour ranges when comparing the two openings.

![CORAL MRE brain and coronal section coloured by displacement magnitude](assets/z-anatomy-brain-mre/mre-section.webp)

## Replay the clipped brain and vascular network

This panel from the normotensive Virtual Human replay clips the tissue above
55% of its reference height and displays the full arterial and venous network.
Vessel colours show pressure and tissue colours show displacement magnitude.
The replay magnifies the motion of the tissue and vessels by 60×. The clipping
plane is a display setting for the normotensive case. The superior-opening
simulation is described separately below.

```{raw} html
<video controls playsinline preload="metadata" width="640"
       style="max-width: 100%; height: auto;"
       aria-label="Normotensive MRE brain with clipped tissue and the exposed vascular network">
  <source src="https://github.com/luca-heltai/immersx/releases/download/z-anatomy-brain-mre-v1/z-anatomy-brain-mre-vascular-clip.mp4" type="video/mp4">
</video>
```

[Download the MP4](https://github.com/luca-heltai/immersx/releases/download/z-anatomy-brain-mre-v1/z-anatomy-brain-mre-vascular-clip.mp4)

## From the pilot to the coupled brain

1. Reconstruct the regional anatomy from the atlas surfaces, repair and
   smooth the envelope, and preserve the anatomical labels inside the solid.
   The 223-tetrahedron pilot checked the workflow. The 27,154-tetrahedron mesh
   preserves visible sulci and is the reference grid here. The separate
   approximately 100,000-cell mesh was a growth-scale study.
2. Grow dedicated arterial and venous CCO trees for the reference mesh with
   one arterial terminal per perfused tetrahedron. The recovered archive has
   107,137 physical segments and 26,784 arterial–venous pairs. The CCO
   geometric constraint was disabled. The independent location check found
   48 venous terminals outside the perfusion mesh. The release includes the
   native network, the cell coverage grid and the reference-flow audit.
3. Read the volumetric `material_id` labels and use regional Kelvin–Voigt
   coefficients in the solid. MetricFlowX advances the one-dimensional
   vascular equations. ImmersX couples tissue motion and vessel area using
   a pressure multiplier and advances the system with IDA. The detailed runs
   used the CORAL frontend. The craniotomy pair used the coupled application
   directly with the boundary-marked version of the same volume mesh.

The regional material table in `geometry/brain-materials.json` lists all ten IDs,
shear moduli in Pa, and viscosities in Pa·s. The adopted MRE estimates come
from the male cohort at 50 Hz. The basal ganglia parameters average the
caudate, putamen and pallidum values. Cerebellum, brainstem and ventricular
CSF retain their pilot coefficients. Density (1,000 kg/m³) and first Lamé
parameter (1 MPa) are shared. Using these MRE coefficients at cardiac
frequencies is a modelling assumption. [Hiscox et al. (2020)](https://doi.org/10.1002/hbm.25192)

## Follow the systemic inputs

`driving.csv` contains `case`, `time_s`, `inflow_m3_s` and
`venous_pressure_Pa`. Inflow is signed left MCA M1 flow, rescaled by the
archived gain to set the normotensive reference mean to 1.2 mL/s. The venous
reservoir reads external jugular pressure in Pa. Each selected systemic beat
is shifted to local time zero. The MetricFlowX tutorial documents the detailed
normotensive fit and the extraction of the M1 and jugular inputs. The ZIP also
records the severe donor and the compact donor used for the craniotomy pair.
[MetricFlowX systemic circulation tutorial](https://luca-heltai.github.io/metric-flow-x/tutorials/z_anatomy_systemic.html)

| CSV profile | Systemic donor and window | M1 gain |
| --- | --- | ---: |
| `normal_pressure` | Detailed calibrated, 7.200–8.000 s, 81 samples | 0.518167 |
| `severe_hypertension` | Detailed calibrated, 10.181818–10.909091 s, 74 samples | 0.518167 |
| `compact_craniotomy` | Compact normotensive, 7.200–8.000 s, shared by both skull cases | 0.449652 |

For the two detailed cases, the M1 source is the proximal section of vessel
264 and the jugular pressure comes from vessel 5463. The compact pair reads
M1 flow from the compact downstream trace and pressure from its left external
jugular terminal (boundary 28). The release includes the corresponding donor
tables under `provenance/systemic/`. The exact windows and fingerprints are in `provenance/driving.json`.
[Virtual Human campaign](https://github.com/dealii-X/dealii-X/issues/41)

## Compare intact support and a superior opening

The boundary-marked mesh assigns ID 1 to a connected patch of 417 triangles
on the left superior convexity with a projected diameter of 60 mm. The intact
case applies Robin support to IDs 0 and 1. The open case keeps it on ID 0
and applies homogeneous Neumann traction to ID 1. The two cases use the
same archived CCO network, regional material coefficients and compact
normotensive waveform over 0.8 s. The experiment contains cardiac forcing
only.

The largest nodal vertical peak-to-peak displacement on the patch was
6.2 µm intact and 7.8 µm open. Averaging the nodal peak-to-peak values
over the patch gives 3.8 µm intact and 5.0 µm open. The comparison films
magnify displacement relative to the first saved frame by 280×. The detailed normotensive and
severe CORAL runs saved 161 and 147 states, with whole-brain maximum
displacement magnitudes of 151 and 170 µm, respectively. These maxima
measure a different quantity from the opening experiment. The detailed runs
also showed a larger volume-balance discrepancy using physical port flows
than when reconstructing the numerical flux. The release includes the
archived audit values and the original movie metadata.

![Open-superior brain with vascular pressure and tissue displacement](assets/z-anatomy-brain-mre/open-superior.webp)

## Inspect the ready-to-use solver inputs

The ZIP includes a `parameters.prm` and `parse.prm` in each case directory.
Each case also includes the solver's two-column `inflow.csv` and `venous.csv`
files. The archive root contains the source `driving.csv` table.
Run from the chosen case directory so the deck can resolve the shared mesh
and network. The parse-only deck checks parameters without integrating.

```sh
cd /path/to/working-directory/z-anatomy-brain-mre-v1/cases/normal_pressure
/path/to/metric_flow_x_elastodynamics parse.prm
```

The other prepared directories are `cases/severe_hypertension/`,
`cases/intact/`, and `cases/open_superior/`.

## Attribution

The anatomy is derived from Z-Anatomy and BodyParts3D. The meshes, replay
data and derived figures are distributed under CC BY-SA 4.0 with the upstream
attribution included in the release.
[Z-Anatomy atlas and credits](https://github.com/Z-Anatomy/Models-of-human-anatomy/blob/44ccea2c004249e4c62f160c5d2eb88eb31d5f88/License.txt) ·
[BodyParts3D](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html) ·
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
