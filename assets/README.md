# Assets

Nothing in this project is downloaded and nothing is vendored. Every asset is generated
from the parameters in `source/catheter_nav_lab/catheter_nav_lab/`, which is why this
directory contains documentation and an ignored output folder rather than files.

That is a deliberate trade. A patient-derived vascular mesh would be more realistic, but it
would bring a download step, a licence to track, a checksum to verify, and a centreline that
has to be extracted before the task can define progress or clearance. The parametric phantom
gives the centreline for free — it *is* the centreline — and it means a fresh clone can
reproduce every artefact offline.

## Layout

```
assets/
├── README.md          this file
└── generated/         everything below is git-ignored and rebuildable
    ├── aorta_shell.stl
    ├── aorta_shell/
    │   ├── aorta_shell.usd
    │   └── Props/instanceable_meshes.usd
    ├── branch_brachiocephalic.stl
    ├── branch_brachiocephalic/…
    ├── branch_left_common_carotid.stl
    ├── branch_left_common_carotid/…
    ├── branch_left_subclavian.stl
    ├── branch_left_subclavian/…
    ├── catheter_5f.urdf
    └── catheter_5f.usd
```

Each converted asset gets **its own directory**. This is not tidiness: `MeshConverter` with
`make_instanceable=True` writes the geometry to a fixed `Props/instanceable_meshes.usd`
relative to its output directory, so converting several meshes into one directory has each
conversion silently overwrite the previous one's geometry. The earlier stages keep
referencing a prim path that is no longer in the file, still load without error, and report
an empty bounding box. This project hit exactly that and now measures the resulting bounding
box in `build_phantom.py` to catch it.

## Rebuilding

```powershell
& "$env:USERPROFILE\miniconda3\shell\condabin\conda-hook.ps1"
conda activate env_isaaclab

python .\scripts\build_phantom.py  --headless --device cuda:0
python .\scripts\build_catheter.py --headless --device cuda:0
```

Add `--force` to regenerate artefacts that already exist. Both scripts do all the geometry
work before launching Isaac Sim and end with `VERDICT: PASS` or `VERDICT: FAIL`.

## Relocating the output

Set `CATHETER_NAV_ASSET_ROOT` to put the asset tree somewhere else — useful when the
repository sits on a synchronised drive and the USD stages should not be uploaded.

```powershell
$env:CATHETER_NAV_ASSET_ROOT = "D:\catheter-assets"
```

## Provenance

| Asset | Source |
|---|---|
| Aortic arch centreline and radius profile | Authored for this project from adult population dimensions reported in the cardiovascular imaging literature. Not derived from any patient, scan or dataset. |
| Supra-aortic trunk positions and calibres | Same. Standard branching configuration. |
| Catheter dimensions | 5 French diagnostic catheter geometry: 1.667 mm outer diameter, 0.038 inch lumen. Flexural modulus is an effective value for a braided nylon/Pebax shaft. |

No third-party asset is redistributed here, so there is no upstream licence to carry. The
project is MIT throughout.
