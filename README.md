# rverter

Extract and convert Unity & Unreal Engine assets to engine-agnostic formats.

**Drop a `.unitypackage` or Unreal project folder — get GLB meshes, PNG textures, GLSL shaders, and structured material data.**

![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue)
![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-green)
![Platforms](https://img.shields.io/badge/platforms-macOS%20%7C%20Windows%20%7C%20Linux-lightgrey)

## What it does

rverter reads licensed asset packs from both engines and produces identical output formats, making cross-engine asset comparison and migration possible.

| Asset Type | Unity Input | Unreal Input | Output |
|---|---|---|---|
| **Meshes** | .fbx | .uasset (SM\_/SK\_) | .glb (glTF 2.0) |
| **Textures** | .png/.tga | .uasset (T\_) | .png |
| **Materials** | .mat (YAML) | .uasset (M\_/MI\_) | .json + .glsl |
| **Shaders** | .shadergraph | Material Graph | .glsl (fragment) |
| **Skeletons** | embedded in .fbx | .uasset (SK\_) | .glb with joints |
| **Animations** | embedded in .fbx | .uasset (AnimSeq) | .anim.json |

### Extraction Rates (tested on POLYGON_BattleRoyale)

| | Unity | Unreal |
|---|---|---|
| Meshes | 802/802 (100%) | 412/412 (100%) |
| Textures | 115/115 (100%) | 67/67 (100%) |
| Materials | 84/84 (100%) | 31/31 (100%) |
| Shaders | 23/23 (100%) | included in materials |
| Skeletal Meshes | in FBX | 75/75 (100%) |

## Installation

### Requirements

- Python 3.10 or newer
- Optional: [assimp](https://github.com/assimp/assimp) for OBJ-to-GLB conversion of static meshes

### Quick Start

```bash
git clone https://github.com/user/rverter.git
cd rverter

# CLI usage
python3 rverter_cli.py /path/to/MyAssets.unitypackage
python3 rverter_cli.py /path/to/MyUnrealProject/

# GUI usage (requires PySide6)
pip install PySide6
python3 rverter_gui.py
```

### Install as package

```bash
pip install -e .            # CLI only
pip install -e ".[gui]"     # CLI + Qt GUI
```

## Usage

### CLI

```bash
# Extract Unity package
rverter /path/to/POLYGON_Fantasy.unitypackage

# Extract Unreal project
rverter /path/to/POLYGON_Fantasy_UE5/ -o ./output

# JSON output for scripting
rverter /path/to/assets.zip --json --quiet
```

### GUI (Drag & Drop)

```bash
rverter-gui
```

Drop `.unitypackage` files, Unreal project folders, or ZIP archives onto the window. Progress is shown per job, output folders open automatically.

### Python API

```python
from rverter_app.core.engine import extract

results = extract(
    "/path/to/MyAssets.unitypackage",
    "/path/to/output",
    progress=lambda pct, msg: print(f"{pct:.0%} {msg}")
)
print(results)  # {"textures": 115, "meshes": 804, ...}
```

## Architecture

```
rverter/
  rverter_cli.py              # CLI entry point
  rverter_gui.py              # Qt GUI entry point
  rverter_app/
    core/engine.py             # Extraction orchestrator
    gui/main_window.py         # PySide6 drag & drop UI
  tools/
    uasset_parser.py           # UE4/UE5 .uasset header parser
    uasset_extractor.py        # Texture + static mesh extraction
    skeletal_mesh_extractor.py # Skeletal mesh + bone extraction
    gltf_writer.py             # Pure Python glTF 2.0 binary writer
    anim_extractor.py          # Animation track extraction
    ue_material_to_glsl.py     # UE material graph -> GLSL
    unity_shadergraph_to_glsl.py  # Unity ShaderGraph -> GLSL
    unity_material_converter.py   # Unity .mat -> common JSON
    libooz.dylib / .so / .dll  # Open-source Oodle decompressor
  Sources/rverter/             # macOS-native SwiftUI app (bonus)
```

## How it works

### Unreal Engine Assets

1. **Header Parsing** — Reads FPackageFileSummary, name table, import/export tables from .uasset binary format. Supports both UE4 (legacy_ver=-7) and UE5 (legacy_ver=-8).

2. **Texture Extraction** — Decompresses pixel data from FByteBulkData using zlib (UE4) or Oodle/Kraken (UE5) compression. Outputs source PNG.

3. **Static Meshes** — Parses FMeshDescription with vertex positions, normals, UVs, and triangle indices. Handles both UE4 (20-byte attribute headers) and UE5 (28-byte) layouts. Outputs OBJ + GLB.

4. **Skeletal Meshes** — Follows USkeletalMesh::Serialize exactly: RefSkeleton (bones + transforms), FSkelMeshSection (vertex data), FSoftSkinVertex (positions + bone weights). Supports float (UE4) and double (UE5/LWC) transforms. Outputs GLB with skeleton.

5. **Materials** — Extracts material expression graphs and converts to GLSL fragment shaders with PBR parameters (BaseColor, Normal, Metallic, Roughness, Emission).

### Unity Assets

1. **.unitypackage** — Extracts tar.gz archive, reconstructs file paths from GUID directories, maps asset references.

2. **ShaderGraph** — Parses multi-document JSON, extracts PBR properties and node connections, generates GLSL fragment shaders.

3. **Materials** — Parses .mat YAML files, maps Unity property names (_MainTex, _Metallic, _Glossiness) to common PBR slots.

4. **Meshes** — Native FBX files are extracted directly (no conversion needed, compatible with all 3D tools).

## Oodle Decompression

UE5 textures use Oodle/Kraken compression. rverter includes an open-source decompressor based on [powzix/ooz](https://github.com/powzix/ooz) (GPL-3.0).

To build for your platform:
```bash
cd tools/ooz_build && ./build.sh
```

This produces `libooz.dylib` (macOS), `libooz.so` (Linux), or `ooz.dll` (Windows).

If you have an Unreal Engine installation, rverter can also use Epic's proprietary Oodle library. Set `OODLE_LIB=/path/to/liboo2core.dylib` to specify a custom path.

**Note:** UE4 assets use zlib compression (pure Python, no Oodle needed).

## Supported Formats

### Input
- Unity `.unitypackage` (any Unity version)
- Unreal Engine project folders (UE4.20+ / UE5.x)
- ZIP archives containing either of the above

### Output
- **glTF 2.0 Binary (.glb)** — meshes with normals, UVs, skeleton, bone weights
- **PNG** — textures (source resolution)
- **OBJ** — mesh geometry (fallback)
- **GLSL** — fragment shaders with PBR parameters
- **JSON** — structured material/animation data

## Legal

This tool reads asset files that **you** have licensed. rverter does not circumvent DRM, does not modify game executables, and does not enable piracy.

- You are responsible for complying with the license terms of your assets
- Synty, Epic, Unity asset licenses typically allow use in your own projects
- rverter converts between formats — it does not create or distribute assets

## Changes in this fork

Fork of [SandraK82/rverter](https://github.com/SandraK82/rverter). Modified files are listed in the git history; summary:

- **UE4 skeletal meshes** (`tools/skeletal_mesh_extractor.py`, new `tools/ue4_package.py`): reads the UE4 `FStaticLODModel` layout (sections with merged chunks, ~UE 4.13–4.19), which also covers old UE4 assets inside UE5 projects that were never resaved. Bone indices are remapped through each section's BoneMap; up to 8 influences per vertex.
- **Coordinate conversion** (new `tools/ue_coords.py`): Unreal (left-handed, Z-up, cm) → glTF (right-handed, Y-up, m) is now a reflection `(x, z, y)`, so models are no longer mirrored, and positions are scaled to metres. No V flip on UVs (Unreal and glTF share the top-left origin).
- **GLB output** (`tools/gltf_writer.py`): `JOINTS_1`/`WEIGHTS_1`, multiple primitives, full PBR materials (base colour, normal, ORM, emissive) and embedded animations. Materials are built from the textures the mesh's material imports; with Pillow installed the normal map's green channel is flipped (DirectX → OpenGL) and occlusion/roughness/metallic are repacked for glTF.
- **Animations** (`tools/anim_extractor.py`): tracks are read from the AnimSequence export and mapped to bones by `AnimationTrackNames` / `TrackToSkeletonMapTable`; key times follow `SequenceLength / (NumFrames - 1)`. Animations sharing a Skeleton are embedded in the mesh's GLB.
- **Textures** (`tools/uasset_extractor.py`): UE4 `TSF_BGRA8` source PNGs had R and B swapped; they are fixed without decoding the image.

Tested on a UE4.16-era creature pack (19/19 skeletal meshes) and checked against an editor FBX export in Blender 5.3. The UE5 skeletal-mesh path keeps its original parsing but now uses the new coordinate conversion; it has not been re-tested.

## License

GPL-3.0 — see [LICENSE](LICENSE)

Includes open-source Oodle decompressor from [powzix/ooz](https://github.com/powzix/ooz) (GPL-3.0).
