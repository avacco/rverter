#!/usr/bin/env python3
"""
Skeletal Mesh Extractor for rverter.
Extracts vertices, normals, UVs, bone weights, indices, and skeleton from
UE4 and UE5 .uasset files by following USkeletalMesh::Serialize, and writes
GLB files with skin, PBR material and the animations that share the skeleton.
"""
import struct, json, sys, os, re, io, math
from typing import Optional

sys.path.insert(0, os.path.dirname(__file__))
from uasset_parser import UAssetReader
from ue4_package import UE4Package
import ue_coords


# ============================================================================
# RefSkeleton parser
# ============================================================================

def find_refskeleton(data: bytes, names: list, start: int = 5000, end: int = None):
    """Find RefSkeleton by searching for bone_count + root FName(parent=-1).

    RefSkeleton format: bone_count(int32) then per bone:
      FName(8 bytes) + parent_index(int32) + optional FString ExportName
    Root bone always has parent=-1.
    """
    if end is None:
        end = len(data) - 100

    # Strategy 1: search for known root bone name 'root'
    root_idx = None
    for i, n in enumerate(names):
        if n == 'root':
            root_idx = i
            break

    if root_idx is not None:
        root_fname = struct.pack('<ii', root_idx, 0)
        for off in range(start, min(end, len(data) - 20), 1):
            bc = struct.unpack_from('<i', data, off)[0]
            if not 1 <= bc <= 500:
                continue
            if data[off+4:off+12] == root_fname:
                parent = struct.unpack_from('<i', data, off+12)[0]
                if parent == -1:
                    return off, bc

    # Strategy 2: search for ANY valid FName with parent=-1 as root bone.
    # Each bone has: FName(8) + parent(4) + FString ExportName(4+len)
    # The FString makes bone entries variable-length.
    for off in range(start, min(end, len(data) - 20), 1):
        bc = struct.unpack_from('<i', data, off)[0]
        if not 1 <= bc <= 500:
            continue
        # Bone[0]: FName(8) + parent(4)
        name_idx = struct.unpack_from('<i', data, off + 4)[0]
        name_num = struct.unpack_from('<i', data, off + 8)[0]
        parent = struct.unpack_from('<i', data, off + 12)[0]
        if not (0 <= name_idx < len(names) and name_num == 0 and parent == -1):
            continue
        # Skip FString ExportName after bone[0]
        slen = struct.unpack_from('<i', data, off + 16)[0]
        if slen < 0 or slen > 200:
            continue
        bone1_off = off + 16 + 4 + slen  # after FString
        if bc >= 2 and bone1_off + 12 < len(data):
            n2_idx = struct.unpack_from('<i', data, bone1_off)[0]
            n2_num = struct.unpack_from('<i', data, bone1_off + 4)[0]
            p2 = struct.unpack_from('<i', data, bone1_off + 8)[0]
            if 0 <= n2_idx < len(names) and n2_num == 0 and p2 == 0:
                return off, bc
        elif bc == 1:
            return off, bc

    return None


def read_bones(data: bytes, names: list, bone_offset: int, bone_count: int):
    """Read bone info + transforms from RefSkeleton."""
    bones = []
    p = bone_offset + 4
    for i in range(bone_count):
        ni = struct.unpack_from('<i', data, p)[0]
        ne = struct.unpack_from('<i', data, p+4)[0]
        parent = struct.unpack_from('<i', data, p+8)[0]
        p += 12
        slen = struct.unpack_from('<i', data, p)[0]
        p += 4
        if slen > 0:
            p += slen
        elif slen < 0:
            p += -slen * 2
        name = names[ni] if 0 <= ni < len(names) else f"bone_{i}"
        if ne > 0:
            name += f"_{ne-1}"
        bones.append({"name": name, "parent": parent})

    xform_count = struct.unpack_from('<i', data, p)[0]
    p += 4
    transforms = []
    if xform_count == bone_count:
        # Detect float vs double: UE4 (legacy=-7) uses float, UE5 (LWC) uses double.
        # FTransform float: Quat(16) + Trans(12) + Scale(12) = 40 bytes
        # FTransform double: Quat(32) + Trans(24) + Scale(24) = 80 bytes
        # Heuristic: valid quaternion has norm ≈ 1.0. Try float first.
        use_double = False
        if p + 16 <= len(data):
            qf = struct.unpack_from('<ffff', data, p)
            norm_f = sum(q * q for q in qf)
            if p + 32 <= len(data):
                qd = struct.unpack_from('<dddd', data, p)
                norm_d = sum(q * q for q in qd)
                # Use whichever gives a norm closer to 1.0
                use_double = abs(norm_d - 1.0) < abs(norm_f - 1.0)

        for i in range(bone_count):
            if use_double:
                qx, qy, qz, qw = struct.unpack_from('<dddd', data, p); p += 32
                tx, ty, tz = struct.unpack_from('<ddd', data, p); p += 24
                sx, sy, sz = struct.unpack_from('<ddd', data, p); p += 24
            else:
                qx, qy, qz, qw = struct.unpack_from('<ffff', data, p); p += 16
                tx, ty, tz = struct.unpack_from('<fff', data, p); p += 12
                sx, sy, sz = struct.unpack_from('<fff', data, p); p += 12
            transforms.append({
                "rotation": [qx, qy, qz, qw],
                "translation": [tx, ty, tz],
                "scale": [sx, sy, sz],
            })
    return bones, transforms, p


# ============================================================================
# FSkelMeshSection parser — follows UE5 source exactly
# ============================================================================

def read_tarray_skip(data: bytes, p: int, elem_size: int):
    """Read TArray header and skip the data. Return (count, new_pos)."""
    count = struct.unpack_from('<i', data, p)[0]
    p += 4
    if count > 0 and elem_size > 0:
        p += count * elem_size
    return count, p


def skip_tarray_of_tarray(data: bytes, p: int, inner_elem_size: int):
    """Skip TArray<TArray<T>>."""
    outer_count = struct.unpack_from('<i', data, p)[0]
    p += 4
    for _ in range(outer_count):
        inner_count = struct.unpack_from('<i', data, p)[0]
        p += 4 + inner_count * inner_elem_size
    return p


def skip_tmap_int_tarray_int(data: bytes, p: int):
    """Skip TMap<int32, TArray<int32>>."""
    count = struct.unpack_from('<i', data, p)[0]
    p += 4
    for _ in range(count):
        p += 4  # key (int32)
        arr_count = struct.unpack_from('<i', data, p)[0]
        p += 4 + arr_count * 4
    return p


def parse_section(data: bytes, p: int, is_ue5: bool = True):
    """Parse one FSkelMeshSection. Return (section_info, new_pos).

    UE4 (legacy=-7) and UE5 (legacy=-8) have different fields.
    Key differences:
      - RecomputeTangentsVertexMaskChannel: UE5 only
      - bVisibleInRayTracing: UE5 only
    """
    info = {}

    # StripFlags (2 bytes)
    strip_g, strip_c = data[p], data[p+1]
    p += 2

    # MaterialIndex (uint16)
    info['material_index'] = struct.unpack_from('<H', data, p)[0]
    p += 2

    # BaseIndex + NumTriangles (uint32 each)
    info['base_index'] = struct.unpack_from('<I', data, p)[0]; p += 4
    info['num_triangles'] = struct.unpack_from('<I', data, p)[0]; p += 4

    # bRecomputeTangent (bool → int32)
    p += 4

    # RecomputeTangentsVertexMaskChannel (uint8)
    p += 1

    # bCastShadow (bool → int32) — present in both UE4 and UE5
    p += 4

    if is_ue5:
        # bVisibleInRayTracing (bool → int32) — UE5 only
        p += 4

    # BaseVertexIndex (uint32)
    info['base_vertex_index'] = struct.unpack_from('<I', data, p)[0]; p += 4

    # SoftVertices TArray<FSoftSkinVertex> — this is where we determine stride
    sv_count = struct.unpack_from('<i', data, p)[0]
    p += 4
    info['num_vertices_in_section'] = sv_count
    info['soft_vertices_offset'] = p

    # Determine vertex stride by spatial coherence
    if sv_count > 0:
        stride = determine_stride(data, p, sv_count)
        info['stride'] = stride
        p += sv_count * stride
    else:
        info['stride'] = 0

    # Post-SoftVertices fields are version-dependent and complex.
    # Parse what we can, skip rest gracefully.
    try:
        # bUse16BitBoneIndex (bool → int32)
        p += 4
        # BoneMap TArray<uint16>
        _, p = read_tarray_skip(data, p, 2)
        # NumVertices (int32)
        info['num_vertices'] = struct.unpack_from('<i', data, p)[0]; p += 4
        # MaxBoneInfluences (int32)
        info['max_bone_influences'] = struct.unpack_from('<i', data, p)[0]; p += 4
        # ClothMappingDataLODs
        p = skip_tarray_of_tarray(data, p, 64)
        # CorrespondClothAssetIndex (int16)
        p += 2
        # ClothingData (FGuid + int32)
        p += 16 + 4
        # OverlappingVertices TMap
        p = skip_tmap_int_tarray_int(data, p)
        # bDisabled + GenerateUpToLodIndex + OriginalDataSectionIndex + ChunkedParentSectionIndex
        p += 4 * 4
    except Exception:
        # Post-section parsing failed — section data (verts/stride) is still valid
        pass

    return info, p


def determine_stride(data: bytes, start: int, count: int):
    """Determine FSoftSkinVertex stride using spatial coherence."""
    best_stride = 124  # default
    best_score = 0
    for stride in range(100, 180, 2):
        if start + stride * min(20, count) + 12 > len(data):
            break
        valid = 0
        coherent = 0
        for i in range(min(20, count)):
            vi = struct.unpack_from('<fff', data, start + i * stride)
            if all(-500 < v < 500 for v in vi):
                valid += 1
                if i > 0:
                    prev = struct.unpack_from('<fff', data, start + (i-1) * stride)
                    dist = sum((a-b)**2 for a, b in zip(vi, prev)) ** 0.5
                    if dist < 50:
                        coherent += 1
        score = valid * 10 + coherent
        if score > best_score and valid >= 15:
            best_score = score
            best_stride = stride
    return best_stride


# ============================================================================
# FSkeletalMeshLODModel parser
# ============================================================================

def parse_lod_model(data: bytes, p: int, is_ue5: bool = True):
    """Parse FSkeletalMeshLODModel following UE5 source."""
    # StripFlags (2 bytes)
    strip_g, strip_c = data[p], data[p+1]
    p += 2

    # Sections TArray<FSkelMeshSection>
    sec_count = struct.unpack_from('<i', data, p)[0]
    p += 4
    sections = []
    for i in range(sec_count):
        sec_info, p = parse_section(data, p, is_ue5=is_ue5)
        sections.append(sec_info)

    # After sections: try to parse post-section fields, fall back to searching
    indices = []
    num_vertices = 0
    total_sv = sum(s.get('num_vertices_in_section', 0) for s in sections)

    try:
        # UserSectionsData TMap (editor, UE5)
        user_count = struct.unpack_from('<i', data, p)[0]
        p += 4
        user_entry_size = 49 if is_ue5 else 45  # UE4 lacks bVisibleInRayTracing(4)
        for _ in range(user_count):
            p += user_entry_size

        # IndexBuffer TArray<int32>
        idx_count = struct.unpack_from('<i', data, p)[0]
        if 0 < idx_count <= 500000:
            p += 4
            test_idx = [struct.unpack_from('<i', data, p + i * 4)[0] for i in range(min(idx_count, 100))]
            if all(0 <= idx < total_sv for idx in test_idx):
                indices = [struct.unpack_from('<i', data, p + i * 4)[0] for i in range(idx_count)]
                p += idx_count * 4
    except Exception:
        pass

    if not indices and total_sv > 0:
        # Fallback: search for index buffer (count = NumTriangles * 3) after section vertex data
        target_idx_count = sum(s.get('num_triangles', 0) for s in sections) * 3
        # Calculate end of last section's SoftVertices data
        last_sec = sections[-1]
        sv_end = last_sec.get('soft_vertices_offset', p) + \
                 last_sec.get('num_vertices_in_section', 0) * last_sec.get('stride', 124)
        for search_off in range(max(sv_end - 200, 0), min(sv_end + 10000, len(data) - 4)):
            ct = struct.unpack_from('<i', data, search_off)[0]
            if ct == target_idx_count and search_off + 4 + ct * 4 <= len(data):
                test_indices = [struct.unpack_from('<i', data, search_off + 4 + i * 4)[0]
                                for i in range(min(ct, 100))]
                if all(0 <= idx < total_sv for idx in test_indices):
                    indices = [struct.unpack_from('<i', data, search_off + 4 + i * 4)[0]
                               for i in range(ct)]
                    break

    # Try to find total NumVertices
    if indices:
        num_vertices = max(indices) + 1 if indices else total_sv
    else:
        num_vertices = total_sv

    return {
        'sections': sections,
        'indices': indices,
        'num_vertices': num_vertices,
    }, p


def _find_soft_skin_vertices_fallback(data: bytes, search_start: int):
    """Fallback: find FSoftSkinVertex array via spatial coherence scoring.

    FSoftSkinVertex (UE4): Position(12) + TangentX(12) + TangentY(12) + TangentZ(16)
      + UVs(32) + Color(4) + BoneIndices(8) + BoneWeights(8) = 104-140 bytes.

    Strategy: scan for blocks of float triplets at fixed stride where positions
    form a spatially coherent 3D mesh (bounded bbox, adjacent vertices < 500cm).
    """
    import math

    best = None
    for stride in (124, 128, 132, 136, 140, 104, 112, 120):
        # Probe every 4 bytes for correct alignment detection
        for probe in range(search_start, len(data) - stride * 10, 4):
            positions = []
            for j in range(10):
                off = probe + j * stride
                if off + 12 > len(data):
                    break
                x, y, z = struct.unpack_from('<fff', data, off)
                if any(math.isnan(v) or math.isinf(v) or abs(v) > 50000 for v in (x, y, z)):
                    break
                positions.append((x, y, z))

            if len(positions) < 10:
                continue
            nonzero = sum(1 for x, y, z in positions if any(abs(v) > 0.5 for v in (x, y, z)))
            if nonzero < max(3, len(positions) // 4):
                continue

            xs = [p[0] for p in positions]
            ys = [p[1] for p in positions]
            zs = [p[2] for p in positions]
            bbox = (max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))
            if not all(0.5 < d < 5000 for d in bbox):
                continue

            # Found a candidate. Scan backward to find the true start.
            start = probe
            while start - stride >= search_start:
                prev = start - stride
                x, y, z = struct.unpack_from('<fff', data, prev)
                if any(math.isnan(v) or math.isinf(v) or abs(v) > 50000 for v in (x, y, z)):
                    break
                # Check bone data area (offsets 88-103): values should be small
                if prev + 104 <= len(data):
                    bone_area = data[prev + 88:prev + 104]
                    if all(b < 50 for b in bone_area):
                        start = prev
                        continue
                break

            # Count total vertices forward
            count = 0
            for j in range(200000):
                off = start + j * stride
                if off + 12 > len(data):
                    break
                x, y, z = struct.unpack_from('<fff', data, off)
                if any(math.isnan(v) or math.isinf(v) or abs(v) > 50000 for v in (x, y, z)):
                    break
                count += 1

            if count < 50:
                continue

            # Search for uint16 index buffer after vertex data
            idx_end = start + count * stride
            indices = []
            for ioff in range(idx_end, min(idx_end + 2000, len(data) - 4)):
                idx_count = struct.unpack_from('<i', data, ioff)[0]
                if idx_count < 10 or idx_count > 500000 or idx_count % 3 != 0:
                    continue
                if ioff + 4 + idx_count * 2 > len(data):
                    continue
                max_idx = 0
                idx_valid = True
                for j in range(min(100, idx_count)):
                    idx = struct.unpack_from('<H', data, ioff + 4 + j * 2)[0]
                    if idx >= count:
                        idx_valid = False
                        break
                    max_idx = max(max_idx, idx)
                if idx_valid and max_idx > count // 4:
                    indices = [struct.unpack_from('<H', data, ioff + 4 + j * 2)[0]
                               for j in range(idx_count)]
                    break

            if not best or count > best['num_vertices_in_section']:
                best = {
                    'soft_vertices_offset': start,
                    'num_vertices_in_section': count,
                    'stride': stride,
                    '_indices': indices,
                }
            # Continue searching for larger blocks

    return best


# ============================================================================
# UE4 FStaticLODModel parser (sections with merged chunks, UE ~4.13-4.19)
# ============================================================================
#
# FStaticLODModel::Serialize (editor data):
#   StripFlags(2) | TArray<FSkelMeshSection> | FMultiSizeIndexContainer | ...
# FSkelMeshSection (CombineSectionWithChunk):
#   StripFlags(2) MaterialIndex(u16) BaseIndex(u32) NumTriangles(u32)
#   TriangleSorting(u8) bDisabled(i32) CorrespondClothSectionIndex(i16)
#   bEnableClothLOD(u8) [bRecomputeTangent(i32)] [bCastShadow(i32)]
#   BaseVertexIndex(u32) [RigidVertices] SoftVertices BoneMap NumVertices
#   MaxBoneInfluences ...cloth data...
# The optional middle fields and the cloth tail change between engine
# versions, so they are located by validation rather than fixed offsets.

# FSoftSkinVertex layouts by stride. Tangents are either FPackedNormal x3
# or FVector, FVector, FVector4. Influences are uint8 bone / uint8 weight.
UE4_SOFT_VERTEX_LAYOUTS = {
    76:  {"tz": ("packed", 20), "uv": 24, "bones": 60, "weights": 68, "n": 8},
    68:  {"tz": ("packed", 20), "uv": 24, "bones": 60, "weights": 64, "n": 4},
    104: {"tz": ("vec", 36),    "uv": 52, "bones": 88, "weights": 96, "n": 8},
    96:  {"tz": ("vec", 36),    "uv": 52, "bones": 88, "weights": 92, "n": 4},
}


def _try_ue4_section(data: bytes, q: int, bone_count: int, expected_base: int):
    """Try to parse an FSkelMeshSection starting at q. Returns dict or None."""
    if q + 16 > len(data) or data[q] > 1:
        return None
    mat = struct.unpack_from('<H', data, q + 2)[0]
    base_index, ntri = struct.unpack_from('<II', data, q + 4)
    if base_index != expected_base or not 1 <= ntri <= 5_000_000 or mat > 255:
        return None
    max_bones = bone_count if bone_count > 0 else 65535
    h = q + 12
    for skip in range(4, 41):
        c_off = h + skip
        if c_off + 4 > len(data):
            break
        count = struct.unpack_from('<i', data, c_off)[0]
        if not 1 <= count <= 2_000_000:
            continue
        vstart = c_off + 4
        for stride, layout in UE4_SOFT_VERTEX_LAYOUTS.items():
            b = vstart + count * stride
            if b + 4 > len(data):
                continue
            nbm = struct.unpack_from('<i', data, b)[0]
            if not 1 <= nbm <= max_bones:
                continue
            tail = b + 4 + nbm * 2
            if tail + 8 > len(data):
                continue
            nv, mbi = struct.unpack_from('<ii', data, tail)
            if nv != count or not 1 <= mbi <= 12:
                continue
            bone_map = struct.unpack_from(f'<{nbm}H', data, b + 4)
            if max(bone_map) >= max_bones:
                continue
            return {
                "material_index": mat,
                "base_index": base_index,
                "num_triangles": ntri,
                "num_vertices": count,
                "soft_vertices_offset": vstart,
                "stride": stride,
                "layout": layout,
                "bone_map": bone_map,
                "max_bone_influences": mbi,
                "end": tail + 8,
            }
    return None


def parse_ue4_lod_model(data: bytes, p: int, bone_count: int, limit: int = None):
    """Parse LOD0 of a UE4 FSkeletalMeshResource starting at its LOD count."""
    limit = min(limit or len(data), len(data))
    if p + 10 > limit:
        return None
    nlods = struct.unpack_from('<i', data, p)[0]
    if not 1 <= nlods <= 8:
        return None
    p += 4
    if data[p] > 1:
        return None
    p += 2  # FStaticLODModel strip flags
    nsec = struct.unpack_from('<i', data, p)[0]
    p += 4
    if not 1 <= nsec <= 256:
        return None

    sections, expected = [], 0
    for s in range(nsec):
        window = 1 if s == 0 else 512  # cloth tail of the previous section varies
        sec = None
        for q in range(p, min(p + window, limit)):
            sec = _try_ue4_section(data, q, bone_count, expected)
            if sec:
                break
        if sec is None:
            return None
        sections.append(sec)
        expected += sec["num_triangles"] * 3
        p = sec["end"]

    # FMultiSizeIndexContainer: DataTypeSize(u8) + BulkSerialize(elem size, count, data)
    indices = None
    for q in range(p, min(p + 1024, limit - 9)):
        es = data[q]
        if es in (2, 4) and struct.unpack_from('<ii', data, q + 1) == (es, expected):
            if q + 9 + expected * es > limit:
                break
            indices = list(struct.unpack_from(f'<{expected}{"H" if es == 2 else "I"}', data, q + 9))
            break
    if indices is None:
        return None
    total_v = sum(s["num_vertices"] for s in sections)
    if max(indices) >= total_v:
        return None
    return {"sections": sections, "indices": indices, "num_vertices": total_v}


def _read_ue4_vertices(data: bytes, sections: list):
    """Decode FSoftSkinVertex arrays of all sections (Unreal space).

    Bone indices are remapped through each section's BoneMap to skeleton indices.
    """
    P, N, UV, J, W = [], [], [], [], []
    for s in sections:
        L, stride, bm = s["layout"], s["stride"], s["bone_map"]
        tz_kind, tz_off = L["tz"]
        n = L["n"]
        for i in range(s["num_vertices"]):
            o = s["soft_vertices_offset"] + i * stride
            P.append(struct.unpack_from('<fff', data, o))
            if tz_kind == "packed":
                N.append(tuple(b / 127.5 - 1.0 for b in data[o + tz_off:o + tz_off + 3]))
            else:
                N.append(struct.unpack_from('<fff', data, o + tz_off))
            UV.append(struct.unpack_from('<ff', data, o + L["uv"]))
            bi = data[o + L["bones"]:o + L["bones"] + n]
            bw = data[o + L["weights"]:o + L["weights"] + n]
            total = sum(bw)
            J.append(tuple(bm[x] if x < len(bm) else 0 for x in bi))
            W.append(tuple(w / total for w in bw) if total else (1.0,) + (0.0,) * (n - 1))
    return P, N, UV, J, W


# ============================================================================
# Reading (Unreal space)
# ============================================================================

def read_skeletal_mesh(uasset_path: str) -> dict:
    """Read a skeletal mesh in Unreal space.

    Returns a dict with bones, transforms, positions, normals, uvs, joints,
    weights, indices, submeshes, skeleton and materials, or {"error": ...}.
    """
    reader = UAssetReader(uasset_path)
    if not reader.parse():
        return {"error": "parse failed"}
    data = reader.data
    names = reader._names
    mesh = {"bones": [], "transforms": [], "skeleton": None, "materials": []}

    search_start, search_end = 5000, None
    pkg = UE4Package.open(data)
    if pkg is not None:
        export = pkg.find_export('SkeletalMesh')
        if export is None:
            return {"error": "not a SkeletalMesh asset"}
        search_start = export["serial_offset"]
        search_end = export["serial_offset"] + export["serial_size"]
        skel = pkg.imports_of_class('Skeleton')
        mesh["skeleton"] = skel[0] if skel else None
        mesh["materials"] = [i for i in (pkg.imports_of_class('Material') +
                                         pkg.imports_of_class('MaterialInstanceConstant'))]

    # 1. RefSkeleton
    skel = find_refskeleton(data, names, start=search_start, end=search_end)
    model_start = None
    bone_count = 0
    if skel:
        bone_offset, bone_count = skel
        bones, transforms, after_skel = read_bones(data, names, bone_offset, bone_count)
        mesh["bones"], mesh["transforms"] = bones, transforms
        # FSkeletalMeshModel starts after RefSkeleton + NameToIndexMap (TMap<FName,int32>)
        map_count = struct.unpack_from('<i', data, after_skel)[0]
        model_start = after_skel + 4 + map_count * 12 if map_count == bone_count else after_skel
    else:
        # No RefSkeleton — search for FSkeletalMeshModel directly
        for probe in range(5000, len(data) - 10, 1):
            sg, sc = data[probe], data[probe + 1]
            if sg <= 1 and sc <= 15:
                nlods = struct.unpack_from('<i', data, probe + 2)[0]
                if 1 <= nlods <= 4:
                    model_start = probe
                    break
    if model_start is None:
        return {"error": "RefSkeleton not found and no LOD model found"}

    legacy_ver = struct.unpack_from('<i', data, 4)[0]

    # 2a. UE4 FStaticLODModel
    if legacy_ver >= -7:
        lod = parse_ue4_lod_model(data, model_start, bone_count, search_end)
        if lod:
            P, N, UV, J, W = _read_ue4_vertices(data, lod["sections"])
            mesh.update(positions=P, normals=N, uvs=UV, joints=J, weights=W,
                        indices=lod["indices"], format="ue4_static_lod_model",
                        submeshes=[(s["base_index"], s["num_triangles"] * 3, s["material_index"])
                                   for s in lod["sections"]])
            return mesh

    # 2b. UE5 FSkeletalMeshLODModel (and heuristic fallbacks)
    p = model_start
    sg, sc = data[p], data[p + 1]
    if sg <= 1 and sc <= 15:
        p += 2  # consume strip flags
    nlods = struct.unpack_from('<i', data, p)[0]
    p += 4
    if not 1 <= nlods <= 8:
        return {"error": f"Invalid LOD count {nlods}"}
    is_ue5 = (legacy_ver <= -8)

    lod = None
    try:
        lod, _ = parse_lod_model(data, p, is_ue5=is_ue5)
    except Exception:
        pass
    if lod and lod.get('sections'):
        sections = lod['sections']
        indices = lod['indices']
        total_verts = lod['num_vertices']
    else:
        result = _find_soft_skin_vertices_fallback(data, max(5000, model_start - 5000))
        if result is None:
            return {"error": "LOD parse failed and no FSoftSkinVertex found"}
        sections = [result]
        indices = result.get('_indices', [])
        total_verts = result['num_vertices_in_section']
    if not sections:
        return {"error": "No sections"}

    sec0 = sections[0]
    sv_count = sec0['num_vertices_in_section']
    if indices and any(i < 0 or i >= sv_count for i in indices):
        if any(i < 0 or i >= total_verts for i in indices):
            indices = list(range(min(sv_count, total_verts) // 3 * 3))
    if not indices:
        indices = list(range(sv_count // 3 * 3))

    P, N, UV, J, W = [], [], [], [], []
    sv_offset, stride = sec0['soft_vertices_offset'], sec0['stride']
    for i in range(sv_count):
        off = sv_offset + i * stride
        P.append(struct.unpack_from('<fff', data, off))
        N.append(struct.unpack_from('<fff', data, off + 36))
        UV.append(struct.unpack_from('<ff', data, off + 52))
        bone_off = off + 88
        if bone_off + 16 <= off + stride:
            bi = struct.unpack_from('<HHHH', data, bone_off)
            wi = struct.unpack_from('<HHHH', data, bone_off + 8)
            w_sum = sum(wi)
            J.append(bi)
            W.append(tuple(w / w_sum for w in wi) if w_sum > 0 else (1.0, 0.0, 0.0, 0.0))
        else:
            J.append((0, 0, 0, 0))
            W.append((1.0, 0.0, 0.0, 0.0))
    mesh.update(positions=P, normals=N, uvs=UV, joints=J, weights=W, indices=indices,
                format="ue5_lod_model", submeshes=[(0, len(indices), 0)])
    return mesh


# ============================================================================
# Materials and animations for the glTF output
# ============================================================================

def _content_root(uasset_path: str):
    """Absolute path of the Content folder that holds uasset_path."""
    parts = os.path.abspath(uasset_path).split(os.sep)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == 'content':
            return os.sep.join(parts[:i + 1])
    return None


def _resolve_game_path(content_root: str, object_path: str):
    """/Game/Foo/Bar.Bar -> <Content>/Foo/Bar.uasset"""
    if not content_root or not object_path.startswith('/Game/'):
        return None
    pkg_path = object_path.split('.')[0][len('/Game/'):]
    f = os.path.join(content_root, *pkg_path.split('/')) + '.uasset'
    return f if os.path.exists(f) else None


_PACKED_TOKENS = re.compile(r'(Roughness|Metallic|Metalness|Specular|Occlusion|(?<![A-Za-z])AO|AO$|(?<=[a-z])AO)', re.I)


def _classify_texture(name: str):
    """Guess a texture's role from its name. Returns (role, channel_map)."""
    low = name.lower()
    tokens = [t.lower() for t in _PACKED_TOKENS.findall(name)]
    tokens = ['occlusion' if t == 'ao' else ('metallic' if t == 'metalness' else t) for t in tokens]
    if len(tokens) >= 2:
        return "packed", {t: "RGBA"[i] for i, t in enumerate(tokens[:4])}
    if any(k in low for k in ('nrm', 'normal', '_nml', '_norm')) or low.endswith('_n'):
        return "normal", None
    if any(k in low for k in ('illum', 'emiss', 'glow')):
        return "emissive", None
    if tokens == ['occlusion']:
        return "occlusion", None
    if tokens in (['roughness'], ['metallic'], ['specular']):
        return tokens[0], None
    if any(k in low for k in ('albedo', 'basecolor', 'base_color', 'diffuse', 'color')) or \
            low.endswith('_d') or low.endswith('_bc'):
        return "base_color", None
    return None, None


def _material_textures(material_path: str, content_root: str, textures_dir: str):
    """Find the PNGs a material uses, extracting any that are missing."""
    found = {}
    mfile = _resolve_game_path(content_root, material_path)
    if not mfile:
        return found
    mpkg = UE4Package.open(mfile)
    tex_paths = mpkg.imports_of_class('Texture2D') if mpkg else []
    for tpath in tex_paths:
        tname = tpath.split('.')[-1]
        role, chans = _classify_texture(tname)
        if role is None or role in found:
            continue
        png = os.path.join(textures_dir, tname + '.png') if textures_dir else None
        if png and not os.path.exists(png):
            tfile = _resolve_game_path(content_root, tpath)
            if tfile:
                try:
                    from uasset_extractor import extract_texture
                    extract_texture(tfile, png)
                except Exception:
                    pass
        if png and os.path.exists(png):
            found[role] = (png, chans)
    return found


def _build_material(name: str, tex: dict):
    """Turn classified Unreal textures into a glTF material dict.

    Needs Pillow to flip the normal map's green channel (Unreal uses the
    DirectX convention, glTF the OpenGL one) and to repack occlusion /
    roughness / metallic into glTF's R/G/B layout. Without it only the base
    colour, emissive and an unflipped normal map are used.
    """
    mat = {"name": name}
    if "base_color" in tex:
        mat["base_color"] = tex["base_color"][0]
    if "emissive" in tex:
        mat["emissive"] = tex["emissive"][0]
    try:
        from PIL import Image, ImageOps
    except ImportError:
        if "normal" in tex:
            mat["normal"] = tex["normal"][0]
        mat.update(metallic=0.0, roughness=0.8)
        return mat

    def png_bytes(img):
        bio = io.BytesIO()
        img.save(bio, format='PNG')
        return bio.getvalue()

    if "normal" in tex:
        r, g, b = Image.open(tex["normal"][0]).convert('RGB').split()
        mat["normal"] = png_bytes(Image.merge('RGB', (r, ImageOps.invert(g), b)))

    # Gather single channels: occlusion, roughness, metallic
    chan = {}
    if "packed" in tex:
        path, cmap = tex["packed"]
        img = Image.open(path).convert('RGBA')
        bands = dict(zip("RGBA", img.split()))
        for key, letter in cmap.items():
            chan[key] = bands[letter]
    for key in ("occlusion", "roughness", "metallic"):
        if key not in chan and key in tex:
            chan[key] = Image.open(tex[key][0]).convert('L')
    if "roughness" in chan or "metallic" in chan:
        size = (chan.get("roughness") or chan.get("metallic")).size
        def band(key, default):
            if key in chan:
                return chan[key].resize(size) if chan[key].size != size else chan[key]
            return Image.new('L', size, default)
        orm = Image.merge('RGB', (band("occlusion", 255), band("roughness", 255), band("metallic", 0)))
        mat["metallic_roughness"] = png_bytes(orm)
        mat["occlusion_from_mr"] = "occlusion" in chan
        mat.update(metallic=1.0, roughness=1.0)
    else:
        if "occlusion" in chan:
            mat["occlusion"] = png_bytes(chan["occlusion"])
        mat.update(metallic=0.0, roughness=0.8)
    return mat


def _fallback_base_color(name: str, textures_dir: str):
    """Old heuristic: a base-colour PNG sharing two name parts with the mesh."""
    if not textures_dir or not os.path.isdir(textures_dir):
        return None
    parts = [p for p in name.replace("SK_", "").replace("_Compiled", "").replace("_Outfit", "").split("_")
             if len(p) > 2]
    for tf in sorted(os.listdir(textures_dir)):
        if tf.endswith(".png") and any(k in tf for k in ("_BC", "_D.", "_Albedo", "_ALBEDO", "_BaseColor")):
            if sum(1 for part in parts if part in tf) >= 2:
                return os.path.join(textures_dir, tf)
    return None


def _anim_channels(anim: dict, bones: list):
    """Convert one read_animation() result into glTF channels for these bones."""
    from anim_extractor import key_times
    by_name = {b["name"]: i for i, b in enumerate(bones)}
    names = anim.get("track_names") or []
    mapping = anim.get("track_to_bone") or []
    channels = []
    for ti, tr in enumerate(anim["tracks"]):
        bone = None
        if ti < len(names):
            bone = by_name.get(names[ti])
        if bone is None and ti < len(mapping) and mapping[ti] is not None and mapping[ti] < len(bones) and not names:
            bone = mapping[ti]
        if bone is None and not names and not mapping and ti < len(bones):
            bone = ti
        if bone is None:
            continue
        if tr["pos"]:
            channels.append({"joint": bone, "path": "translation",
                             "times": key_times(anim, len(tr["pos"])),
                             "values": [ue_coords.pos(*v) for v in tr["pos"]]})
        if tr["rot"]:
            vals, prev = [], None
            for q in tr["rot"]:
                q = ue_coords.quat(*q)
                n = math.sqrt(sum(c * c for c in q)) or 1.0
                q = tuple(c / n for c in q)
                if prev is not None and sum(a * b for a, b in zip(q, prev)) < 0:
                    q = tuple(-c for c in q)  # keep the shortest path between keys
                vals.append(q)
                prev = q
            channels.append({"joint": bone, "path": "rotation",
                             "times": key_times(anim, len(tr["rot"])), "values": vals})
        if tr["scale"]:
            channels.append({"joint": bone, "path": "scale",
                             "times": key_times(anim, len(tr["scale"])),
                             "values": [ue_coords.scale(*s) for s in tr["scale"]]})
    return channels


def find_animations(content_dir: str, skeleton_path: str):
    """Paths of AnimSequence assets under content_dir that use skeleton_path."""
    out = []
    if not content_dir or not skeleton_path:
        return out
    for root, _dirs, files in os.walk(content_dir):
        for f in sorted(files):
            if not f.endswith('.uasset'):
                continue
            path = os.path.join(root, f)
            try:
                with open(path, 'rb') as fh:
                    head = fh.read(262144)
            except OSError:
                continue
            if b'AnimSequence' not in head or skeleton_path.split('.')[0].encode() not in head:
                continue
            pkg = UE4Package.open(path)
            if pkg and pkg.find_export('AnimSequence') and skeleton_path in pkg.imports_of_class('Skeleton'):
                out.append(path)
    return out


# ============================================================================
# Main extraction
# ============================================================================

def extract_skeletal_mesh(uasset_path: str, output_dir: str = None, textures_dir: str = None,
                          anim_paths: list = None):
    """Extract a skeletal mesh from .uasset to GLB (skeleton, skin, material, animations).

    textures_dir: where extracted PNGs live (default: <output_dir>/../textures).
    anim_paths:   AnimSequence .uasset files to embed; None = find them next to
                  the mesh by matching Skeleton, [] = none.
    """
    name = os.path.basename(uasset_path).replace('.uasset', '')
    info = {"name": name, "extracted": False}
    mesh = read_skeletal_mesh(uasset_path)
    bones, transforms = mesh.get("bones", []), mesh.get("transforms", [])
    info["bones"] = len(bones)
    if "error" in mesh:
        info["error"] = mesh["error"]
        return info

    has_skeleton = len(bones) > 0 and len(transforms) == len(bones)
    P, idx = mesh["positions"], mesh["indices"]
    info.update(vertices=len(P), triangles=len(idx) // 3, format=mesh["format"])

    # Convert to glTF space
    verts = [ue_coords.pos(*p) for p in P]
    normals = []
    for n in mesh["normals"]:
        n = ue_coords.vec(*n)
        ln = math.sqrt(sum(c * c for c in n)) or 1.0
        normals.append(tuple(c / ln for c in n))
    uvs = [tuple(uv) for uv in mesh["uvs"]]  # Unreal and glTF both put V=0 at the top
    gltf_transforms = [{"rotation": list(ue_coords.quat(*t["rotation"])),
                        "translation": list(ue_coords.pos(*t["translation"])),
                        "scale": list(ue_coords.scale(*t["scale"]))} for t in transforms]

    # Winding: glTF front faces are CCW. Check against the stored normals.
    agree = total = 0
    for t in range(0, len(idx) - 2, 3 * max(1, len(idx) // 3 // 2000)):
        a, b, c = idx[t], idx[t + 1], idx[t + 2]
        A, B, C = verts[a], verts[b], verts[c]
        u = [B[k] - A[k] for k in range(3)]
        v = [C[k] - A[k] for k in range(3)]
        cr = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
        nsum = [normals[a][k] + normals[b][k] + normals[c][k] for k in range(3)]
        agree += sum(cr[k] * nsum[k] for k in range(3)) > 0
        total += 1
    if total and agree < total / 2:
        idx = [i for t in range(0, len(idx), 3) for i in (idx[t], idx[t + 2], idx[t + 1])]

    if not output_dir:
        info["extracted"] = True
        return info
    os.makedirs(output_dir, exist_ok=True)
    if textures_dir is None:
        textures_dir = os.path.join(os.path.dirname(os.path.abspath(output_dir)), "textures")

    # OBJ (geometry only)
    obj = [f"# {name} — {len(verts)} verts, {len(idx)//3} tris, {len(bones)} bones"]
    obj += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
    obj += [f"vn {x:.6f} {y:.6f} {z:.6f}" for x, y, z in normals]
    obj += [f"vt {u:.6f} {1.0 - v:.6f}" for u, v in uvs]  # OBJ puts V=0 at the bottom
    obj.append(f"g {name}")
    for t in range(0, len(idx), 3):
        i0, i1, i2 = idx[t] + 1, idx[t + 1] + 1, idx[t + 2] + 1
        obj.append(f"f {i0}/{i0}/{i0} {i1}/{i1}/{i1} {i2}/{i2}/{i2}")
    obj_path = os.path.join(output_dir, f"{name}.obj")
    with open(obj_path, 'w') as f:
        f.write('\n'.join(obj))
    info["obj"] = obj_path

    # Materials
    content_root = _content_root(uasset_path)
    materials = []
    for mpath in mesh.get("materials") or []:
        tex = _material_textures(mpath, content_root, textures_dir)
        if tex:
            materials.append(_build_material(mpath.split('.')[-1], tex))
            info.setdefault("textures", []).extend(os.path.basename(v[0]) for v in tex.values())
    if not materials:
        base = _fallback_base_color(name, textures_dir)
        if base:
            materials = [{"base_color": base, "metallic": 0.0, "roughness": 0.8}]
            info["textures"] = [os.path.basename(base)]

    # Animations
    animations = []
    if has_skeleton:
        if anim_paths is None:
            anim_paths = find_animations(content_root, mesh.get("skeleton"))
        from anim_extractor import read_animation
        for ap in anim_paths:
            try:
                anim = read_animation(ap)
            except Exception:
                anim = None
            if anim:
                channels = _anim_channels(anim, bones)
                if channels:
                    animations.append({"name": anim["name"], "channels": channels})
    info["animations"] = len(animations)

    from gltf_writer import write_glb
    glb_path = os.path.join(output_dir, f"{name}.glb")
    write_glb(
        glb_path, vertices=verts, normals=normals, uvs=uvs,
        indices=idx, bones=bones, transforms=gltf_transforms,
        bone_indices=mesh["joints"] if has_skeleton else None,
        bone_weights=mesh["weights"] if has_skeleton else None,
        mesh_name=name, submeshes=mesh["submeshes"],
        materials=materials or None, animations=animations,
    )
    if os.path.exists(glb_path):
        info["glb"] = glb_path
        info["glb_size"] = os.path.getsize(glb_path)
    info["extracted"] = True
    return info


def extract_all_skeletal_meshes(content_dir: str, output_dir: str):
    """Extract all SK_ skeletal meshes."""
    os.makedirs(output_dir, exist_ok=True)
    results = {"extracted": 0, "failed": 0, "meshes": {}}
    anim_cache = {}
    for root, dirs, files in os.walk(content_dir):
        for f in files:
            if not f.endswith('.uasset') or not f.startswith('SK_') or 'PhysicsAsset' in f or f.startswith('PHYS_'):
                continue
            # Skip very small files — Skeleton-only assets, LOD refs, redirectors
            if os.path.getsize(os.path.join(root, f)) < 10000:
                continue
            path = os.path.join(root, f)
            name = f.replace('.uasset', '')
            try:
                pkg = UE4Package.open(path)
                if pkg is not None and pkg.find_export('SkeletalMesh') is None:
                    continue  # SK_-named Skeleton / PhysicsAsset
                anims = None
                if pkg is not None:
                    skel = pkg.imports_of_class('Skeleton')
                    key = skel[0] if skel else None
                    if key not in anim_cache:
                        anim_cache[key] = find_animations(_content_root(path) or content_dir, key)
                    anims = anim_cache[key]
                info = extract_skeletal_mesh(path, output_dir, anim_paths=anims)
            except Exception as e:
                info = {"name": name, "error": str(e), "extracted": False}
            if info and info.get("extracted"):
                results["extracted"] += 1
                results["meshes"][name] = info
                v = info.get("vertices", 0)
                t = info.get("triangles", 0)
                b = info.get("bones", 0)
                tex = f" +{len(info['textures'])} tex" if info.get("textures") else ""
                an = f" +{info['animations']} anims" if info.get("animations") else ""
                print(f"  OK: {name} ({v} verts, {t} tris, {b} bones){tex}{an}")
            else:
                results["failed"] += 1
                err = info.get("error", "unknown") if info else "exception"
                print(f"  FAIL: {name} ({err})")
    return results


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:", file=sys.stderr)
        print("  skeletal_mesh_extractor.py <file.uasset> [output_dir]", file=sys.stderr)
        print("  skeletal_mesh_extractor.py --batch <content_dir> <output_dir>", file=sys.stderr)
        sys.exit(1)
    if sys.argv[1] == "--batch":
        results = extract_all_skeletal_meshes(sys.argv[2], sys.argv[3])
        print(json.dumps({k: v for k, v in results.items() if k != "meshes"}, indent=2))
    else:
        out_dir = sys.argv[2] if len(sys.argv) > 2 else "/tmp/sk_extract"
        info = extract_skeletal_mesh(sys.argv[1], out_dir)
        print(json.dumps(info, indent=2, default=str))
