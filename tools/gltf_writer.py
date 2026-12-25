#!/usr/bin/env python3
"""
glTF 2.0 writer for rverter — writes meshes with skeleton, materials, and textures.
Produces .glb (binary glTF) files with embedded buffers.
"""
import struct, json, os, math
from typing import Optional


def _image_bytes(src):
    """Image source -> (bytes, mime). src is a path or raw PNG/JPEG bytes."""
    if isinstance(src, (bytes, bytearray)):
        data = bytes(src)
    else:
        with open(src, 'rb') as f:
            data = f.read()
    mime = "image/jpeg" if data[:3] == b'\xff\xd8\xff' else "image/png"
    return data, mime


def write_glb(output_path: str, vertices: list, normals: list, uvs: list,
              indices: list, bones: list = None, transforms: list = None,
              bone_indices: list = None, bone_weights: list = None,
              texture_path: str = None, mesh_name: str = "mesh",
              submeshes: list = None, materials: list = None,
              animations: list = None):
    """Write a complete .glb file with optional skeleton, materials and animations.

    Args:
        vertices: list of (x,y,z) float tuples
        normals: list of (nx,ny,nz) float tuples
        uvs: list of (u,v) float tuples
        indices: list of int (triangle indices, 3 per face)
        bones: list of {"name": str, "parent": int} dicts
        transforms: list of {"rotation": [x,y,z,w], "translation": [x,y,z], "scale": [x,y,z]}
        bone_indices: per-vertex tuples of up to 8 joint indices
        bone_weights: per-vertex tuples of matching float weights
        texture_path: path to a base-colour PNG/JPG (shorthand for a one-material list)
        mesh_name: name for the mesh node
        submeshes: list of (first_index, index_count, material_index); one primitive each
        materials: list of dicts with optional keys name, base_color, normal,
            metallic_roughness, occlusion, emissive (path or PNG/JPEG bytes),
            occlusion_from_mr (bool: occlusion lives in the R channel of
            metallic_roughness), roughness, metallic, double_sided
        animations: list of {"name": str, "channels": [{"joint": bone index,
            "path": "translation"|"rotation"|"scale", "times": [...], "values": [...]}]}
    """
    nverts = len(vertices)
    nidx = len(indices)
    has_skeleton = bones is not None and len(bones) > 0
    has_skin = has_skeleton and bone_indices is not None
    if materials is None and texture_path is not None and os.path.exists(texture_path):
        materials = [{"base_color": texture_path, "roughness": 0.8, "metallic": 0.0,
                      "double_sided": True}]
    if not submeshes:
        submeshes = [(0, nidx, 0)]

    # Build binary buffer
    buf = bytearray()

    # Accessors track: (bufferView_index, componentType, count, type, min, max)
    buffer_views = []
    accessors = []

    def add_buffer_view(data: bytes, target: int = None):
        """Add a buffer view, return its index."""
        # Align to 4 bytes
        while len(buf) % 4 != 0:
            buf.append(0)
        offset = len(buf)
        buf.extend(data)
        bv = {"buffer": 0, "byteOffset": offset, "byteLength": len(data)}
        if target:
            bv["target"] = target
        idx = len(buffer_views)
        buffer_views.append(bv)
        return idx

    def add_accessor(bv_idx, comp_type, count, acc_type, mins=None, maxs=None):
        """Add an accessor, return its index."""
        acc = {
            "bufferView": bv_idx,
            "componentType": comp_type,
            "count": count,
            "type": acc_type,
        }
        if mins is not None:
            acc["min"] = mins
        if maxs is not None:
            acc["max"] = maxs
        idx = len(accessors)
        accessors.append(acc)
        return idx

    # --- Indices (one accessor per submesh, sharing one buffer view) ---
    use_u32 = max(indices) >= 65535
    if use_u32:
        idx_data = struct.pack(f'<{nidx}I', *indices)
        idx_comp, idx_size = 5125, 4  # UNSIGNED_INT
    else:
        idx_data = struct.pack(f'<{nidx}H', *indices)
        idx_comp, idx_size = 5123, 2  # UNSIGNED_SHORT
    idx_bv = add_buffer_view(idx_data, target=34963)
    idx_accs = []
    for first, count, _mat in submeshes:
        part = indices[first:first + count]
        acc = add_accessor(idx_bv, idx_comp, count, "SCALAR",
                           mins=[min(part)], maxs=[max(part)])
        if first:
            accessors[acc]["byteOffset"] = first * idx_size
        idx_accs.append(acc)

    # --- Positions ---
    pos_data = b''.join(struct.pack('<fff', *v) for v in vertices)
    xs = [v[0] for v in vertices]
    ys = [v[1] for v in vertices]
    zs = [v[2] for v in vertices]
    pos_bv = add_buffer_view(pos_data, target=34962)
    pos_acc = add_accessor(pos_bv, 5126, nverts, "VEC3",
                           mins=[min(xs), min(ys), min(zs)],
                           maxs=[max(xs), max(ys), max(zs)])

    # --- Normals ---
    norm_acc = None
    if normals and len(normals) == nverts:
        norm_data = b''.join(struct.pack('<fff', *n) for n in normals)
        norm_bv = add_buffer_view(norm_data, target=34962)
        norm_acc = add_accessor(norm_bv, 5126, nverts, "VEC3")

    # --- UVs ---
    uv_acc = None
    if uvs and len(uvs) == nverts:
        uv_data = b''.join(struct.pack('<ff', *t) for t in uvs)
        uv_bv = add_buffer_view(uv_data, target=34962)
        uv_acc = add_accessor(uv_bv, 5126, nverts, "VEC2")

    # --- Skin weights: JOINTS_0/WEIGHTS_0, plus JOINTS_1/WEIGHTS_1 past 4 influences ---
    joint_sets = []  # [(joints_acc, weights_acc), ...]
    if has_skin and len(bone_indices) == nverts:
        width = max(len(bi) for bi in bone_indices)
        width = 4 if width <= 4 else 8
        for set_i in range(width // 4):
            lo = set_i * 4
            j_data = bytearray()
            w_data = bytearray()
            for bi, bw in zip(bone_indices, bone_weights):
                js = (list(bi[lo:lo + 4]) + [0, 0, 0, 0])[:4]
                ws = (list(bw[lo:lo + 4]) + [0.0, 0.0, 0.0, 0.0])[:4]
                js = [j if w > 0 else 0 for j, w in zip(js, ws)]
                j_data += struct.pack('<4H', *js)
                w_data += struct.pack('<4f', *ws)
            j_acc = add_accessor(add_buffer_view(bytes(j_data), target=34962), 5123, nverts, "VEC4")
            w_acc = add_accessor(add_buffer_view(bytes(w_data), target=34962), 5126, nverts, "VEC4")
            joint_sets.append((j_acc, w_acc))

    # --- Inverse bind matrices (for skeleton) ---
    ibm_acc = None
    if has_skeleton and transforms:
        # Compute inverse bind matrices from bone transforms
        ibms = compute_inverse_bind_matrices(bones, transforms)
        ibm_data = b''.join(struct.pack('<16f', *m) for m in ibms)
        ibm_bv = add_buffer_view(ibm_data)
        ibm_acc = add_accessor(ibm_bv, 5126, len(bones), "MAT4")

    # --- Images / textures ---
    images, textures = [], []

    def add_texture(src):
        data, mime = _image_bytes(src)
        bv = add_buffer_view(data)
        images.append({"bufferView": bv, "mimeType": mime})
        textures.append({"source": len(images) - 1})
        return len(textures) - 1

    gltf_materials = []
    for m in materials or []:
        pbr = {"metallicFactor": m.get("metallic", 1.0 if m.get("metallic_roughness") else 0.0),
               "roughnessFactor": m.get("roughness", 1.0 if m.get("metallic_roughness") else 0.8)}
        mat = {"pbrMetallicRoughness": pbr}
        if m.get("name"):
            mat["name"] = m["name"]
        if m.get("base_color"):
            pbr["baseColorTexture"] = {"index": add_texture(m["base_color"])}
        if m.get("metallic_roughness"):
            mr_tex = add_texture(m["metallic_roughness"])
            pbr["metallicRoughnessTexture"] = {"index": mr_tex}
            if m.get("occlusion_from_mr"):
                mat["occlusionTexture"] = {"index": mr_tex}
        if m.get("normal"):
            mat["normalTexture"] = {"index": add_texture(m["normal"])}
        if m.get("occlusion") and "occlusionTexture" not in mat:
            mat["occlusionTexture"] = {"index": add_texture(m["occlusion"])}
        if m.get("emissive"):
            mat["emissiveTexture"] = {"index": add_texture(m["emissive"])}
            mat["emissiveFactor"] = m.get("emissive_factor", [1.0, 1.0, 1.0])
        if m.get("double_sided"):
            mat["doubleSided"] = True
        gltf_materials.append(mat)

    # Build glTF JSON
    gltf = {
        "asset": {"version": "2.0", "generator": "rverter"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [],
        "meshes": [],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(buf)}],
    }

    # --- Mesh primitives ---
    attributes = {"POSITION": pos_acc}
    if norm_acc is not None:
        attributes["NORMAL"] = norm_acc
    if uv_acc is not None:
        attributes["TEXCOORD_0"] = uv_acc
    for set_i, (j_acc, w_acc) in enumerate(joint_sets):
        attributes[f"JOINTS_{set_i}"] = j_acc
        attributes[f"WEIGHTS_{set_i}"] = w_acc

    if images:
        gltf["images"] = images
        gltf["textures"] = textures
    if gltf_materials:
        gltf["materials"] = gltf_materials

    primitives = []
    for (first, count, mat_i), acc in zip(submeshes, idx_accs):
        prim = {"attributes": attributes, "indices": acc}
        if gltf_materials:
            prim["material"] = min(max(mat_i, 0), len(gltf_materials) - 1)
        primitives.append(prim)

    gltf["meshes"].append({"name": mesh_name, "primitives": primitives})

    # --- Nodes ---
    if has_skeleton:
        # Node 0: mesh node (with skin reference)
        mesh_node = {"name": mesh_name, "mesh": 0}
        if has_skin:
            mesh_node["skin"] = 0
        gltf["nodes"].append(mesh_node)

        # Bone nodes: node 1..N
        root_bones = []
        bone_node_start = 1
        for i, bone in enumerate(bones):
            node = {"name": bone["name"]}
            if transforms and i < len(transforms):
                t = transforms[i]
                if t.get("translation"):
                    node["translation"] = t["translation"]
                if t.get("rotation"):
                    node["rotation"] = t["rotation"]
                if t.get("scale") and t["scale"] != [1, 1, 1]:
                    node["scale"] = t["scale"]
            # Children
            children = [bone_node_start + j for j, b in enumerate(bones) if b["parent"] == i]
            if children:
                node["children"] = children
            gltf["nodes"].append(node)
            if bone["parent"] == -1:
                root_bones.append(bone_node_start + i)

        # Scene root includes mesh + skeleton roots
        gltf["scenes"][0]["nodes"] = [0] + root_bones

        # Skin
        if has_skin and ibm_acc is not None:
            gltf["skins"] = [{
                "inverseBindMatrices": ibm_acc,
                "joints": list(range(bone_node_start, bone_node_start + len(bones))),
                "skeleton": root_bones[0] if root_bones else bone_node_start,
            }]

        # Animations (node TRS channels on bone nodes)
        time_accs = {}
        gltf_anims = []
        for anim in animations or []:
            samplers, channels = [], []
            for ch in anim["channels"]:
                times = [float(t) for t in ch["times"]]
                key = tuple(times)
                if key not in time_accs:
                    bv = add_buffer_view(struct.pack(f'<{len(times)}f', *times))
                    time_accs[key] = add_accessor(bv, 5126, len(times), "SCALAR",
                                                  mins=[min(times)], maxs=[max(times)])
                width = 4 if ch["path"] == "rotation" else 3
                flat = [float(c) for v in ch["values"] for c in v]
                bv = add_buffer_view(struct.pack(f'<{len(flat)}f', *flat))
                out_acc = add_accessor(bv, 5126, len(ch["values"]), "VEC4" if width == 4 else "VEC3")
                samplers.append({"input": time_accs[key], "output": out_acc, "interpolation": "LINEAR"})
                channels.append({"sampler": len(samplers) - 1,
                                 "target": {"node": bone_node_start + ch["joint"], "path": ch["path"]}})
            if channels:
                gltf_anims.append({"name": anim["name"], "samplers": samplers, "channels": channels})
        if gltf_anims:
            gltf["animations"] = gltf_anims
    else:
        gltf["nodes"].append({"name": mesh_name, "mesh": 0})

    gltf["buffers"] = [{"byteLength": len(buf)}]

    # --- Write GLB ---
    json_str = json.dumps(gltf, separators=(',', ':'))
    # Pad JSON to 4-byte alignment
    while len(json_str) % 4 != 0:
        json_str += ' '
    json_bytes = json_str.encode('utf-8')

    # Pad buffer to 4-byte alignment
    while len(buf) % 4 != 0:
        buf.append(0)

    # GLB header: magic(4) + version(4) + length(4)
    # JSON chunk: length(4) + type(4) + data
    # BIN chunk: length(4) + type(4) + data
    json_chunk_len = len(json_bytes)
    bin_chunk_len = len(buf)
    total_len = 12 + 8 + json_chunk_len + 8 + bin_chunk_len

    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    with open(output_path, 'wb') as f:
        # Header
        f.write(struct.pack('<III', 0x46546C67, 2, total_len))  # glTF magic, version 2
        # JSON chunk
        f.write(struct.pack('<II', json_chunk_len, 0x4E4F534A))  # JSON type
        f.write(json_bytes)
        # BIN chunk
        f.write(struct.pack('<II', bin_chunk_len, 0x004E4942))  # BIN type
        f.write(buf)


def compute_inverse_bind_matrices(bones, transforms):
    """Compute inverse bind matrices from bone local transforms."""
    # Build world transforms by chaining parent → child
    world_matrices = []
    for i, bone in enumerate(bones):
        t = transforms[i] if i < len(transforms) else {"rotation": [0,0,0,1], "translation": [0,0,0], "scale": [1,1,1]}
        local = transform_to_matrix(t)
        if bone["parent"] >= 0 and bone["parent"] < len(world_matrices):
            world = mat4_multiply(world_matrices[bone["parent"]], local)
        else:
            world = local
        world_matrices.append(world)

    # Inverse bind matrix = inverse of world transform
    return [mat4_inverse(m) for m in world_matrices]


def transform_to_matrix(t):
    """Convert {rotation, translation, scale} to 4x4 column-major matrix."""
    qx, qy, qz, qw = t.get("rotation", [0, 0, 0, 1])
    tx, ty, tz = t.get("translation", [0, 0, 0])
    sx, sy, sz = t.get("scale", [1, 1, 1])

    # Quaternion to rotation matrix
    xx, yy, zz = qx*qx, qy*qy, qz*qz
    xy, xz, yz = qx*qy, qx*qz, qy*qz
    wx, wy, wz = qw*qx, qw*qy, qw*qz

    # Column-major 4x4
    return [
        sx*(1-2*(yy+zz)), sx*2*(xy+wz),     sx*2*(xz-wy),     0,
        sy*2*(xy-wz),     sy*(1-2*(xx+zz)), sy*2*(yz+wx),     0,
        sz*2*(xz+wy),     sz*2*(yz-wx),     sz*(1-2*(xx+yy)), 0,
        tx,                ty,                tz,                1,
    ]


def mat4_multiply(a, b):
    """Multiply two 4x4 column-major matrices."""
    r = [0.0] * 16
    for col in range(4):
        for row in range(4):
            s = 0.0
            for k in range(4):
                s += a[k*4+row] * b[col*4+k]
            r[col*4+row] = s
    return r


def mat4_inverse(m):
    """Invert a 4x4 column-major matrix."""
    # Cofactor expansion
    inv = [0.0] * 16
    inv[0] = m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10]
    inv[4] = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10]
    inv[8] = m[4]*m[9]*m[15] - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9]
    inv[12] = -m[4]*m[9]*m[14] + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9]
    inv[1] = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10]
    inv[5] = m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10]
    inv[9] = -m[0]*m[9]*m[15] + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9]
    inv[13] = m[0]*m[9]*m[14] - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9]
    inv[2] = m[1]*m[6]*m[15] - m[1]*m[7]*m[14] - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7] - m[13]*m[3]*m[6]
    inv[6] = -m[0]*m[6]*m[15] + m[0]*m[7]*m[14] + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7] + m[12]*m[3]*m[6]
    inv[10] = m[0]*m[5]*m[15] - m[0]*m[7]*m[13] - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7] - m[12]*m[3]*m[5]
    inv[14] = -m[0]*m[5]*m[14] + m[0]*m[6]*m[13] + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6] + m[12]*m[2]*m[5]
    inv[3] = -m[1]*m[6]*m[11] + m[1]*m[7]*m[10] + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7] + m[9]*m[3]*m[6]
    inv[7] = m[0]*m[6]*m[11] - m[0]*m[7]*m[10] - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7] - m[8]*m[3]*m[6]
    inv[11] = -m[0]*m[5]*m[11] + m[0]*m[7]*m[9] + m[4]*m[1]*m[11] - m[4]*m[3]*m[9] - m[8]*m[1]*m[7] + m[8]*m[3]*m[5]
    inv[15] = m[0]*m[5]*m[10] - m[0]*m[6]*m[9] - m[4]*m[1]*m[10] + m[4]*m[2]*m[9] + m[8]*m[1]*m[6] - m[8]*m[2]*m[5]

    det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12]
    if abs(det) < 1e-10:
        return [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]  # identity fallback

    det = 1.0 / det
    return [v * det for v in inv]


if __name__ == "__main__":
    # Quick test
    verts = [(0,0,0), (1,0,0), (0,1,0)]
    norms = [(0,0,1), (0,0,1), (0,0,1)]
    uvs = [(0,0), (1,0), (0,1)]
    indices = [0, 1, 2]
    write_glb("/tmp/test_gltf.glb", verts, norms, uvs, indices, mesh_name="triangle")
    print(f"Wrote /tmp/test_gltf.glb ({os.path.getsize('/tmp/test_gltf.glb')} bytes)")
