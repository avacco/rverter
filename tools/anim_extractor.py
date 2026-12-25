#!/usr/bin/env python3
"""
Animation Extractor for rverter.
Reads FRawAnimSequenceTrack data (RawAnimationData) from AnimSequence .uasset files.
Each track = 1 bone with Position + Rotation + Scale keyframes, in bone-local space.

For UE4 packages the AnimSequence export is located through the export table, and
its tagged properties give the track -> bone mapping (AnimationTrackNames /
TrackToSkeletonMapTable), NumFrames and SequenceLength. Other packages fall back
to scanning the whole file for the track pattern.
"""
import struct, json, sys, os
from typing import Optional

sys.path.insert(0, os.path.dirname(__file__))
import ue_coords
from ue4_package import UE4Package


def _scan_raw_tracks(data: bytes, start: int, stop: int, expected: Optional[int] = None):
    """Find FRawAnimSequenceTrack entries by their BulkSerialize pattern.

    PosKeys:   ElementSize(12) + Count + N x FVector
    RotKeys:   ElementSize(16) + Count + N x FQuat
    ScaleKeys: ElementSize(12) + Count + N x FVector
    Values are returned in Unreal space, unconverted.
    """
    tracks = []
    off = start
    stop = min(stop, len(data)) - 24
    while off < stop:
        if expected is not None and len(tracks) >= expected:
            break
        pos_es, pos_ct = struct.unpack_from('<ii', data, off)
        if pos_es != 12 or not 1 <= pos_ct <= 100000:
            off += 1
            continue
        rot_off = off + 8 + pos_ct * 12
        if rot_off + 8 > len(data):
            off += 1
            continue
        rot_es, rot_ct = struct.unpack_from('<ii', data, rot_off)
        if rot_es != 16 or not 1 <= rot_ct <= 100000:
            off += 1
            continue
        scale_off = rot_off + 8 + rot_ct * 16
        if scale_off + 8 > len(data):
            off += 1
            continue
        scale_es, scale_ct = struct.unpack_from('<ii', data, scale_off)
        if scale_es != 12 or not 0 <= scale_ct <= 100000:
            off += 1
            continue
        end = scale_off + 8 + scale_ct * 12
        if end > len(data):
            off += 1
            continue

        tracks.append({
            "pos": [struct.unpack_from('<fff', data, off + 8 + k * 12) for k in range(pos_ct)],
            "rot": [struct.unpack_from('<ffff', data, rot_off + 8 + k * 16) for k in range(rot_ct)],
            "scale": [struct.unpack_from('<fff', data, scale_off + 8 + k * 12) for k in range(scale_ct)],
        })
        off = end
    return tracks


def read_animation(uasset_path: str) -> Optional[dict]:
    """Read an AnimSequence in Unreal space.

    Returns {"name", "skeleton", "track_names", "track_to_bone", "num_frames",
    "sequence_length", "tracks"} or None if no animation data was found.
    "track_to_bone" holds skeleton bone indices (None when unknown).
    """
    with open(uasset_path, 'rb') as f:
        data = f.read()
    name = os.path.basename(uasset_path).replace('.uasset', '')
    info = {"name": name, "skeleton": None, "track_names": None, "track_to_bone": None,
            "num_frames": None, "sequence_length": None}

    pkg = UE4Package.open(data)
    if pkg is not None:
        export = pkg.find_export('AnimSequence')
        if export is None:
            return None  # a UE4 package that is not an animation
        try:
            props, tags_end = pkg.read_tags(export["serial_offset"])
        except (struct.error, IndexError):
            props, tags_end = {}, export["serial_offset"]
        skel = pkg.imports_of_class('Skeleton')
        info["skeleton"] = skel[0] if skel else None
        info["track_names"] = pkg.prop_name_array(props, 'AnimationTrackNames')
        table = pkg.prop_struct_array(props, 'TrackToSkeletonMapTable')
        if table:
            info["track_to_bone"] = [pkg.prop_int(t, 'BoneTreeIndex') for t in table]
        info["num_frames"] = pkg.prop_int(props, 'NumFrames')
        info["sequence_length"] = pkg.prop_float(props, 'SequenceLength')
        expected = len(info["track_names"]) if info["track_names"] else (
            len(info["track_to_bone"]) if info["track_to_bone"] else None)
        tracks = _scan_raw_tracks(data, tags_end, export["serial_offset"] + export["serial_size"], expected)
    else:
        # Unknown package layout: try zlib BulkData, then scan everything
        try:
            from uasset_extractor import decompress_zlib_bulkdata
            raw = decompress_zlib_bulkdata(data)
            if raw and len(raw) > len(data) // 2:
                data = raw
        except Exception:
            pass
        tracks = _scan_raw_tracks(data, 0, len(data))

    if not tracks:
        return None
    info["tracks"] = tracks
    return info


def key_times(anim: dict, key_count: int, fps: float = 30.0) -> list:
    """Key times in seconds, following UAnimSequence::GetIntervalPerKey."""
    if key_count <= 1:
        return [0.0]
    length = anim.get("sequence_length")
    if not length or length <= 0:
        length = (key_count - 1) / fps
    dt = length / (key_count - 1)
    return [k * dt for k in range(key_count)]


def extract_animation(uasset_path: str, output_dir: str = None, fps: float = 30.0):
    """Extract animation tracks from a UAnimSequence .uasset to .anim.json (glTF space)."""
    anim = read_animation(uasset_path)
    if anim is None:
        return None
    name = anim["name"]
    tracks = anim["tracks"]
    num_keys = max(len(t["pos"]) for t in tracks)
    times = key_times(anim, num_keys, fps)
    duration = times[-1] if len(times) > 1 else 0.0

    info = {
        "name": name,
        "tracks": len(tracks),
        "keys_per_track": num_keys,
        "duration": round(duration, 3),
        "fps": round((num_keys - 1) / duration, 3) if duration > 0 else fps,
    }

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        anim_json = {
            "name": name,
            "space": "glTF (Y-up, right-handed, metres)",
            "skeleton": anim["skeleton"],
            "fps": info["fps"],
            "duration": duration,
            "num_tracks": len(tracks),
            "num_keys": num_keys,
            "tracks": [],
        }
        names = anim["track_names"] or []
        mapping = anim["track_to_bone"] or []
        for i, track in enumerate(tracks):
            anim_json["tracks"].append({
                "bone_index": mapping[i] if i < len(mapping) and mapping[i] is not None else i,
                "bone_name": names[i] if i < len(names) else None,
                "times": key_times(anim, len(track["pos"]), fps),
                "position_keys": [list(ue_coords.pos(*v)) for v in track["pos"]],
                "rotation_times": key_times(anim, len(track["rot"]), fps),
                "rotation_keys": [list(ue_coords.quat(*q)) for q in track["rot"]],
                "scale_keys": [list(ue_coords.scale(*s)) for s in track["scale"]],
            })

        json_path = os.path.join(output_dir, f"{name}.anim.json")
        with open(json_path, 'w') as f:
            json.dump(anim_json, f)
        info["json"] = json_path
        info["json_size"] = os.path.getsize(json_path)

    return info


def extract_all_animations(content_dir: str, output_dir: str):
    """Extract all animations from UE project."""
    os.makedirs(output_dir, exist_ok=True)
    results = {"extracted": 0, "failed": 0, "animations": {}}

    # Filter: AnimSequence files (not AnimBP or BlendSpace)
    skip_prefixes = ("ABP_", "BS_", "ThirdPerson_AnimBP", "CR_", "IK_")

    for root, dirs, files in os.walk(content_dir):
        for f in files:
            if not f.endswith('.uasset'):
                continue
            name = f.replace('.uasset', '')
            if any(name.startswith(p) for p in skip_prefixes):
                continue
            # Check if it's likely an animation by file size and content
            path = os.path.join(root, f)
            sz = os.path.getsize(path)
            if sz < 30000:  # animations are usually > 30KB
                continue

            try:
                info = extract_animation(path, output_dir)
            except Exception as e:
                info = None

            if info and info["tracks"] > 0:
                results["extracted"] += 1
                results["animations"][name] = info
                print(f"  OK: {name} ({info['tracks']} tracks, {info['keys_per_track']} keys, {info['duration']:.1f}s)")
            # Don't count non-animation files as failures

    return results


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:", file=sys.stderr)
        print("  anim_extractor.py <file.uasset> [output_dir]", file=sys.stderr)
        print("  anim_extractor.py --batch <content_dir> <output_dir>", file=sys.stderr)
        sys.exit(1)

    if sys.argv[1] == "--batch":
        results = extract_all_animations(sys.argv[2], sys.argv[3])
        print(json.dumps({k: v for k, v in results.items() if k != "animations"}, indent=2))
    else:
        out = sys.argv[2] if len(sys.argv) > 2 else "/tmp/anims"
        info = extract_animation(sys.argv[1], out)
        if info:
            print(json.dumps(info, indent=2))
        else:
            print("No animation data found")
