#!/usr/bin/env python3
"""
UAsset binary data extractor for rverter.
Reads material property VALUES, extracts texture pixel data, and mesh geometry
from .uasset files using knowledge of UE5's serialization format.

Based on UE5 source: FPropertyTag, FByteBulkData, FTexturePlatformData,
FStaticMeshLODResources
"""
import struct, json, sys, os, zlib
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field

# Import the base parser
sys.path.insert(0, os.path.dirname(__file__))
from uasset_parser import UAssetReader, ParsedUAsset


# ============================================================================
# Property Tag Parser — reads UObject serialized properties from export data
# ============================================================================

class PropertyReader:
    """Reads tagged properties from a UObject's serialized data section."""

    def __init__(self, data: bytes, names: list[str], imports: list, exports: list):
        self.data = data
        self.pos = 0
        self.names = names
        self.imports = imports
        self.exports = exports

    def _check(self, n):
        if self.pos + n > len(self.data):
            raise EOFError(f"need {n} at {self.pos}, have {len(self.data)}")

    def r_i32(self):
        self._check(4)
        v = struct.unpack_from('<i', self.data, self.pos)[0]; self.pos += 4; return v

    def r_u32(self):
        self._check(4)
        v = struct.unpack_from('<I', self.data, self.pos)[0]; self.pos += 4; return v

    def r_u8(self):
        self._check(1)
        v = self.data[self.pos]; self.pos += 1; return v

    def r_u16(self):
        self._check(2)
        v = struct.unpack_from('<H', self.data, self.pos)[0]; self.pos += 2; return v

    def r_f32(self):
        self._check(4)
        v = struct.unpack_from('<f', self.data, self.pos)[0]; self.pos += 4; return v

    def r_i64(self):
        self._check(8)
        v = struct.unpack_from('<q', self.data, self.pos)[0]; self.pos += 8; return v

    def r_guid(self):
        self._check(16)
        g = self.data[self.pos:self.pos+16].hex(); self.pos += 16; return g

    def r_fname(self) -> str:
        idx = self.r_i32()
        extra = self.r_i32()
        if 0 <= idx < len(self.names):
            name = self.names[idx]
            return f"{name}_{extra-1}" if extra > 0 else name
        return f"__name_{idx}"

    def r_fstring(self) -> str:
        length = self.r_i32()
        if length == 0:
            return ""
        if abs(length) > 1_000_000:
            raise ValueError(f"bad fstring len {length}")
        if length > 0:
            s = self.data[self.pos:self.pos+length].decode('utf-8', errors='replace').rstrip('\0')
            self.pos += length
        else:
            n = -length
            s = self.data[self.pos:self.pos+n*2].decode('utf-16-le', errors='replace').rstrip('\0')
            self.pos += n * 2
        return s

    def resolve_index(self, idx: int):
        """Resolve FPackageIndex to import/export name."""
        if idx == 0:
            return None
        if idx < 0:
            i = -idx - 1
            return self.imports[i]["object_name"] if i < len(self.imports) else None
        i = idx - 1
        return self.exports[i]["object_name"] if i < len(self.exports) else None

    def read_properties(self) -> dict:
        """Read all tagged properties until None terminator.
        Uses UE4/5.0 format: FName Name, FName Type, i32 Size, i32 ArrayIndex,
        [FName StructType for structs], [FName InnerType for arrays],
        [optional guid], then data."""
        props = {}
        for _ in range(10000):
            try:
                name = self.r_fname()
            except (EOFError, struct.error):
                break

            if name == "None" or name.startswith("__name_"):
                break

            try:
                prop_type = self.r_fname()
                size = self.r_i32()
                array_index = self.r_i32()

                struct_type = None
                inner_type = None
                enum_type = None

                if prop_type == "StructProperty":
                    struct_type = self.r_fname()
                    self.r_guid()  # StructGuid
                elif prop_type == "ArrayProperty":
                    inner_type = self.r_fname()
                elif prop_type == "SetProperty":
                    inner_type = self.r_fname()
                elif prop_type == "MapProperty":
                    inner_type = self.r_fname()
                    self.r_fname()  # value type
                elif prop_type == "EnumProperty":
                    enum_type = self.r_fname()
                elif prop_type == "BoolProperty":
                    # Bool value is stored here, not in data
                    bool_val = self.r_u8()
                    props[name] = {"type": "BoolProperty", "value": bool_val != 0}
                    # Read and skip the property guid if present
                    has_guid = self.r_u8()
                    if has_guid:
                        self.r_guid()
                    continue

                # HasPropertyGuid
                has_guid = self.r_u8()
                if has_guid:
                    self.r_guid()

                # Read value data
                data_start = self.pos
                if prop_type == "ArrayProperty":
                    value = self._read_array(size, name, inner_type=inner_type)
                elif prop_type == "StructProperty":
                    value = self._read_struct(size, struct_type or name)
                else:
                    value = self._read_property_value(prop_type, size, name)
                # Ensure we advance exactly 'size' bytes
                self.pos = data_start + size

                key = f"{name}[{array_index}]" if array_index > 0 else name
                props[key] = {"type": prop_type, "value": value, "struct": struct_type, "inner": inner_type}

            except (EOFError, struct.error, ValueError):
                break

        return props

    def _read_property_value(self, prop_type: str, size: int, name: str):
        start = self.pos
        try:
            if prop_type == "FloatProperty":
                return round(self.r_f32(), 6)
            elif prop_type == "DoubleProperty":
                self._check(8)
                v = struct.unpack_from('<d', self.data, self.pos)[0]; self.pos += 8
                return round(v, 6)
            elif prop_type == "IntProperty":
                return self.r_i32()
            elif prop_type == "UInt32Property":
                return self.r_u32()
            elif prop_type == "BoolProperty":
                # Bool value is in the flags byte, not in data
                return True  # The flags BoolTrue bit determines this
            elif prop_type == "NameProperty":
                return self.r_fname()
            elif prop_type == "StrProperty":
                return self.r_fstring()
            elif prop_type == "ObjectProperty" or prop_type == "SoftObjectProperty":
                idx = self.r_i32()
                return self.resolve_index(idx)
            elif prop_type == "StructProperty":
                return self._read_struct(size, name)
            elif prop_type == "ArrayProperty":
                return self._read_array(size, name)  # fallback without inner_type
            elif prop_type == "EnumProperty":
                return self.r_fname()
            elif prop_type == "ByteProperty":
                if size == 1:
                    return self.r_u8()
                else:
                    return self.r_fname()  # enum as FName
            elif prop_type == "TextProperty":
                self.pos = start + size  # skip
                return "<text>"
            elif prop_type == "MapProperty":
                self.pos = start + size  # skip
                return "<map>"
            elif prop_type == "SetProperty":
                self.pos = start + size  # skip
                return "<set>"
            else:
                # Unknown type, skip
                self.pos = start + size
                return f"<{prop_type}:{size}B>"
        except (EOFError, struct.error):
            self.pos = start + size  # skip on error
            return None

    def _read_struct(self, size: int, name: str):
        start = self.pos
        # Try known struct types
        if "ParameterValue" in name or "ParameterInfo" in name:
            return self._read_material_param_struct(size)
        elif name in ("LinearColor", "Color"):
            r, g, b, a = self.r_f32(), self.r_f32(), self.r_f32(), self.r_f32()
            return [round(r, 4), round(g, 4), round(b, 4), round(a, 4)]
        elif name in ("Vector", "Rotator"):
            x, y, z = self.r_f32(), self.r_f32(), self.r_f32()
            return [round(x, 4), round(y, 4), round(z, 4)]
        elif name == "Vector2D":
            x, y = self.r_f32(), self.r_f32()
            return [round(x, 4), round(y, 4)]
        elif name == "Guid":
            return self.r_guid()
        else:
            # Try reading as tagged properties (nested struct)
            try:
                nested = self.read_properties()
                if nested:
                    return nested
            except:
                pass
            self.pos = start + size
            return f"<struct:{size}B>"

    def _read_struct_array_element(self, struct_name: str, elem_size: int):
        """Read a single struct array element based on known struct types."""
        start = self.pos

        # Known material parameter struct types — raw binary, NOT tagged properties
        if struct_name == "ScalarParameterValue":
            # FMaterialParameterInfo(13) + float(4) + FGuid(16) = 33 bytes
            param_name = self.r_fname()   # 8
            association = self.r_u8()     # 1
            index = self.r_i32()          # 4
            value = self.r_f32()          # 4
            self.r_guid()                 # 16 (ExpressionGUID)
            return {"param": param_name, "value": round(value, 6)}

        elif struct_name == "VectorParameterValue":
            # FMaterialParameterInfo(13) + FLinearColor(16) + FGuid(16) = 45 bytes
            param_name = self.r_fname()
            association = self.r_u8()
            index = self.r_i32()
            r, g, b, a = self.r_f32(), self.r_f32(), self.r_f32(), self.r_f32()
            self.r_guid()
            return {"param": param_name, "color": [round(r,4), round(g,4), round(b,4), round(a,4)]}

        elif struct_name == "TextureParameterValue":
            # FMaterialParameterInfo(13) + FPackageIndex(4) + FGuid(16) = 33 bytes
            param_name = self.r_fname()
            association = self.r_u8()
            index = self.r_i32()
            tex_idx = self.r_i32()        # FPackageIndex
            self.r_guid()
            tex_name = self.resolve_index(tex_idx)
            return {"param": param_name, "texture": tex_name}

        elif struct_name == "Guid":
            return self.r_guid()

        else:
            # Generic: try tagged properties first, fall back to skip
            try:
                props = self.read_properties()
                if props:
                    return props
            except:
                pass
            # Skip by elem_size if known
            if elem_size > 0:
                self.pos = start + elem_size
            return None

    def _read_array(self, size: int, name: str, inner_type: str = None):
        """Read array data. inner_type is already known from the tag."""
        start = self.pos
        try:
            if inner_type == "StructProperty":
                # Format: int32 Count + nested StructProperty tag + raw element data
                count = self.r_i32()
                if count <= 0 or count > 100000:
                    self.pos = start + size
                    return []
                # Read the nested tag to get struct name and element data size
                _tag_name = self.r_fname()   # property name (repeated)
                _tag_type = self.r_fname()   # "StructProperty"
                inner_size = self.r_i32()    # total size of all elements
                _array_idx = self.r_i32()    # 0
                struct_name = self.r_fname() # actual struct type name
                self.r_guid()               # struct guid
                _hpg = self.r_u8()          # HasPropertyGuid
                # Now read count elements from inner_size bytes
                elem_size = inner_size // count if count > 0 else 0
            else:
                count = self.r_i32()
                struct_name = None
                elem_size = 0

            if count < 0 or count > 100000:
                self.pos = start + size
                return []

            items = []
            for _ in range(min(count, 100)):
                if self.pos >= start + size:
                    break
                if inner_type == "StructProperty":
                    item = self._read_struct_array_element(struct_name, elem_size)
                    if item is not None:
                        items.append(item)
                elif inner_type == "ObjectProperty":
                    idx = self.r_i32()
                    item = self.resolve_index(idx)
                    if item is not None:
                        items.append(item)
                elif inner_type == "FloatProperty":
                    items.append(round(self.r_f32(), 6))
                elif inner_type == "IntProperty":
                    items.append(self.r_i32())
                elif inner_type == "NameProperty":
                    items.append(self.r_fname())
                elif inner_type == "StrProperty":
                    items.append(self.r_fstring())
                else:
                    break
                if not items:
                    items.append(item)
            self.pos = start + size
            return items
        except:
            self.pos = start + size
            return []


# ============================================================================
# BulkData Reader — extracts binary payloads from .uasset or .ubulk
# ============================================================================

BULKDATA_PayloadAtEndOfFile = 1 << 0
BULKDATA_CompressedZLIB = 1 << 1
BULKDATA_PayloadInSeparateFile = 1 << 8
BULKDATA_OptionalPayload = 1 << 11
BULKDATA_Size64Bit = 1 << 13


@dataclass
class BulkDataInfo:
    flags: int
    element_count: int
    size_on_disk: int
    offset: int
    is_inline: bool
    is_in_ubulk: bool
    is_compressed: bool


def read_bulk_data_header(data: bytes, pos: int) -> tuple[BulkDataInfo, int]:
    """Read FByteBulkData header, return (info, new_pos)."""
    flags = struct.unpack_from('<I', data, pos)[0]; pos += 4

    if flags & BULKDATA_Size64Bit:
        element_count = struct.unpack_from('<q', data, pos)[0]; pos += 8
        size_on_disk = struct.unpack_from('<q', data, pos)[0]; pos += 8
        offset = struct.unpack_from('<q', data, pos)[0]; pos += 8
    else:
        element_count = struct.unpack_from('<i', data, pos)[0]; pos += 4
        size_on_disk = struct.unpack_from('<i', data, pos)[0]; pos += 4
        offset = struct.unpack_from('<q', data, pos)[0]; pos += 8

    is_inline = not (flags & BULKDATA_PayloadAtEndOfFile) and not (flags & BULKDATA_PayloadInSeparateFile)
    is_in_ubulk = bool(flags & BULKDATA_PayloadInSeparateFile)
    is_compressed = bool(flags & BULKDATA_CompressedZLIB)

    info = BulkDataInfo(
        flags=flags, element_count=element_count, size_on_disk=size_on_disk,
        offset=offset, is_inline=is_inline, is_in_ubulk=is_in_ubulk,
        is_compressed=is_compressed,
    )
    return info, pos


def read_bulk_payload(bulk: BulkDataInfo, uasset_data: bytes, ubulk_path: Optional[str] = None) -> Optional[bytes]:
    """Read the actual binary payload from inline, end-of-file, or .ubulk."""
    if bulk.size_on_disk <= 0:
        return None

    if bulk.is_in_ubulk:
        if not ubulk_path or not os.path.exists(ubulk_path):
            return None
        with open(ubulk_path, 'rb') as f:
            f.seek(bulk.offset)
            raw = f.read(bulk.size_on_disk)
    elif bulk.is_inline:
        return None  # inline data is right after the header, handled differently
    else:
        # At end of file or at absolute offset
        if bulk.offset >= 0 and bulk.offset + bulk.size_on_disk <= len(uasset_data):
            raw = uasset_data[bulk.offset:bulk.offset + bulk.size_on_disk]
        else:
            return None

    if bulk.is_compressed:
        try:
            return zlib.decompress(raw)
        except:
            return raw
    return raw


# ============================================================================
# Texture Extractor — reads pixel data from texture .uassets
# ============================================================================

# ============================================================================
# Oodle Decompression — uses liboo2coremac64.dylib from UE5
# ============================================================================

COMPRESSED_BUFFER_MAGIC = 0xb7756362  # ".ucb"

_oodle_lib = None
_oodle_decompress = None

_oodle_is_ooz = False  # True if using open-source ooz instead of proprietary Oodle

def _load_oodle():
    """Find and load Oodle decompression library.

    Search order:
      1. OODLE_LIB environment variable
      2. Bundled open-source ooz library (libooz.dylib/.so/.dll)
      3. Epic's proprietary Oodle from UE installations
    """
    global _oodle_lib, _oodle_decompress, _oodle_is_ooz
    if _oodle_decompress is not None:
        return True

    import ctypes, platform

    tools_dir = os.path.dirname(os.path.abspath(__file__))
    system = platform.system()

    # Platform-specific library names
    if system == "Darwin":
        ooz_name = "libooz.dylib"
        oodle_patterns = [
            *_glob_safe("/Users/*/projects/*/UE_*/Engine/Binaries/DotNET/AutomationTool/AutomationUtils/liboo2coremac64*.dylib"),
            *_glob_safe("/Users/Shared/Epic Games/UE_*/Engine/Binaries/ThirdParty/Oodle/*/Mac/liboo2coremac64*.dylib"),
        ]
    elif system == "Windows":
        ooz_name = "ooz.dll"
        oodle_patterns = [
            *_glob_safe("C:/Program Files/Epic Games/UE_*/Engine/Binaries/ThirdParty/Oodle/*/Win64/oo2core_*_win64.dll"),
            *_glob_safe("C:/Program Files (x86)/Epic Games/UE_*/Engine/Binaries/ThirdParty/Oodle/*/Win64/oo2core_*_win64.dll"),
        ]
    else:  # Linux
        ooz_name = "libooz.so"
        oodle_patterns = [
            *_glob_safe("/opt/unreal-engine/Engine/Binaries/ThirdParty/Oodle/*/Linux/liboo2corelinux64.so*"),
            *_glob_safe(os.path.expanduser("~/UnrealEngine/Engine/Binaries/ThirdParty/Oodle/*/Linux/liboo2corelinux64.so*")),
        ]

    search = [
        os.environ.get("OODLE_LIB", ""),
        # Bundled ooz (open-source, GPL)
        os.path.join(tools_dir, ooz_name),
        # Proprietary Oodle from UE installations
        *oodle_patterns,
    ]

    for path in search:
        if not path or not os.path.exists(path):
            continue
        try:
            _oodle_lib = ctypes.cdll.LoadLibrary(path)

            # Try open-source ooz API first (simple 4-arg signature)
            try:
                _oodle_decompress = _oodle_lib.OozLib_Decompress
                _oodle_decompress.restype = ctypes.c_int
                _oodle_decompress.argtypes = [
                    ctypes.c_void_p, ctypes.c_int,
                    ctypes.c_void_p, ctypes.c_int,
                ]
                _oodle_is_ooz = True
                return True
            except AttributeError:
                pass

            # Fall back to proprietary Oodle API (14-arg signature)
            _oodle_decompress = _oodle_lib.OodleLZ_Decompress
            _oodle_decompress.restype = ctypes.c_int64
            _oodle_decompress.argtypes = [
                ctypes.c_void_p, ctypes.c_int64,
                ctypes.c_void_p, ctypes.c_int64,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                ctypes.c_void_p, ctypes.c_int64,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_int64,
                ctypes.c_int32,
            ]
            _oodle_is_ooz = False
            return True
        except Exception:
            continue
    return False

def _glob_safe(pattern):
    import glob
    return glob.glob(pattern, recursive=True)

def decompress_oodle_buffer(data: bytes, offset: int) -> Optional[bytes]:
    """Decompress an FCompressedBuffer (Oodle) at the given offset in data."""
    import ctypes

    if not _load_oodle():
        return None

    # Read header (big-endian)
    magic = struct.unpack_from('>I', data, offset)[0]
    if magic != COMPRESSED_BUFFER_MAGIC:
        return None

    method = data[offset + 8]
    block_exp = data[offset + 11]
    block_count = struct.unpack_from('>I', data, offset + 12)[0]
    raw_size = struct.unpack_from('>Q', data, offset + 16)[0]
    compressed_size = struct.unpack_from('>Q', data, offset + 24)[0]
    block_size = 1 << block_exp

    if method == 0:
        # Uncompressed — data follows header directly
        return data[offset + 64:offset + 64 + raw_size]

    if method not in (3, 4):  # Oodle=3, LZ4=4
        return None

    # Block sizes: uint32 big-endian, after the 64-byte header
    bs_offset = offset + 64
    block_sizes = []
    for i in range(block_count):
        bs = struct.unpack_from('>I', data, bs_offset + i * 4)[0]
        block_sizes.append(bs)

    # Compressed blocks follow the size array
    blocks_offset = bs_offset + block_count * 4

    if method == 4:
        # LZ4 — use Python lz4 if available
        try:
            import lz4.block
            output = bytearray()
            off = blocks_offset
            for i, comp_sz in enumerate(block_sizes):
                remaining = raw_size - len(output)
                this_raw = min(block_size, remaining)
                block_data = data[off:off + comp_sz]
                output.extend(lz4.block.decompress(block_data, uncompressed_size=this_raw))
                off += comp_sz
            return bytes(output) if len(output) == raw_size else None
        except ImportError:
            return None

    # Method 3: Oodle
    output = bytearray()
    off = blocks_offset
    for i, comp_sz in enumerate(block_sizes):
        remaining = raw_size - len(output)
        this_raw = min(block_size, remaining)

        if comp_sz >= this_raw:
            # Block is stored uncompressed (comp_size >= raw_size)
            output.extend(data[off:off + this_raw])
        else:
            comp_buf = ctypes.create_string_buffer(data[off:off + comp_sz])
            raw_buf = ctypes.create_string_buffer(this_raw)

            if _oodle_is_ooz:
                # Open-source ooz: simple 4-arg API
                result = _oodle_decompress(comp_buf, comp_sz, raw_buf, this_raw)
            else:
                # Proprietary Oodle: full 14-arg API
                result = _oodle_decompress(
                    comp_buf, comp_sz,
                    raw_buf, this_raw,
                    0, 0, 0, None, 0, None, None, None, 0, 0
                )

            if result <= 0:
                return None
            output.extend(raw_buf.raw[:result])
        off += comp_sz

    return bytes(output) if len(output) == raw_size else None


# ============================================================================
# UE4 Zlib BulkData Decompression (FArchive::SerializeCompressed)
# Source: Engine/Source/Runtime/Core/Private/Serialization/Archive.cpp
# ============================================================================

PACKAGE_FILE_TAG_LE = 0x9E2A83C1  # little-endian

def decompress_zlib_bulkdata(data: bytes, search_start: int = 0) -> Optional[bytes]:
    """Find and decompress UE4 zlib-compressed FByteBulkData.

    Format (from UE5 source):
      FCompressedChunkInfo[0] = PackageFileTag (comp=PACKAGE_FILE_TAG, uncomp=CHUNK_SIZE)
      FCompressedChunkInfo[1] = Summary (total_comp, total_uncomp)
      FCompressedChunkInfo[2..N+1] = per-chunk (comp_size, uncomp_size)
      Then N zlib-compressed chunks concatenated.
    """
    tag_bytes = struct.pack('<I', PACKAGE_FILE_TAG_LE)

    pos = data.find(tag_bytes, search_start)
    while pos >= 0:
        if pos + 32 > len(data):
            break

        # Verify: first int64 should have PACKAGE_FILE_TAG in low 32 bits
        tag_val = struct.unpack_from('<q', data, pos)[0]
        if (tag_val & 0xFFFFFFFF) != PACKAGE_FILE_TAG_LE:
            pos = data.find(tag_bytes, pos + 1)
            continue

        # Read summary
        summary_comp = struct.unpack_from('<q', data, pos + 16)[0]
        summary_uncomp = struct.unpack_from('<q', data, pos + 24)[0]

        if summary_uncomp <= 0 or summary_uncomp > 100_000_000 or summary_comp <= 0:
            pos = data.find(tag_bytes, pos + 1)
            continue

        CHUNK_SIZE = 131072  # 128KB from UE5 source
        num_chunks = (summary_uncomp + CHUNK_SIZE - 1) // CHUNK_SIZE

        if num_chunks > 2000 or pos + 32 + num_chunks * 16 > len(data):
            pos = data.find(tag_bytes, pos + 1)
            continue

        # Read per-chunk info
        chunks = []
        valid = True
        for i in range(num_chunks):
            cp = pos + 32 + i * 16
            c_comp = struct.unpack_from('<q', data, cp)[0]
            c_uncomp = struct.unpack_from('<q', data, cp + 8)[0]
            if c_comp <= 0 or c_comp > len(data) or c_uncomp <= 0 or c_uncomp > CHUNK_SIZE + 1024:
                valid = False
                break
            chunks.append((c_comp, c_uncomp))

        if not valid:
            pos = data.find(tag_bytes, pos + 1)
            continue

        # Decompress chunks
        data_start = pos + 32 + num_chunks * 16
        if data_start >= len(data):
            pos = data.find(tag_bytes, pos + 1)
            continue

        output = bytearray()
        cpos = data_start
        try:
            for comp_sz, uncomp_sz in chunks:
                if cpos + comp_sz > len(data):
                    break
                d = zlib.decompress(data[cpos:cpos + comp_sz])
                output.extend(d)
                cpos += comp_sz
        except Exception:
            pos = data.find(tag_bytes, pos + 1)
            continue

        if len(output) == summary_uncomp:
            return bytes(output)

        pos = data.find(tag_bytes, pos + 1)

    return None


# ============================================================================
# Texture Extractor — extracts PNG/raw pixel data from texture .uassets
# ============================================================================

def _png_swap_rb(png: bytes) -> bytes:
    """Swap the R and B channels of an 8/16-bit RGB(A) PNG without decoding it.

    PNG filters predict each byte only from the same byte position of the
    neighbouring pixels (left, up, up-left), i.e. from the same channel, so
    permuting channel bytes inside every pixel of the filtered scanlines is
    exactly the same as permuting them in the decoded image.
    Returns the input unchanged if the PNG is not a layout this handles.
    """
    pos, chunks, idat, ihdr = 8, [], bytearray(), None
    while pos + 12 <= len(png):
        ln = struct.unpack_from('>I', png, pos)[0]
        typ = png[pos + 4:pos + 8]
        body = png[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b'IHDR':
            ihdr = body
        if typ == b'IDAT':
            if not idat:
                chunks.append((b'IDAT', None))
            idat += body
        else:
            chunks.append((typ, body))
    if ihdr is None or not idat:
        return png
    w, h, depth, ctype, _comp, _filt, interlace = struct.unpack('>IIBBBBB', ihdr)
    if ctype not in (2, 6) or depth not in (8, 16) or interlace:
        return png
    cb = depth // 8
    bpp = (3 if ctype == 2 else 4) * cb
    raw = bytearray(zlib.decompress(bytes(idat)))
    stride = 1 + w * bpp
    if len(raw) != stride * h:
        return png
    for row in range(h):
        s = row * stride + 1
        e = s + w * bpp
        for k in range(cb):
            r_sl = slice(s + k, e, bpp)
            b_sl = slice(s + 2 * cb + k, e, bpp)
            r, b = raw[r_sl], raw[b_sl]
            raw[r_sl], raw[b_sl] = b, r
    out = bytearray(png[:8])
    for typ, body in chunks:
        if body is None:
            typ, body = b'IDAT', zlib.compress(bytes(raw), 6)
        out += struct.pack('>I', len(body)) + typ + body
        out += struct.pack('>I', zlib.crc32(typ + body) & 0xFFFFFFFF)
    return bytes(out)


def extract_texture(uasset_path: str, output_path: Optional[str] = None) -> Optional[dict]:
    """Extract texture from a .uasset file. Returns info dict, writes PNG if output_path given."""
    data = open(uasset_path, 'rb').read()
    name = os.path.basename(uasset_path).replace('.uasset', '')

    raw_data = None
    info = {"name": name, "extracted": False}

    # Strategy 1: UE5 Oodle FCompressedBuffer (magic 0xb7756362)
    magic_bytes = struct.pack('>I', COMPRESSED_BUFFER_MAGIC)
    pos = data.find(magic_bytes)
    if pos >= 0:
        block_count = struct.unpack_from('>I', data, pos + 12)[0]
        raw_size = struct.unpack_from('>Q', data, pos + 16)[0]
        compressed_size = struct.unpack_from('>Q', data, pos + 24)[0]
        method = data[pos + 8]

        info.update({
            "raw_size": raw_size,
            "compressed_size": compressed_size,
            "method": {0: "none", 3: "oodle", 4: "lz4"}.get(method, f"unknown({method})"),
            "blocks": block_count,
        })

        raw_data = decompress_oodle_buffer(data, pos)
        if raw_data is None:
            info["error"] = "oodle decompression failed"

    # Strategy 2: UE4 zlib-compressed FByteBulkData (PACKAGE_FILE_TAG chunks)
    if raw_data is None:
        raw_data = decompress_zlib_bulkdata(data)
        if raw_data:
            info["method"] = "zlib_chunked"
            info["raw_size"] = len(raw_data)

    if raw_data is None:
        return None

    # Check if decompressed data is a PNG
    is_png = raw_data[:4] == b'\x89PNG'

    if is_png and info.get("method") == "zlib_chunked" and b'TSF_BGRA8' in data:
        # UE4 stores BGRA8 texture sources as PNGs with B and R exchanged
        raw_data = _png_swap_rb(raw_data)
        info["channels_fixed"] = "BGRA->RGBA"

    if is_png:
        info["format"] = "png"
        # Get dimensions from PNG IHDR
        if len(raw_data) > 24 and raw_data[12:16] == b'IHDR':
            info["width"] = struct.unpack('>I', raw_data[16:20])[0]
            info["height"] = struct.unpack('>I', raw_data[20:24])[0]
            info["bit_depth"] = raw_data[24]
            color_type = raw_data[25]
            info["channels"] = {0: 1, 2: 3, 4: 2, 6: 4}.get(color_type, 0)

        if output_path:
            os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
            with open(output_path, 'wb') as f:
                f.write(raw_data)
            info["output"] = output_path
            info["extracted"] = True
    else:
        info["format"] = "raw"
        if output_path:
            raw_path = output_path.replace('.png', '.raw')
            os.makedirs(os.path.dirname(raw_path) or '.', exist_ok=True)
            with open(raw_path, 'wb') as f:
                f.write(raw_data)
            info["output"] = raw_path
            info["extracted"] = True

    return info


def extract_all_textures(content_dir: str, output_dir: str) -> dict:
    """Extract all textures from a UE project content directory."""
    os.makedirs(output_dir, exist_ok=True)
    results = {"extracted": 0, "failed": 0, "skipped": 0, "textures": {}}

    for root, dirs, files in os.walk(content_dir):
        for f in files:
            if not f.endswith('.uasset'):
                continue
            path = os.path.join(root, f)
            name = f.replace('.uasset', '')

            # Quick check: is this a texture? Use filename convention + file contents
            name_lower = name.lower()
            is_likely_texture = (
                name.startswith('T_') or
                any(s in name_lower for s in ('_bc', '_n', '_ao', '_mask', '_d', 'texture', '_roughness'))
            )

            # Check if file contains compressed data (Oodle or zlib)
            try:
                file_size = os.path.getsize(path)
                with open(path, 'rb') as fh:
                    full = fh.read()
                has_oodle = struct.pack('>I', COMPRESSED_BUFFER_MAGIC) in full
                has_zlib_bulk = struct.pack('<I', PACKAGE_FILE_TAG_LE) in full[1000:]  # skip header area
                has_magic = has_oodle or has_zlib_bulk
            except Exception:
                continue

            if not has_magic:
                continue

            # Verify it's a texture via parser (optional — skip if it fails, use filename heuristic)
            if not is_likely_texture:
                try:
                    reader = UAssetReader(path)
                    parsed = reader.parse()
                    if parsed and parsed.class_type not in ("texture", "unknown"):
                        continue
                except Exception:
                    pass

            out_path = os.path.join(output_dir, name + ".png")
            info = extract_texture(path, out_path)
            if info and info.get("extracted"):
                results["extracted"] += 1
                results["textures"][name] = info
            elif info:
                results["failed"] += 1
                results["textures"][name] = info
            else:
                results["skipped"] += 1

    return results


# ============================================================================
# Mesh Extractor — extracts static mesh geometry from FMeshDescription buffers
# ============================================================================

def _find_ue4_vertex_mapping(raw: bytes, num_vertices: int) -> list:
    """Extract VertexInstance→Vertex mapping from UE4 FMeshDescription.

    UE4 FMeshDescription stores:
      1. Vertex BitArray: count(int32) + ceil(count/32) uint32 words
      2. VertexInstance BitArray: count(int32) + ceil(count/32) words
      3. VertexInstance→Vertex mapping: N × int32 (each in [0, num_vertices))
    (Source: Engine/Source/Runtime/MeshDescription/Private/MeshDescription.cpp)
    """
    if len(raw) < 8:
        return []

    # Read Vertex BitArray
    vb_count = struct.unpack_from('<i', raw, 0)[0]
    if vb_count != num_vertices or vb_count <= 0:
        return []

    vb_words = (vb_count + 31) // 32
    vb_end = 4 + vb_words * 4
    if vb_end + 4 > len(raw):
        return []

    # Read VertexInstance BitArray
    vi_count = struct.unpack_from('<i', raw, vb_end)[0]
    if vi_count <= 0 or vi_count > 10_000_000:
        return []

    vi_words = (vi_count + 31) // 32
    vi_end = vb_end + 4 + vi_words * 4
    mapping_end = vi_end + vi_count * 4
    if mapping_end > len(raw):
        return []

    # Read and validate the mapping array
    mapping = []
    for i in range(vi_count):
        v = struct.unpack_from('<i', raw, vi_end + i * 4)[0]
        if v < 0 or v >= num_vertices:
            return []
        mapping.append(v)

    return mapping


def _find_mesh_attr(raw: bytes, name: str):
    """Find a named attribute in FMeshDescription buffer.

    UE5 header (28 bytes): 7 x int32, count at offset 8, stride at offset 20.
    UE4 header (20 bytes): 5 x int32, count at offset 4, stride at offset 12.
    """
    needle = name.encode() + b'\x00'
    pos = raw.find(needle)
    if pos < 0:
        return None, 0, 0
    p = pos + len(needle)
    if p + 20 > len(raw):
        return None, 0, 0

    # Try UE5 layout first: count at p+8, stride at p+20, header=28
    if p + 28 <= len(raw):
        count5 = struct.unpack_from('<i', raw, p + 8)[0]
        stride5 = struct.unpack_from('<i', raw, p + 20)[0]
        if 1 < count5 <= 10_000_000 and stride5 in (4, 8, 12, 16, 24, 32):
            return p + 28, count5, stride5

    # Try UE4 layout: count at p+4, stride at p+12, header=20
    count4 = struct.unpack_from('<i', raw, p + 4)[0]
    stride4 = struct.unpack_from('<i', raw, p + 12)[0]
    if 1 < count4 <= 10_000_000 and stride4 in (4, 8, 12, 16, 24, 32):
        return p + 20, count4, stride4

    return None, 0, 0


def extract_mesh(uasset_path: str, output_path: str = None) -> dict:
    """Extract static mesh geometry from .uasset, write OBJ + convert to GLB."""
    data = open(uasset_path, 'rb').read()
    name = os.path.basename(uasset_path).replace('.uasset', '')

    raw = None

    # Strategy 1: UE5 Oodle compressed
    magic_bytes = struct.pack('>I', COMPRESSED_BUFFER_MAGIC)
    pos = data.find(magic_bytes)
    if pos >= 0:
        raw = decompress_oodle_buffer(data, pos)

    # Strategy 2: UE4 zlib-compressed BulkData
    if raw is None:
        raw = decompress_zlib_bulkdata(data)

    if not raw:
        return None

    if b'Vertices\x00' not in raw and b'Position' not in raw:
        return None

    info = {"name": name, "extracted": False}

    # Vertex positions
    p_off, p_count, _ = _find_mesh_attr(raw, "Position ")
    if p_off is None:
        p_off, p_count, _ = _find_mesh_attr(raw, "Position")
    if not p_off:
        return info

    # UE is left-handed Z-up, OBJ/glTF is right-handed Y-up
    # Convert: (x, y, z) → (x, z, -y)
    verts = []
    for i in range(p_count):
        x, y, z = struct.unpack_from('<fff', raw, p_off + i * 12)
        verts.append((x, z, -y))

    # Vertex instance to vertex mapping — try named attribute first (UE5),
    # then UE4 FMeshDescription BitArray format.
    vi_off, vi_count, _ = _find_mesh_attr(raw, "VertexIndex")
    vert_map = [struct.unpack_from('<i', raw, vi_off + i*4)[0] for i in range(vi_count)] if vi_off else []

    if not vert_map:
        # UE4 FMeshDescription: BitArrays then VertexInstance→Vertex mapping
        # Structure: VertexBitArray(count=p_count) | VIBitArray(count=N) | mapping[N×int32]
        # The BitArrays store element validity. Find them at the start of raw data.
        vert_map = _find_ue4_vertex_mapping(raw, p_count)

    # Normals (same coordinate conversion)
    n_off, n_count, _ = _find_mesh_attr(raw, "Normal")
    norms = []
    if n_off:
        for i in range(n_count):
            nx, ny, nz = struct.unpack_from('<fff', raw, n_off + i * 12)
            norms.append((nx, nz, -ny))

    # UVs — try UE5 name first, then UE4 name
    uv_off, uv_count, _ = _find_mesh_attr(raw, "UVCoordinate")
    if uv_off is None:
        uv_off, uv_count, _ = _find_mesh_attr(raw, "TextureCoordinate")
    uvs = []
    if uv_off:
        for i in range(uv_count):
            u = struct.unpack_from('<f', raw, uv_off + i * 8)[0]
            v = 1.0 - struct.unpack_from('<f', raw, uv_off + i * 8 + 4)[0]
            uvs.append((u, v))

    # Triangle indices — UE5 has "VertexInstanceIndex", UE4 uses implicit ordering
    tri_off, tri_count, _ = _find_mesh_attr(raw, "VertexInstanceIndex")
    tri_idx = [struct.unpack_from('<i', raw, tri_off + i*4)[0] for i in range(tri_count)] if tri_off else []

    # UV indices
    uvi_off, uvi_count, _ = _find_mesh_attr(raw, "UVIndex")
    uv_idx = [struct.unpack_from('<i', raw, uvi_off + i*4)[0] for i in range(uvi_count)] if uvi_off else []

    # For UE4: if no explicit triangle indices, vertex instances are sequential
    num_instances = len(vert_map)
    if not tri_idx and num_instances > 0:
        tri_idx = list(range(num_instances))
        tri_count = num_instances

    info.update({"vertices": p_count, "triangles": tri_count // 3, "normals": n_count, "uvs": uv_count})

    if not tri_idx or not vert_map:
        info["error"] = "incomplete mesh data"
        return info

    # Build OBJ
    obj = [f"# {name} extracted from UE5 .uasset by rverter"]
    for x, y, z in verts:
        obj.append(f"v {x:.6f} {y:.6f} {z:.6f}")
    for nx, ny, nz in norms:
        obj.append(f"vn {nx:.6f} {ny:.6f} {nz:.6f}")
    for u, v in uvs:
        obj.append(f"vt {u:.6f} {v:.6f}")

    obj.append(f"g {name}")
    for i in range(0, len(tri_idx) - 2, 3):
        # Reverse winding: UE is left-handed (CW), OBJ/glTF is right-handed (CCW)
        vi0, vi2, vi1 = tri_idx[i], tri_idx[i+1], tri_idx[i+2]
        if vi0 >= len(vert_map) or vi1 >= len(vert_map) or vi2 >= len(vert_map):
            continue
        v0, v1, v2 = vert_map[vi0]+1, vert_map[vi1]+1, vert_map[vi2]+1
        n0, n1, n2 = vi0+1, vi1+1, vi2+1
        has_valid_uvs = uvs and uv_count > 0
        if has_valid_uvs and uv_idx and i+2 < len(uv_idx):
            t0, t1, t2 = uv_idx[i]+1, uv_idx[i+1]+1, uv_idx[i+2]+1
            if not all(1 <= t <= uv_count for t in (t0, t1, t2)):
                has_valid_uvs = False  # indices out of range
        elif has_valid_uvs:
            t0, t1, t2 = vi0+1, vi1+1, vi2+1
            if not all(1 <= t <= uv_count for t in (t0, t1, t2)):
                has_valid_uvs = False
        else:
            t0 = t1 = t2 = 0
        if norms and has_valid_uvs:
            obj.append(f"f {v0}/{t0}/{n0} {v1}/{t1}/{n1} {v2}/{t2}/{n2}")
        elif norms:
            obj.append(f"f {v0}//{n0} {v1}//{n1} {v2}//{n2}")
        else:
            obj.append(f"f {v0} {v1} {v2}")

    if output_path:
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        with open(output_path, 'w') as f:
            f.write('\n'.join(obj))
        info["output"] = output_path
        info["extracted"] = True

        # Convert to GLB via assimp
        glb_path = output_path.replace('.obj', '.glb')
        import subprocess
        subprocess.run(["assimp", "export", output_path, glb_path, "-f", "glb2"],
                       capture_output=True, timeout=30)
        if os.path.exists(glb_path) and os.path.getsize(glb_path) > 0:
            info["glb"] = glb_path

    return info


def extract_all_meshes(content_dir: str, output_dir: str) -> dict:
    """Extract all static meshes from a UE project."""
    os.makedirs(output_dir, exist_ok=True)
    results = {"extracted": 0, "failed": 0, "meshes": {}}

    for root, dirs, files in os.walk(content_dir):
        for f in files:
            if not f.endswith('.uasset'):
                continue
            path = os.path.join(root, f)
            name = f.replace('.uasset', '')
            try:
                file_data = open(path, 'rb').read()
                has_oodle = struct.pack('>I', COMPRESSED_BUFFER_MAGIC) in file_data
                has_zlib = struct.pack('<I', PACKAGE_FILE_TAG_LE) in file_data[1000:]
                if not has_oodle and not has_zlib:
                    continue
                # Quick check: must contain mesh-specific markers
                if b'Vertices' not in file_data and b'Triangles' not in file_data:
                    continue
                # Skip textures
                if name.startswith('T_'):
                    continue
            except Exception:
                continue

            obj_path = os.path.join(output_dir, name + ".obj")
            info = extract_mesh(path, obj_path)
            if info and info.get("extracted"):
                results["extracted"] += 1
                results["meshes"][name] = info
            elif info and info.get("error"):
                results["failed"] += 1

    return results


# ============================================================================
# Material Value Extractor — reads actual parameter values from export data
# ============================================================================

def extract_material_values(uasset_path: str) -> Optional[dict]:
    """Extract material parameter values from a MaterialInstance .uasset."""
    reader = UAssetReader(uasset_path)
    result = reader.parse()
    if not result:
        return None

    data = reader.data
    values = {
        "scalars": {},
        "vectors": {},
        "textures": {},
        "properties": {},
    }

    for exp in reader._exports:
        if exp["serial_size"] <= 0 or exp["serial_offset"] <= 0:
            continue

        offset = exp["serial_offset"]
        size = exp["serial_size"]
        if offset + size > len(data):
            continue

        chunk = data[offset:offset + size]

        # Read tagged properties from export data
        # Properties start at the beginning of the export chunk
        try:
            prop_reader = PropertyReader(chunk, reader._names, reader._imports, reader._exports)
            prop_reader.pos = 0
            props = prop_reader.read_properties()
            if props:
                values["properties"].update(props)
        except:
            pass

    # Post-process: extract values from property arrays
    for key, prop in values["properties"].items():
        val = prop.get("value")
        if not isinstance(val, list):
            continue
        for item in val:
            if isinstance(item, dict):
                pname = item.get("param", "")
                if pname and not pname.startswith("/Game/") and not pname.startswith("__"):
                    if "value" in item and isinstance(item["value"], (int, float)):
                        values["scalars"][pname] = item["value"]
                    elif "color" in item:
                        values["vectors"][pname] = item["color"]
                    elif "texture" in item and item["texture"]:
                        values["textures"][pname] = item["texture"]

                # TextureStreamingData has reliable texture names
                if "TextureName" in item:
                    tn = item["TextureName"]
                    if isinstance(tn, dict):
                        tn = tn.get("value", "")
                    if tn:
                        values["textures"][f"streaming_{tn}"] = tn

    # Extract parent material
    parent_prop = values["properties"].get("Parent", {})
    parent_val = parent_prop.get("value") if isinstance(parent_prop, dict) else None
    if parent_val:
        values["parent"] = parent_val

    # Extract BasePropertyOverrides
    bpo = values["properties"].get("BasePropertyOverrides", {})
    bpo_val = bpo.get("value") if isinstance(bpo, dict) else None
    if isinstance(bpo_val, dict):
        for bk, bv in bpo_val.items():
            if isinstance(bv, dict) and "value" in bv:
                v = bv["value"]
                if isinstance(v, (int, float)):
                    values["scalars"][bk] = v
                elif isinstance(v, bool):
                    values["scalars"][bk] = 1.0 if v else 0.0

    return values


# ============================================================================
# Main CLI
# ============================================================================

def main():
    if len(sys.argv) < 3:
        print("Usage:", file=sys.stderr)
        print("  uasset_extractor.py material <file.uasset>       - Extract material values", file=sys.stderr)
        print("  uasset_extractor.py texture <file.uasset> [out]  - Extract texture to PNG", file=sys.stderr)
        print("  uasset_extractor.py mesh <file.uasset> [out]     - Extract mesh to OBJ+GLB", file=sys.stderr)
        print("  uasset_extractor.py extract-textures <dir> <out> - Batch extract textures", file=sys.stderr)
        print("  uasset_extractor.py extract-meshes <dir> <out>   - Batch extract meshes", file=sys.stderr)
        print("  uasset_extractor.py scan <content_dir>           - Deep scan materials", file=sys.stderr)
        sys.exit(1)

    mode = sys.argv[1]
    target = sys.argv[2]

    if mode == "material":
        result = extract_material_values(target)
        print(json.dumps(result, indent=2, default=str))

    elif mode == "texture":
        out = sys.argv[3] if len(sys.argv) > 3 else target.replace('.uasset', '.png')
        result = extract_texture(target, out)
        print(json.dumps(result, indent=2, default=str))

    elif mode == "mesh":
        out = sys.argv[3] if len(sys.argv) > 3 else target.replace('.uasset', '.obj')
        result = extract_mesh(target, out)
        print(json.dumps(result, indent=2, default=str))

    elif mode == "extract-meshes":
        out_dir = sys.argv[3] if len(sys.argv) > 3 else os.path.join(target, "_extracted_meshes")
        result = extract_all_meshes(target, out_dir)
        print(json.dumps({k: v for k, v in result.items() if k != "meshes"}, indent=2))
        for name, info in result.get("meshes", {}).items():
            v = info.get("vertices", 0)
            t = info.get("triangles", 0)
            glb = " +GLB" if info.get("glb") else ""
            print(f"  OK: {name} ({v} verts, {t} tris){glb}")

    elif mode == "extract-textures":
        out_dir = sys.argv[3] if len(sys.argv) > 3 else os.path.join(target, "_extracted_textures")
        result = extract_all_textures(target, out_dir)
        print(json.dumps({k: v for k, v in result.items() if k != "textures"}, indent=2))
        for name, info in result["textures"].items():
            status = "OK" if info.get("extracted") else "FAIL"
            dims = f"{info.get('width', '?')}x{info.get('height', '?')}" if info.get('width') else ""
            print(f"  {status}: {name} {dims} {info.get('format', '')} {info.get('error', '')}")

    elif mode == "scan":
        # Deep scan: extract material values for all materials in project
        results = {}
        for root, dirs, files in os.walk(target):
            for f in files:
                if not f.endswith('.uasset'):
                    continue
                path = os.path.join(root, f)
                try:
                    reader = UAssetReader(path)
                    parsed = reader.parse()
                    if not parsed:
                        continue
                    if parsed.class_type in ("material", "material_instance"):
                        vals = extract_material_values(path)
                        if vals and (vals["scalars"] or vals["vectors"]):
                            name = f.replace(".uasset", "")
                            results[name] = vals
                    elif parsed.class_type == "texture":
                        info = extract_texture_info(path)
                        if info and info["width"] > 0:
                            name = f.replace(".uasset", "")
                            results[name] = info
                except:
                    continue

        print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
