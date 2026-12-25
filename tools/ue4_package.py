"""
Minimal reader for UE4 (LegacyFileVersion -7 and older) uncooked packages.

Reads the package summary, name / import / export tables and the tagged
properties at the start of an export. Field gating follows
FPackageFileSummary, FObjectExport, FObjectImport and FPropertyTag in UE4.

Returns None from UE4Package.open() for anything it does not understand
(UE5 packages, cooked/filtered packages), so callers can fall back.
"""
import struct

# EUnrealEngineObjectUE4Version values used for gating
VER_UE4_LOAD_FOR_EDITOR_GAME = 365
VER_UE4_STRUCT_GUID_IN_PROPERTY_TAG = 441
VER_UE4_SERIALIZE_TEXT_IN_PACKAGES = 459
VER_UE4_COOKED_ASSETS_IN_EDITOR_SUPPORT = 485
VER_UE4_PROPERTY_GUID_IN_PROPERTY_TAG = 503
VER_UE4_NAME_HASHES_SERIALIZED = 504
VER_UE4_PRELOAD_DEPENDENCIES_IN_COOKED_EXPORTS = 507
VER_UE4_TEMPLATE_INDEX_IN_COOKED_EXPORTS = 508
VER_UE4_64BIT_EXPORTMAP_SERIALSIZES = 511
VER_UE4_ADDED_PACKAGE_SUMMARY_LOCALIZATION_ID = 516

PKG_FILTER_EDITOR_ONLY = 0x80000000
PACKAGE_FILE_TAG = 0x9E2A83C1


class UE4Package:
    def __init__(self, data: bytes):
        self.data = data
        self.names = []
        self.imports = []   # dicts: class_package, class_name, outer, name
        self.exports = []   # dicts: class_index, outer, name, serial_size, serial_offset
        self.ver = 0

    # ------------------------------------------------------------------ open
    @classmethod
    def open(cls, path_or_data):
        data = path_or_data
        if isinstance(path_or_data, str):
            with open(path_or_data, 'rb') as f:
                data = f.read()
        pkg = cls(data)
        try:
            if not pkg._parse():
                return None
        except (struct.error, IndexError, UnicodeDecodeError):
            return None
        return pkg

    def _parse(self) -> bool:
        d = self.data
        if len(d) < 64 or struct.unpack_from('<I', d, 0)[0] != PACKAGE_FILE_TAG:
            return False
        p = 4
        legacy = self._i32(p); p += 4
        if legacy < -7 or legacy > -2:
            return False  # UE5 (-8) or very old format
        if legacy != -4:
            p += 4  # LegacyUE3Version
        self.ver = self._i32(p); p += 4
        p += 4  # licensee version
        if self.ver == 0:
            return False  # unversioned (cooked) package
        n_custom = self._i32(p); p += 4
        p += n_custom * (20 if legacy <= -3 else 8)
        p += 4  # TotalHeaderSize
        _, p = self._fstring(p)  # FolderName
        flags = self._u32(p); p += 4
        if flags & PKG_FILTER_EDITOR_ONLY:
            return False
        name_count, name_off = self._i32(p), self._i32(p + 4); p += 8
        if self.ver >= VER_UE4_ADDED_PACKAGE_SUMMARY_LOCALIZATION_ID:
            _, p = self._fstring(p)
        if self.ver >= VER_UE4_SERIALIZE_TEXT_IN_PACKAGES:
            p += 8
        exp_count, exp_off, imp_count, imp_off = struct.unpack_from('<4i', d, p)

        if not (0 < name_count < 1_000_000 and 0 <= exp_count < 100_000 and 0 <= imp_count < 100_000):
            return False

        p = name_off
        for _ in range(name_count):
            s, p = self._fstring(p)
            if self.ver >= VER_UE4_NAME_HASHES_SERIALIZED:
                p += 4
            self.names.append(s)

        p = imp_off
        for _ in range(imp_count):
            cp, p = self._fname(p)
            cn, p = self._fname(p)
            outer = self._i32(p); p += 4
            on, p = self._fname(p)
            self.imports.append({"class_package": cp, "class_name": cn, "outer": outer, "name": on})

        p = exp_off
        for _ in range(exp_count):
            cls_idx, _super = struct.unpack_from('<2i', d, p); p += 8
            if self.ver >= VER_UE4_TEMPLATE_INDEX_IN_COOKED_EXPORTS:
                p += 4
            outer = self._i32(p); p += 4
            on, p = self._fname(p)
            p += 4  # ObjectFlags
            if self.ver >= VER_UE4_64BIT_EXPORTMAP_SERIALSIZES:
                size, off = struct.unpack_from('<2q', d, p); p += 16
            else:
                size, off = struct.unpack_from('<2i', d, p); p += 8
            p += 12 + 16 + 4  # bForcedExport, bNotForClient, bNotForServer, PackageGuid, PackageFlags
            if self.ver >= VER_UE4_LOAD_FOR_EDITOR_GAME:
                p += 4
            if self.ver >= VER_UE4_COOKED_ASSETS_IN_EDITOR_SUPPORT:
                p += 4
            if self.ver >= VER_UE4_PRELOAD_DEPENDENCIES_IN_COOKED_EXPORTS:
                p += 20
            if not (0 <= off <= len(d) and 0 <= size <= len(d) - off):
                return False
            self.exports.append({"class_index": cls_idx, "outer": outer, "name": on,
                                 "serial_size": size, "serial_offset": off})
        return True

    # --------------------------------------------------------------- helpers
    def _i32(self, p):
        return struct.unpack_from('<i', self.data, p)[0]

    def _u32(self, p):
        return struct.unpack_from('<I', self.data, p)[0]

    def _fstring(self, p):
        n = self._i32(p); p += 4
        if n == 0:
            return '', p
        if n < 0:
            s = self.data[p:p - 2 * n].decode('utf-16-le'); p += -2 * n
        else:
            s = self.data[p:p + n].decode('latin-1'); p += n
        return s.rstrip('\0'), p

    def _fname(self, p):
        idx, num = struct.unpack_from('<2i', self.data, p)
        if not 0 <= idx < len(self.names):
            raise IndexError(f"bad FName index {idx}")
        s = self.names[idx]
        return (f"{s}_{num - 1}" if num else s), p + 8

    def object_name(self, index: int) -> str:
        """Name of an FPackageIndex (negative = import, positive = export)."""
        if index < 0:
            return self.imports[-index - 1]["name"]
        if index > 0:
            return self.exports[index - 1]["name"]
        return ""

    def class_name(self, export: dict) -> str:
        return self.object_name(export["class_index"])

    def find_export(self, class_name: str):
        for e in self.exports:
            if self.class_name(e) == class_name:
                return e
        return None

    def import_path(self, imp: dict) -> str:
        """Full object path of an import, e.g. /Game/Foo/Bar.Bar"""
        parts = [imp["name"]]
        outer = imp["outer"]
        while outer < 0:
            o = self.imports[-outer - 1]
            parts.append(o["name"])
            outer = o["outer"]
        parts.reverse()
        return parts[0] + ('.' + '.'.join(parts[1:]) if len(parts) > 1 else '')

    def imports_of_class(self, class_name: str):
        return [self.import_path(i) for i in self.imports if i["class_name"] == class_name]

    # ----------------------------------------------------- tagged properties
    def read_tags(self, p: int):
        """Read FPropertyTags until "None". Returns (props, end_pos).

        props maps name -> {"type", "size", "value_offset", "struct", "inner", "bool"}.
        """
        props = {}
        d = self.data
        while True:
            name, p = self._fname(p)
            if name == 'None':
                return props, p
            typ, p = self._fname(p)
            size, arr_idx = struct.unpack_from('<2i', d, p); p += 8
            tag = {"type": typ, "size": size, "array_index": arr_idx}
            if typ == 'StructProperty':
                tag["struct"], p = self._fname(p)
                if self.ver >= VER_UE4_STRUCT_GUID_IN_PROPERTY_TAG:
                    p += 16
            elif typ == 'BoolProperty':
                tag["bool"] = bool(d[p]); p += 1
            elif typ in ('ByteProperty', 'EnumProperty'):
                tag["enum"], p = self._fname(p)
            elif typ in ('ArrayProperty', 'SetProperty'):
                tag["inner"], p = self._fname(p)
            elif typ == 'MapProperty':
                tag["inner"], p = self._fname(p)
                tag["value"], p = self._fname(p)
            if self.ver >= VER_UE4_PROPERTY_GUID_IN_PROPERTY_TAG:
                has_guid = d[p]; p += 1
                if has_guid:
                    p += 16
            tag["value_offset"] = p
            key = name if arr_idx == 0 else f"{name}[{arr_idx}]"
            props[key] = tag
            p += size

    def prop_int(self, props, name, default=None):
        t = props.get(name)
        if t and t["type"] == 'IntProperty':
            return self._i32(t["value_offset"])
        return default

    def prop_float(self, props, name, default=None):
        t = props.get(name)
        if t and t["type"] == 'FloatProperty':
            return struct.unpack_from('<f', self.data, t["value_offset"])[0]
        return default

    def prop_name_array(self, props, name):
        t = props.get(name)
        if not t or t["type"] != 'ArrayProperty' or t.get("inner") != 'NameProperty':
            return None
        p = t["value_offset"]
        n = self._i32(p); p += 4
        out = []
        for _ in range(n):
            s, p = self._fname(p)
            out.append(s)
        return out

    def prop_struct_array(self, props, name):
        """ArrayProperty of tagged structs -> list of props dicts."""
        t = props.get(name)
        if not t or t["type"] != 'ArrayProperty' or t.get("inner") != 'StructProperty':
            return None
        p = t["value_offset"]
        n = self._i32(p); p += 4
        # Inner FPropertyTag describing the element struct
        _, p = self._fname(p)
        _, p = self._fname(p)
        p += 8
        _, p = self._fname(p)
        if self.ver >= VER_UE4_STRUCT_GUID_IN_PROPERTY_TAG:
            p += 16
        if self.ver >= VER_UE4_PROPERTY_GUID_IN_PROPERTY_TAG:
            has_guid = self.data[p]; p += 1
            if has_guid:
                p += 16
        out = []
        for _ in range(n):
            elem, p = self.read_tags(p)
            out.append(elem)
        return out
