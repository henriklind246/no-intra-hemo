"""Minimal writers of VTK XML files (ParaView), without the vtk package.

``write_vtu`` writes an unstructured grid of tetrahedra, ``write_vtp`` a
polygon dataset (triangles and/or vertices), ``write_pvd`` a collection that
ParaView opens as one time series. Arrays go into the file's appended data
section as raw little-endian bytes, each after a UInt64 byte count
(``header_type="UInt64"``), which every VTK and ParaView since 6.x reads.

Point data: a dict of name -> array (N,) or (N, c); floats are written as
Float32, integers and booleans keep a fitting integer type. The first vector
array (c = 3) is marked as the active vectors, the first scalar array as the
active scalars.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple
from xml.sax.saxutils import quoteattr

import numpy as np

VTK_VERTEX = 1
VTK_TRIANGLE = 5
VTK_TETRA = 10

_TYPES = {
    np.dtype("<f4"): "Float32", np.dtype("<f8"): "Float64",
    np.dtype("<i1"): "Int8", np.dtype("<u1"): "UInt8",
    np.dtype("<i4"): "Int32", np.dtype("<u4"): "UInt32",
    np.dtype("<i8"): "Int64", np.dtype("<u8"): "UInt64",
}


def _as_vtk_array(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    if a.dtype == bool:
        a = a.astype(np.uint8)
    elif np.issubdtype(a.dtype, np.floating):
        a = a.astype("<f4")
    elif np.issubdtype(a.dtype, np.integer):
        a = a.astype(a.dtype.newbyteorder("<"))
    else:
        raise TypeError(f"cannot write {a.dtype} arrays")
    return np.ascontiguousarray(a)


def _index_array(a: np.ndarray, n_max: int) -> np.ndarray:
    """Connectivity and offsets as Int32 when they fit (half the file size), else Int64."""
    return np.ascontiguousarray(np.asarray(a), dtype="<i4" if n_max < 2**31 else "<i8")


class _Appended:
    """Collects arrays for the appended-data section and their DataArray tags."""

    def __init__(self):
        self.blocks: List[np.ndarray] = []
        self.offset = 0

    def tag(self, a: np.ndarray, name: Optional[str] = None, components: Optional[int] = None) -> str:
        a = np.ascontiguousarray(a)
        typ = _TYPES[a.dtype]
        attrs = f'type="{typ}"'
        if name is not None:
            attrs += f" Name={quoteattr(name)}"
        if components is not None:
            attrs += f' NumberOfComponents="{components}"'
        attrs += f' format="appended" offset="{self.offset}"'
        self.blocks.append(a)
        self.offset += 8 + a.nbytes
        return f"<DataArray {attrs}/>"

    def write(self, f) -> None:
        f.write(b'  <AppendedData encoding="raw">\n   _')
        for a in self.blocks:
            f.write(np.uint64(a.nbytes).astype("<u8").tobytes())
            f.write(a.tobytes(order="C"))
        f.write(b"\n  </AppendedData>\n</VTKFile>\n")


def _point_data(app: _Appended, n: int, point_data: Optional[Mapping[str, np.ndarray]]) -> str:
    if not point_data:
        return "      <PointData/>\n"
    tags, active = [], {}
    for name, values in point_data.items():
        v = _as_vtk_array(values)
        if v.shape[0] != n or v.ndim > 2:
            raise ValueError(f"point data {name!r} has shape {v.shape}, expected ({n},) or ({n}, c)")
        c = 1 if v.ndim == 1 else v.shape[1]
        if c == 3:
            active.setdefault("Vectors", name)
        elif c == 1:
            active.setdefault("Scalars", name)
        tags.append("        " + app.tag(v, name, c))
    attrs = "".join(f" {k}={quoteattr(v)}" for k, v in active.items())
    return f"      <PointData{attrs}>\n" + "\n".join(tags) + "\n      </PointData>\n"


def _points(app: _Appended, points: np.ndarray) -> Tuple[int, str]:
    p = np.asarray(points)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f"points must be (N, 3), not {p.shape}")
    p = np.ascontiguousarray(p, dtype="<f8" if p.dtype == np.float64 else "<f4")
    return len(p), f"      <Points>\n        {app.tag(p, components=3)}\n      </Points>\n"


def _cells(app: _Appended, section: str, cells: np.ndarray, n_points: int) -> str:
    cells = np.asarray(cells)
    k = cells.shape[1]
    conn = _index_array(cells.reshape(-1), n_points)
    offsets = _index_array(np.arange(1, len(cells) + 1, dtype=np.int64) * k, len(cells) * k + 1)
    return (f"      <{section}>\n        {app.tag(conn, 'connectivity')}\n        {app.tag(offsets, 'offsets')}\n"
            f"      </{section}>\n")


def _write(path: Path, kind: str, piece_attrs: str, body: str, app: _Appended) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    head = (f'<?xml version="1.0"?>\n<VTKFile type="{kind}" version="1.0" byte_order="LittleEndian" '
            f'header_type="UInt64">\n  <{kind}>\n    <Piece {piece_attrs}>\n{body}    </Piece>\n  </{kind}>\n')
    with open(tmp, "wb") as f:
        f.write(head.encode())
        app.write(f)
    os.replace(tmp, path)
    return path


def write_vtu(path: Path, points: np.ndarray, tetrahedra: np.ndarray,
              point_data: Optional[Mapping[str, np.ndarray]] = None) -> Path:
    """Unstructured grid of tetrahedra (M, 4) on ``points`` (N, 3), with per-point arrays."""
    app = _Appended()
    tets = np.asarray(tetrahedra)
    if tets.ndim != 2 or tets.shape[1] != 4:
        raise ValueError(f"tetrahedra must be (M, 4), not {tets.shape}")
    n, pts = _points(app, points)
    if len(tets) and (tets.min() < 0 or tets.max() >= n):
        raise ValueError("tetrahedra refer to points that do not exist")
    body = _point_data(app, n, point_data) + "      <CellData/>\n" + pts
    cells = _cells(app, "Cells", tets, n)
    types = app.tag(np.full(len(tets), VTK_TETRA, dtype="<u1"), "types")
    body += cells.replace("      </Cells>\n", f"        {types}\n      </Cells>\n")
    return _write(path, "UnstructuredGrid", f'NumberOfPoints="{n}" NumberOfCells="{len(tets)}"', body, app)


def write_vtp(path: Path, points: np.ndarray, *, triangles: Optional[np.ndarray] = None, vertices: bool = False,
              point_data: Optional[Mapping[str, np.ndarray]] = None) -> Path:
    """Polygon data: ``triangles`` (F, 3) on ``points``, and/or one vertex cell per point (``vertices``,
    for a point set such as streamline seeds)."""
    app = _Appended()
    n, pts = _points(app, points)
    body = _point_data(app, n, point_data) + "      <CellData/>\n" + pts
    nv = n if vertices else 0
    nt = 0 if triangles is None else len(triangles)
    if vertices:
        body += _cells(app, "Verts", np.arange(n).reshape(-1, 1), n)
    if triangles is not None:
        tri = np.asarray(triangles)
        if tri.ndim != 2 or tri.shape[1] != 3 or (len(tri) and (tri.min() < 0 or tri.max() >= n)):
            raise ValueError("triangles must be (F, 3) indices of existing points")
        body += _cells(app, "Polys", tri, n)
    attrs = (f'NumberOfPoints="{n}" NumberOfVerts="{nv}" NumberOfLines="0" NumberOfStrips="0" '
             f'NumberOfPolys="{nt}"')
    return _write(path, "PolyData", attrs, body, app)


def write_pvd(path: Path, entries: Sequence[Tuple[float, str]]) -> Path:
    """A collection of (time, file name relative to ``path``): ParaView opens it as one time series."""
    path = Path(path)
    rows = "\n".join(f'    <DataSet timestep="{t:g}" group="" part="0" file={quoteattr(f)}/>' for t, f in entries)
    path.write_text('<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n'
                    f"  <Collection>\n{rows}\n  </Collection>\n</VTKFile>\n")
    return path


def read_vtk_xml(path: Path) -> Dict[str, np.ndarray]:
    """Read back a file written here: {"Points": ..., "<section>/<name>": ..., "PointData/<name>": ...}.
    For tests and quick checks; it understands only this module's raw appended layout."""
    import xml.etree.ElementTree as ET

    raw = Path(path).read_bytes()
    start = raw.index(b'<AppendedData encoding="raw">')
    data = raw[raw.index(b"_", start) + 1:]
    root = ET.fromstring(raw[:start] + b"</VTKFile>")
    inverse = {v: k for k, v in _TYPES.items()}
    out = {}
    piece = root[0][0]
    for section in piece:
        for da in section.iter("DataArray"):
            off = int(da.get("offset"))
            nbytes = int(np.frombuffer(data[off:off + 8], dtype="<u8")[0])
            a = np.frombuffer(data[off + 8:off + 8 + nbytes], dtype=inverse[da.get("type")])
            c = int(da.get("NumberOfComponents", "1"))
            key = section.tag if da.get("Name") is None else f"{section.tag}/{da.get('Name')}"
            out[key] = a.reshape(-1, c) if c > 1 else a
    out["_attrs"] = dict(piece.attrib)
    return out
