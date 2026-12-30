import math
import os
import re
import shutil
import uuid
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .elmer_config import ElmerConfig, ElmerConfigurationError, get_elmer_working_dir, require_elmer_config
from .elmer_service import run_elmer_grid, run_elmergui_mesh_conversion

# Elmer element code -> (dimension, label)
ELMER_ELEMENT_INFO: Dict[int, Tuple[int, str]] = {
    101: (0, "Point"),
    202: (1, "2-Node Line"),
    203: (1, "3-Node Line"),
    303: (2, "3-Node Triangle"),
    306: (2, "6-Node Triangle"),
    404: (2, "4-Node Quad"),
    408: (2, "8-Node Quad"),
    409: (2, "9-Node Quad"),
    504: (3, "4-Node Tetrahedron"),
    510: (3, "10-Node Tetrahedron"),
    605: (3, "5-Node Pyramid"),
    613: (3, "13-Node Pyramid"),
    706: (3, "6-Node Prism"),
    715: (3, "15-Node Prism"),
    808: (3, "8-Node Hexahedron"),
    820: (3, "20-Node Hexahedron"),
    827: (3, "27-Node Hexahedron"),
}

# Formats convertible directly via ElmerGrid (format code, description)
ELMERGRID_FORMAT_MAP: Dict[str, Tuple[int, str]] = {
    ".grd": (1, "ElmerGrid Input (.grd)"),
    ".ansys": (4, "Ansys Input (.ansys)"),
    ".inp": (5, "Abaqus Input (.inp)"),
    ".fil": (6, "Abaqus Output (.fil)"),
    ".fdneut": (7, "Gambit/FIDAP Neutral (.FDNEUT)"),
    ".unv": (8, "Ideas Universal (.unv)"),
    ".mphtxt": (9, "COMSOL Multiphysics (.mphtxt)"),
    ".dat": (10, "Fieldview (.dat)"),
    ".mesh": (12, "Medit 3D Mesh (.mesh)"),
    ".msh": (14, "Gmsh Mesh (.msh)"),
}

# Surface / CAD formats requiring 3D volume meshing via ElmerGUI (Netgen/OpenCascade)
CAD_SURFACE_FORMAT_MAP: Dict[str, str] = {
    ".stl": "STL Surface Mesh (.stl)",
    ".step": "STEP CAD Geometry (.step)",
    ".stp": "STEP CAD Geometry (.stp)",
    ".iges": "IGES CAD Geometry (.iges)",
    ".igs": "IGES CAD Geometry (.igs)",
    ".brep": "OpenCascade BREP (.brep)",
    ".off": "OFF Surface Mesh (.off)",
    ".ply": "PLY Surface Mesh (.ply)",
    ".smesh": "TetGen Surface Mesh (.smesh)",
    ".poly": "TetGen Poly (.poly)",
}

UPLOADED_MESHES_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploaded_meshes")


class MeshValidationError(ValueError):
    """Raised when an uploaded mesh fails format, 3D volume, or connectivity checks."""


@dataclass
class MeshBodySummary:
    body_id: int
    element_count: int
    element_types: List[str]
    centroid: Tuple[float, float, float]
    bbox_min: Tuple[float, float, float]
    bbox_max: Tuple[float, float, float]
    suggested_role: str


@dataclass
class MeshBoundarySummary:
    boundary_id: int
    face_count: int
    area_m2: float
    centroid: Tuple[float, float, float]
    avg_normal: Tuple[float, float, float]
    suggested_role: str


@dataclass
class ProcessedMeshInfo:
    mesh_id: str
    original_filename: str
    source_format: str
    conversion_method: str
    original_path: str
    elmer_mesh_dir: str
    nodes: int
    elements: int
    boundary_elements: int
    volume_element_count: int
    surface_only_element_count: int
    is_valid_3d_volume: bool
    connected_components: int
    connectivity_ok: bool
    bbox_min: Tuple[float, float, float]
    bbox_max: Tuple[float, float, float]
    dimensions_m: Tuple[float, float, float]
    bodies: List[MeshBodySummary] = field(default_factory=list)
    boundaries: List[MeshBoundarySummary] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def get_uploaded_meshes_root() -> str:
    os.makedirs(UPLOADED_MESHES_ROOT, exist_ok=True)
    return UPLOADED_MESHES_ROOT


def _detect_msh_subtype(file_path: str) -> Tuple[int, str]:
    """Distinguishes Gmsh .msh (format 14) from GID .msh (format 13)."""
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        head = f.read(4096)
    if "$MeshFormat" in head or "$Nodes" in head:
        return 14, "Gmsh Mesh (.msh)"
    if "MESH" in head.upper() and ("dimension" in head.lower() or "Coordinates" in head):
        return 13, "GID Mesh (.msh)"
    return 14, "Gmsh Mesh (.msh)"


def _parse_elmer_mesh_geometry(mesh_dir: str) -> Dict[str, Any]:
    """
    Parses Elmer native mesh files (mesh.header, mesh.nodes, mesh.elements, mesh.boundary),
    validating 3D volume elements, node connectivity, bounding box, and body/boundary summaries.
    """
    header_path = os.path.join(mesh_dir, "mesh.header")
    nodes_path = os.path.join(mesh_dir, "mesh.nodes")
    elems_path = os.path.join(mesh_dir, "mesh.elements")
    bnd_path = os.path.join(mesh_dir, "mesh.boundary")

    for req_file in (header_path, nodes_path, elems_path, bnd_path):
        if not os.path.isfile(req_file):
            raise MeshValidationError(f"Missing required Elmer mesh file: {os.path.basename(req_file)}")

    with open(header_path, "r", encoding="utf-8") as hf:
        header_first = hf.readline().strip().split()
        if len(header_first) < 3:
            raise MeshValidationError("Invalid mesh.header format.")
        hdr_nodes, hdr_elems, hdr_bnds = int(header_first[0]), int(header_first[1]), int(header_first[2])

    nodes: Dict[int, Tuple[float, float, float]] = {}
    with open(nodes_path, "r", encoding="utf-8") as nf:
        for line in nf:
            parts = line.strip().split()
            if len(parts) >= 5:
                nid = int(parts[0])
                x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
                if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                    raise MeshValidationError(f"Non-finite coordinate at node {nid}.")
                nodes[nid] = (x, y, z)

    if not nodes:
        raise MeshValidationError("Elmer mesh contains zero nodes.")

    xs = [c[0] for c in nodes.values()]
    ys = [c[1] for c in nodes.values()]
    zs = [c[2] for c in nodes.values()]
    bbox_min = (min(xs), min(ys), min(zs))
    bbox_max = (max(xs), max(ys), max(zs))
    dims = (
        round(bbox_max[0] - bbox_min[0], 4),
        round(bbox_max[1] - bbox_min[1], 4),
        round(bbox_max[2] - bbox_min[2], 4),
    )

    body_counts: Dict[int, int] = Counter()
    body_types: Dict[int, set] = defaultdict(set)
    body_coords: Dict[int, List[Tuple[float, float, float]]] = defaultdict(list)
    vol_count = 0
    non_vol_count = 0
    missing_nodes = 0

    # Union-Find for connected components across elements
    parent: Dict[int, int] = {}

    def _find(a: int) -> int:
        while parent.get(a, a) != a:
            parent[a] = parent.get(parent[a], parent[a])
            a = parent[a]
        return a

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    with open(elems_path, "r", encoding="utf-8") as ef:
        for line in ef:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            body_id = int(parts[1])
            el_code = int(parts[2])
            nids = [int(n) for n in parts[3:]]
            dim, el_label = ELMER_ELEMENT_INFO.get(el_code, (0, f"Code {el_code}"))
            if dim == 3:
                vol_count += 1
            else:
                non_vol_count += 1

            valid_pts: List[Tuple[float, float, float]] = []
            for nid in nids:
                pt = nodes.get(nid)
                if pt is None:
                    missing_nodes += 1
                else:
                    valid_pts.append(pt)
                    parent.setdefault(nid, nid)

            if len(nids) >= 2 and missing_nodes == 0:
                base = nids[0]
                for nid in nids[1:]:
                    _union(base, nid)

            if valid_pts:
                cx = sum(p[0] for p in valid_pts) / len(valid_pts)
                cy = sum(p[1] for p in valid_pts) / len(valid_pts)
                cz = sum(p[2] for p in valid_pts) / len(valid_pts)
                body_counts[body_id] += 1
                body_types[body_id].add(el_label)
                body_coords[body_id].append((cx, cy, cz))

    if missing_nodes > 0:
        raise MeshValidationError(f"Mesh connectivity error: {missing_nodes} element node references missing from mesh.nodes.")

    if vol_count == 0:
        raise MeshValidationError(
            "Uploaded mesh contains no 3D volume elements (only 2D/surface or 1D elements). "
            "Elmer HeatSolve requires a 3D volume mesh (tetrahedra 504, prisms 706, pyramids 605, or hexahedra 808). "
            "Upload a 3D .msh/.unv/.mesh volume mesh or a watertight .stl/.step CAD file so ElmerGUI can generate volume elements."
        )

    comp_roots = {_find(nid) for nid in parent}
    connected_components = max(1, len(comp_roots))

    # Summarize bodies
    cx_all = 0.5 * (bbox_min[0] + bbox_max[0])
    cy_all = 0.5 * (bbox_min[1] + bbox_max[1])
    cz_all = 0.5 * (bbox_min[2] + bbox_max[2])
    span_y = max(1e-6, bbox_max[1] - bbox_min[1])
    span_z = max(1e-6, bbox_max[2] - bbox_min[2])

    bodies: List[MeshBodySummary] = []
    for bid in sorted(body_counts):
        pts = body_coords[bid]
        b_cx = sum(p[0] for p in pts) / len(pts)
        b_cy = sum(p[1] for p in pts) / len(pts)
        b_cz = sum(p[2] for p in pts) / len(pts)
        b_min = (min(p[0] for p in pts), min(p[1] for p in pts), min(p[2] for p in pts))
        b_max = (max(p[0] for p in pts), max(p[1] for p in pts), max(p[2] for p in pts))

        if len(body_counts) == 1:
            role = "wall"
        elif b_cy > bbox_min[1] + 0.78 * span_y or b_cz > bbox_min[2] + 0.80 * span_z and span_z > 0.5:
            role = "roof" if b_cy > bbox_min[1] + 0.75 * span_y else "wall"
        elif b_cy < bbox_min[1] + 0.15 * span_y:
            role = "floor"
        else:
            role = "wall"

        bodies.append(
            MeshBodySummary(
                body_id=bid,
                element_count=body_counts[bid],
                element_types=sorted(body_types[bid]),
                centroid=(round(b_cx, 4), round(b_cy, 4), round(b_cz, 4)),
                bbox_min=(round(b_min[0], 4), round(b_min[1], 4), round(b_min[2], 4)),
                bbox_max=(round(b_max[0], 4), round(b_max[1], 4), round(b_max[2], 4)),
                suggested_role=role,
            )
        )

    # Summarize boundaries
    bnd_faces: Dict[int, int] = Counter()
    bnd_areas: Dict[int, float] = defaultdict(float)
    bnd_centroids: Dict[int, List[Tuple[float, float, float, float]]] = defaultdict(list)
    bnd_normals: Dict[int, List[Tuple[float, float, float, float]]] = defaultdict(list)

    with open(bnd_path, "r", encoding="utf-8") as bf:
        for line in bf:
            parts = line.strip().split()
            if len(parts) < 8:
                continue
            btype = int(parts[1])
            el_code = int(parts[4])
            nids = [int(n) for n in parts[5:]]
            pts = [nodes[n] for n in nids if n in nodes]
            if len(pts) < 3:
                continue
            area, normal = _face_area_and_normal(pts, el_code)
            if area <= 1e-12:
                continue
            fcx = sum(p[0] for p in pts) / len(pts)
            fcy = sum(p[1] for p in pts) / len(pts)
            fcz = sum(p[2] for p in pts) / len(pts)
            out_dot = (fcx - cx_all) * normal[0] + (fcy - cy_all) * normal[1] + (fcz - cz_all) * normal[2]
            if out_dot < 0:
                normal = (-normal[0], -normal[1], -normal[2])
            bnd_faces[btype] += 1
            bnd_areas[btype] += area
            bnd_centroids[btype].append((fcx, fcy, fcz, area))
            bnd_normals[btype].append((normal[0], normal[1], normal[2], area))

    boundaries: List[MeshBoundarySummary] = []
    for btype in sorted(bnd_faces):
        tot_a = max(1e-9, bnd_areas[btype])
        bcx = sum(x * a for x, _, _, a in bnd_centroids[btype]) / tot_a
        bcy = sum(y * a for _, y, _, a in bnd_centroids[btype]) / tot_a
        bcz = sum(z * a for _, _, z, a in bnd_centroids[btype]) / tot_a
        nx = sum(nx_ * a for nx_, _, _, a in bnd_normals[btype]) / tot_a
        ny = sum(ny_ * a for _, ny_, _, a in bnd_normals[btype]) / tot_a
        nz = sum(nz_ * a for _, _, nz_, a in bnd_normals[btype]) / tot_a
        n_norm = math.sqrt(nx * nx + ny * ny + nz * nz)
        if n_norm > 1e-9:
            nx, ny, nz = nx / n_norm, ny / n_norm, nz / n_norm

        # Suggest thermal boundary role based on normal & elevation (Y-up or Z-up)
        # Check which axis looks vertical (if Y-span or Z-span)
        if ny > 0.65 or (nz > 0.75 and bcz > bbox_min[2] + 0.75 * span_z):
            s_role = "exterior_roof"
        elif ny < -0.65 or (nz < -0.75 and bcz < bbox_min[2] + 0.15 * span_z):
            s_role = "floor_ground"
        else:
            s_role = "exterior_wall"

        boundaries.append(
            MeshBoundarySummary(
                boundary_id=btype,
                face_count=bnd_faces[btype],
                area_m2=round(bnd_areas[btype], 4),
                centroid=(round(bcx, 4), round(bcy, 4), round(bcz, 4)),
                avg_normal=(round(nx, 3), round(ny, 3), round(nz, 3)),
                suggested_role=s_role,
            )
        )

    warnings: List[str] = []
    if non_vol_count > 0:
        warnings.append(f"mesh.elements includes {non_vol_count} non-3D elements alongside {vol_count} 3D volume elements.")
    if connected_components > 1:
        warnings.append(f"Mesh has {connected_components} disconnected volumetric components; verify thermal contact or body coupling.")
    if not boundaries:
        warnings.append("No boundary elements found in mesh.boundary; check surface physical groups.")

    return {
        "nodes": len(nodes) if len(nodes) == hdr_nodes else hdr_nodes,
        "elements": hdr_elems,
        "boundary_elements": hdr_bnds,
        "volume_element_count": vol_count,
        "surface_only_element_count": non_vol_count,
        "is_valid_3d_volume": vol_count > 0,
        "connected_components": connected_components,
        "connectivity_ok": missing_nodes == 0,
        "bbox_min": tuple(round(v, 4) for v in bbox_min),
        "bbox_max": tuple(round(v, 4) for v in bbox_max),
        "dimensions_m": dims,
        "bodies": bodies,
        "boundaries": boundaries,
        "warnings": warnings,
    }


def _face_area_and_normal(pts: List[Tuple[float, float, float]], el_code: int = 0) -> Tuple[float, Tuple[float, float, float]]:
    if el_code in (404, 408, 409) or len(pts) in (4, 8, 9):
        p0, p1, p2, p3 = pts[0], pts[1], pts[2], pts[3]
        v1 = (p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2])
        v2 = (p3[0] - p1[0], p3[1] - p1[1], p3[2] - p1[2])
        cx = v1[1] * v2[2] - v1[2] * v2[1]
        cy = v1[2] * v2[0] - v1[0] * v2[2]
        cz = v1[0] * v2[1] - v1[1] * v2[0]
        norm = math.sqrt(cx * cx + cy * cy + cz * cz)
        if norm <= 1e-12:
            return 0.0, (0.0, 0.0, 0.0)
        return 0.5 * norm, (cx / norm, cy / norm, cz / norm)

    # Triangle (303, 306) or fallback first 3 vertices
    p0, p1, p2 = pts[0], pts[1], pts[2]
    v1 = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
    v2 = (p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2])
    cx = v1[1] * v2[2] - v1[2] * v2[1]
    cy = v1[2] * v2[0] - v1[0] * v2[2]
    cz = v1[0] * v2[1] - v1[1] * v2[0]
    norm = math.sqrt(cx * cx + cy * cy + cz * cz)
    if norm <= 1e-12:
        return 0.0, (0.0, 0.0, 0.0)
    return 0.5 * norm, (cx / norm, cy / norm, cz / norm)


def _find_elmer_native_dir(root_dir: str) -> Optional[str]:
    required = {"mesh.header", "mesh.nodes", "mesh.elements", "mesh.boundary"}
    for dirpath, _, filenames in os.walk(root_dir):
        if required.issubset(set(filenames)):
            return dirpath
    return None


def _try_extract_zip(zip_path: str, extract_dir: str) -> Optional[str]:
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            norm = os.path.normpath(member)
            if norm.startswith("..") or os.path.isabs(norm):
                raise MeshValidationError("Unsafe path in uploaded mesh zip archive.")
        zf.extractall(extract_dir)
    return _find_elmer_native_dir(extract_dir)


def process_uploaded_3d_mesh(
    *,
    filename: str,
    file_bytes: Optional[bytes] = None,
    source_local_path: Optional[str] = None,
    mesh_id: Optional[str] = None,
    tet_quality: float = 1.4,
    config: Optional[ElmerConfig] = None,
) -> ProcessedMeshInfo:
    """
    Processes an uploaded 3D building/shelter mesh file (or local mesh file/folder),
    preserves the original uploaded artifact, converts it to Elmer mesh format via
    ElmerGrid or ElmerGUI (for watertight STL/STEP/CAD), validates 3D volume elements
    and connectivity, and returns body & boundary summaries.
    """
    cfg = config or require_elmer_config()
    mesh_id = mesh_id or f"mesh_{uuid.uuid4().hex[:12]}"
    mesh_root = os.path.join(get_uploaded_meshes_root(), mesh_id)
    orig_dir = os.path.join(mesh_root, "original")
    elmer_dir = os.path.join(mesh_root, "elmer_mesh")
    os.makedirs(orig_dir, exist_ok=True)

    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", os.path.basename(filename or "mesh"))
    if not safe_name:
        safe_name = "uploaded_mesh"

    # Case A: Local Elmer mesh directory passed directly
    if source_local_path and os.path.isdir(source_local_path):
        native_dir = _find_elmer_native_dir(source_local_path)
        if not native_dir:
            raise MeshValidationError(
                f"Directory '{source_local_path}' does not contain Elmer mesh files "
                "(mesh.header, mesh.nodes, mesh.elements, mesh.boundary)."
            )
        shutil.copytree(native_dir, orig_dir, dirs_exist_ok=True)
        shutil.copytree(native_dir, elmer_dir, dirs_exist_ok=True)
        parsed = _parse_elmer_mesh_geometry(elmer_dir)
        return ProcessedMeshInfo(
            mesh_id=mesh_id,
            original_filename=os.path.basename(os.path.abspath(source_local_path)),
            source_format="Elmer Native Mesh Folder (mesh.*)",
            conversion_method="direct_elmer_native",
            original_path=orig_dir,
            elmer_mesh_dir=elmer_dir,
            **parsed,
        )

    # Save or copy original file without altering it
    orig_file_path = os.path.join(orig_dir, safe_name)
    if file_bytes is not None:
        if not file_bytes:
            raise MeshValidationError("Uploaded mesh file is empty.")
        with open(orig_file_path, "wb") as f:
            f.write(file_bytes)
    elif source_local_path and os.path.isfile(source_local_path):
        shutil.copy2(source_local_path, orig_file_path)
    else:
        raise MeshValidationError("No mesh file bytes or valid local mesh path provided.")

    lower = safe_name.lower()
    ext = os.path.splitext(lower)[1]

    # Case B: ZIP archive (either Elmer mesh.* folder or single supported mesh file)
    if ext == ".zip":
        extract_dir = os.path.join(mesh_root, "extracted")
        os.makedirs(extract_dir, exist_ok=True)
        native_dir = _try_extract_zip(orig_file_path, extract_dir)
        if native_dir:
            shutil.copytree(native_dir, elmer_dir, dirs_exist_ok=True)
            parsed = _parse_elmer_mesh_geometry(elmer_dir)
            return ProcessedMeshInfo(
                mesh_id=mesh_id,
                original_filename=safe_name,
                source_format="Elmer Native Mesh Archive (.zip)",
                conversion_method="zip_elmer_native",
                original_path=orig_file_path,
                elmer_mesh_dir=elmer_dir,
                **parsed,
            )
        # Check if zip contains a single .msh / .unv / .mesh / .grd / .stl / .step
        candidates = []
        for dp, _, fns in os.walk(extract_dir):
            for fn in fns:
                fext = os.path.splitext(fn.lower())[1]
                if fext in ELMERGRID_FORMAT_MAP or fext in CAD_SURFACE_FORMAT_MAP:
                    candidates.append(os.path.join(dp, fn))
        if len(candidates) == 1:
            orig_file_path = candidates[0]
            safe_name = os.path.basename(orig_file_path)
            lower = safe_name.lower()
            ext = os.path.splitext(lower)[1]
        else:
            raise MeshValidationError(
                "Uploaded .zip must contain an Elmer mesh folder (mesh.header, mesh.nodes, mesh.elements, mesh.boundary) "
                "or a single supported mesh file (.msh, .mesh, .unv, .grd, .stl, .step)."
            )

    # Case C: Direct ElmerGrid supported FEM formats (.msh, .mesh, .unv, .grd, .mphtxt, .fdneut, .inp, .ansys)
    if ext in ELMERGRID_FORMAT_MAP:
        if ext == ".msh":
            fmt_code, fmt_label = _detect_msh_subtype(orig_file_path)
        else:
            fmt_code, fmt_label = ELMERGRID_FORMAT_MAP[ext]

        work_conv = os.path.join(mesh_root, "conv_work")
        os.makedirs(work_conv, exist_ok=True)
        work_input = os.path.join(work_conv, safe_name)
        shutil.copy2(orig_file_path, work_input)

        run_elmer_grid(
            grd_filename=safe_name,
            mesh_out_dir="elmer_out",
            work_dir=work_conv,
            config=cfg,
            input_format_code=fmt_code,
            output_format_code=2,
            timeout_sec=120,
        )
        conv_out = os.path.join(work_conv, "elmer_out")
        if not _find_elmer_native_dir(conv_out):
            raise MeshValidationError(f"ElmerGrid conversion did not produce Elmer mesh.* files for {safe_name}.")
        shutil.copytree(conv_out, elmer_dir, dirs_exist_ok=True)
        parsed = _parse_elmer_mesh_geometry(elmer_dir)
        return ProcessedMeshInfo(
            mesh_id=mesh_id,
            original_filename=safe_name,
            source_format=fmt_label,
            conversion_method=f"elmergrid_{fmt_code}_to_2",
            original_path=orig_file_path,
            elmer_mesh_dir=elmer_dir,
            **parsed,
        )

    # Case D: Surface / CAD Geometry (.stl, .step, .stp, .iges, .igs, .brep, .off, .ply, .smesh, .poly)
    if ext in CAD_SURFACE_FORMAT_MAP:
        fmt_label = CAD_SURFACE_FORMAT_MAP[ext]
        if not cfg.gui_available or not cfg.gui_path:
            raise MeshValidationError(
                f"'{safe_name}' is a surface/CAD file ({fmt_label}), NOT a 3D volume mesh. "
                "ElmerGUI (Netgen/OpenCascade) is unavailable in this environment to generate a 3D volume mesh; "
                "please volume-mesh it into .msh or .unv first."
            )
        os.makedirs(elmer_dir, exist_ok=True)
        run_elmergui_mesh_conversion(
            input_file=orig_file_path,
            output_dir=elmer_dir,
            config=cfg,
            tet_quality=tet_quality,
            timeout_sec=180,
        )
        if not _find_elmer_native_dir(elmer_dir):
            raise MeshValidationError(
                f"ElmerGUI could not generate a 3D volume mesh from '{safe_name}'. "
                "Verify the surface geometry is a closed, watertight 3D solid (no open faces/non-manifold edges), "
                "or mesh it interactively inside ElmerGUI and export the Elmer mesh folder."
            )
        parsed = _parse_elmer_mesh_geometry(elmer_dir)
        return ProcessedMeshInfo(
            mesh_id=mesh_id,
            original_filename=safe_name,
            source_format=fmt_label,
            conversion_method="elmergui_nglib_volume_mesh",
            original_path=orig_file_path,
            elmer_mesh_dir=elmer_dir,
            **parsed,
        )

    raise MeshValidationError(
        f"Unsupported mesh format '{ext or safe_name}'. "
        "Supported 3D volume mesh formats: .msh (Gmsh/GID), .mesh (Medit), .unv (Ideas Universal), "
        ".grd (ElmerGrid), .mphtxt, .FDNEUT, .inp, .ansys, Elmer mesh.* .zip; "
        "Supported watertight CAD/surface formats (volume-meshed via ElmerGUI): .stl, .step, .stp, .iges, .igs, .brep, .off, .ply. "
        "For .obj/.fbx/.ifc models, convert to watertight .stl/.step or volume-mesh to .msh in Gmsh first."
    )


def load_processed_mesh_info(mesh_id: str) -> ProcessedMeshInfo:
    if "/" in mesh_id or "\\" in mesh_id or ".." in mesh_id:
        raise MeshValidationError("Invalid mesh_id.")
    mesh_root = os.path.join(get_uploaded_meshes_root(), mesh_id)
    elmer_dir = os.path.join(mesh_root, "elmer_mesh")
    orig_dir = os.path.join(mesh_root, "original")
    if not os.path.isdir(elmer_dir):
        raise FileNotFoundError(f"Processed mesh '{mesh_id}' not found.")

    orig_files = os.listdir(orig_dir) if os.path.isdir(orig_dir) else []
    orig_name = orig_files[0] if orig_files else mesh_id
    orig_path = os.path.join(orig_dir, orig_name) if orig_files else orig_dir
    parsed = _parse_elmer_mesh_geometry(elmer_dir)
    return ProcessedMeshInfo(
        mesh_id=mesh_id,
        original_filename=orig_name,
        source_format="Elmer Native Mesh (Processed)",
        conversion_method="cached_elmer_mesh",
        original_path=orig_path,
        elmer_mesh_dir=elmer_dir,
        **parsed,
    )
