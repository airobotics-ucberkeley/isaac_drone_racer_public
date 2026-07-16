"""
Parametric Hollow Rectangular Gate Builder for USD
===================================================
Rebuilds gate.usd from scratch with explicit control over:
  - inner_width   : the width of the hollow opening (Y axis)
  - inner_height  : the height of the hollow opening (Z axis)
  - wall_thickness: thickness of the frame walls
  - depth         : how deep/thick the gate frame is (X axis)

Usage:
    python build_gate.py

Requirements:
    pip install usd-core
"""

from pxr import Usd, UsdGeom, UsdShade, Sdf, Gf, Vt
import numpy as np

# ============================================================
# EDIT THESE PARAMETERS
# ============================================================
INNER_WIDTH     = 1.5    # meters — the actual flyable opening (Y axis)
INNER_HEIGHT    = 1.5    # meters — the actual flyable opening (Z axis)
WALL_THICKNESS  = 0.6   # meters — how thick each wall of the frame is
DEPTH           = 0.14   # meters — how deep the gate is (X axis, front-to-back)

OUTPUT_PATH     = "./gate_rebuilt_v2.usd"
# ============================================================

def build_gate(
    inner_width,
    inner_height,
    wall_thickness,
    depth,
    output_path
):
    """
    Constructs a hollow rectangular gate mesh and saves it as a USD file.

    The gate sits on the ground (Z=0 at bottom).
    The center of the gate opening is at Y=0, Z = inner_height/2 + wall_thickness.

    Outer dimensions:
        Width (Y): inner_width  + 2 * wall_thickness
        Height(Z): inner_height + 2 * wall_thickness
        Depth (X): depth

    The mesh is built from 8 quads (4 outer faces + 4 inner faces + top/bottom caps
    are handled by the frame cross-section extruded along X).
    """

    # -------------------------------------------------------
    # Derived dimensions
    # -------------------------------------------------------
    hw = depth / 2.0   # half-depth along X

    # Outer rectangle corners (Y, Z)
    outer_w = inner_width  + 2 * wall_thickness   # total outer width
    outer_h = inner_height + 2 * wall_thickness   # total outer height

    ow = outer_w / 2.0   # half outer width  (Y)
    oh = outer_h         # full outer height (Z), base at 0

    iw = inner_width  / 2.0          # half inner width  (Y)
    iz_bot = wall_thickness          # inner bottom Z
    iz_top = wall_thickness + inner_height  # inner top Z

    print(f"Building gate with:")
    print(f"  Inner opening : {inner_width:.4f} m (Y) x {inner_height:.4f} m (Z)")
    print(f"  Wall thickness: {wall_thickness:.4f} m")
    print(f"  Frame depth   : {depth:.4f} m (X)")
    print(f"  Outer size    : {outer_w:.4f} m (Y) x {outer_h:.4f} m (Z)")

    # -------------------------------------------------------
    # Build vertex ring for the frame cross-section
    # (8 points forming the hollow rectangle profile)
    #
    #   p4----p5
    #   |      |
    #   p3 p6  |    <- inner top corners
    #      |   |
    #      p7  |    <- inner bot corners
    #   p2 p1  |
    #   |      |
    #   p0----p8...
    #
    # More precisely, going around the outer then inner:
    #
    # Outer (CCW from bottom-left):
    #   A(-ow, 0)   B(ow, 0)   C(ow, oh)   D(-ow, oh)
    # Inner (CW, so face normals point inward correctly):
    #   E(-iw, iz_bot)  F(iw, iz_bot)  G(iw, iz_top)  H(-iw, iz_top)
    # -------------------------------------------------------

    # Cross-section points [Y, Z]
    outer = [
        (-ow, 0.0 ),   # 0: outer bottom-left
        ( ow, 0.0 ),   # 1: outer bottom-right
        ( ow, oh  ),   # 2: outer top-right
        (-ow, oh  ),   # 3: outer top-left
    ]
    inner = [
        (-iw, iz_bot),  # 4: inner bottom-left
        ( iw, iz_bot),  # 5: inner bottom-right
        ( iw, iz_top),  # 6: inner top-right
        (-iw, iz_top),  # 7: inner top-left
    ]

    # Extrude along X: front face (X = -hw) and back face (X = +hw)
    # Each profile point gets a front and back copy
    # Layout: [front_outer(0-3), back_outer(4-7), front_inner(8-11), back_inner(12-15)]

    def make_pts(profile, x):
        return [(x, y, z) for (y, z) in profile]

    front_outer = make_pts(outer, -hw)   # indices 0-3
    back_outer  = make_pts(outer, +hw)   # indices 4-7
    front_inner = make_pts(inner, -hw)   # indices 8-11
    back_inner  = make_pts(inner, +hw)   # indices 12-15

    all_points = front_outer + back_outer + front_inner + back_inner
    # Index map:
    # front_outer: 0,1,2,3
    # back_outer:  4,5,6,7
    # front_inner: 8,9,10,11
    # back_inner:  12,13,14,15

    # -------------------------------------------------------
    # Build faces (quads)
    # Each face = 4 vertex indices, wound counter-clockwise
    # when viewed from outside.
    # -------------------------------------------------------
    faces = []

    # --- Outer faces (4 sides of outer rectangle) ---
    # Bottom outer: 0,1,5,4
    faces.append((0, 1, 5, 4))
    # Right outer:  1,2,6,5
    faces.append((1, 2, 6, 5))
    # Top outer:    2,3,7,6
    faces.append((2, 3, 7, 6))
    # Left outer:   3,0,4,7
    faces.append((3, 0, 4, 7))

    # --- Inner faces (4 sides of inner rectangle, normals face INTO opening) ---
    # Bottom inner: 9,8,12,13   (reversed winding vs outer)
    faces.append((9, 8, 12, 13))
    # Right inner:  10,9,13,14
    faces.append((10, 9, 13, 14))
    # Top inner:    11,10,14,15
    faces.append((11, 10, 14, 15))
    # Left inner:   8,11,15,12
    faces.append((8, 11, 15, 12))

    # --- Front cap (X = -hw): connects outer ring to inner ring ---
    # Bottom wall front: 0,1,9,8  (outer-bot-left -> outer-bot-right -> inner-bot-right -> inner-bot-left)
    faces.append((0, 1, 9, 8))
    # Right wall front:  1,2,10,9
    faces.append((1, 2, 10, 9))
    # Top wall front:    2,3,11,10   (reversed: 3,2,10,11)
    faces.append((3, 2, 10, 11))
    # Left wall front:   3,0,8,11
    faces.append((3, 0, 8, 11))

    # --- Back cap (X = +hw): connects outer ring to inner ring ---
    # Bottom wall back: 5,4,12,13
    faces.append((5, 4, 12, 13))
    # Right wall back:  6,5,13,14
    faces.append((6, 5, 13, 14))
    # Top wall back:    7,6,14,15
    faces.append((7, 6, 14, 15))
    # Left wall back:   4,7,15,12
    faces.append((4, 7, 15, 12))

    # -------------------------------------------------------
    # Create USD stage
    # -------------------------------------------------------
    stage = Usd.Stage.CreateNew(output_path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetMetadata("metersPerUnit", 1.0)

    # Root xform
    root = UsdGeom.Xform.Define(stage, "/gate")
    stage.SetDefaultPrim(root.GetPrim())

    geo_xform = UsdGeom.Xform.Define(stage, "/gate/geometry")
    mesh_prim  = UsdGeom.Mesh.Define(stage, "/gate/geometry/mesh")

    # Set points
    pts_gf = Vt.Vec3fArray([Gf.Vec3f(*p) for p in all_points])
    mesh_prim.GetPointsAttr().Set(pts_gf)

    # Set face vertex counts (all quads = 4)
    face_counts = Vt.IntArray([4] * len(faces))
    mesh_prim.GetFaceVertexCountsAttr().Set(face_counts)

    # Set face vertex indices
    face_indices = Vt.IntArray([idx for face in faces for idx in face])
    mesh_prim.GetFaceVertexIndicesAttr().Set(face_indices)

    # Subdivision scheme: none (hard edges)
    mesh_prim.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)

    # -------------------------------------------------------
    # Compute and print final bounding box
    # -------------------------------------------------------
    pts_np = np.array(all_points)
    bb_min = pts_np.min(axis=0)
    bb_max = pts_np.max(axis=0)
    size   = bb_max - bb_min

    print(f"\nOutput mesh bounding box:")
    print(f"  Min: ({bb_min[0]:.4f}, {bb_min[1]:.4f}, {bb_min[2]:.4f})")
    print(f"  Max: ({bb_max[0]:.4f}, {bb_max[1]:.4f}, {bb_max[2]:.4f})")
    print(f"  Size (X x Y x Z): ({size[0]:.4f}, {size[1]:.4f}, {size[2]:.4f})")

    stage.GetRootLayer().Save()
    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    build_gate(
        inner_width    = INNER_WIDTH,
        inner_height   = INNER_HEIGHT,
        wall_thickness = WALL_THICKNESS,
        depth          = DEPTH,
        output_path    = OUTPUT_PATH,
    )
