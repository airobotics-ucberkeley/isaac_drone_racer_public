from pxr import Usd, UsdShade, UsdGeom, Sdf, Gf

GATE_USD = "../isaac_drone_racer_public/assets/gate/gate.usd"  # adjust path as needed

stage = Usd.Stage.Open(GATE_USD)

print("=" * 60)
print("USD LAYER INFO")
print("=" * 60)
print(f"Root layer: {stage.GetRootLayer().identifier}")
print(f"Up axis: {UsdGeom.GetStageUpAxis(stage)}")
print(f"Meters per unit: {UsdGeom.GetStageMetersPerUnit(stage)}")

print("\n" + "=" * 60)
print("ALL PRIMS IN STAGE")
print("=" * 60)
for prim in stage.Traverse():
    indent = "  " * len(prim.GetPath().pathString.split("/"))
    print(f"{indent}{prim.GetPath()}  [{prim.GetTypeName()}]")

print("\n" + "=" * 60)
print("MESH DETAILS + DIMENSIONS")
print("=" * 60)
for prim in stage.Traverse():
    if prim.IsA(UsdGeom.Mesh):
        mesh = UsdGeom.Mesh(prim)
        print(f"\nMesh: {prim.GetPath()}")

        # Bounding box
        bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        bbox = bbox_cache.ComputeWorldBound(prim)
        box = bbox.ComputeAlignedBox()
        min_pt = box.GetMin()
        max_pt = box.GetMax()
        size = max_pt - min_pt
        print(f"  Bounding box min: ({min_pt[0]:.4f}, {min_pt[1]:.4f}, {min_pt[2]:.4f})")
        print(f"  Bounding box max: ({max_pt[0]:.4f}, {max_pt[1]:.4f}, {max_pt[2]:.4f})")
        print(f"  Size (W x H x D): ({size[0]:.4f}, {size[1]:.4f}, {size[2]:.4f})")

        # Xform / scale
        xformable = UsdGeom.Xformable(prim)
        xform_ops = xformable.GetOrderedXformOps()
        if xform_ops:
            print(f"  Xform ops:")
            for op in xform_ops:
                print(f"    {op.GetOpName()}: {op.Get()}")

print("\n" + "=" * 60)
print("MATERIALS + TEXTURE PATHS")
print("=" * 60)
for prim in stage.Traverse():
    if prim.IsA(UsdShade.Shader):
        shader = UsdShade.Shader(prim)
        for inp in shader.GetInputs():
            val = inp.GetAttr().Get()
            if isinstance(val, Sdf.AssetPath):
                print(f"  Shader: {prim.GetPath()}")
                print(f"  Input:  {inp.GetFullName()}")
                print(f"  Path:   {val.path}")
                print(f"  Resolved: {val.resolvedPath}")
                print()