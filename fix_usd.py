# isaac python has pxr so run from that 
from pxr import Usd, UsdShade, Sdf

stage = Usd.Stage.Open("isaac_drone_racer_public/assets/gate/gate.usd")

# Find all shader inputs that reference a file
for prim in stage.Traverse():
    if prim.IsA(UsdShade.Shader):
        shader = UsdShade.Shader(prim)
        for input in shader.GetInputs():
            attr = input.GetAttr()
            val = attr.Get()
            if isinstance(val, Sdf.AssetPath) and "bitmap" in str(val).lower():
                print(f"Found: {val}")
                # Fix to relative path
                attr.Set(Sdf.AssetPath("./textures/bitmap.png"))

stage.GetRootLayer().Save()
print("Saved!")