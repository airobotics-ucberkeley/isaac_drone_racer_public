from pxr import Usd, UsdGeom, UsdShade, UsdPhysics, Sdf, Gf, Vt

# Open both
orig  = Usd.Stage.Open('assets/gate/gate.usd')
stage = Usd.Stage.Open('assets/gate/gate_rebuilt_v2.usd')

gate_prim = stage.GetPrimAtPath('/gate')
mesh_prim = stage.GetPrimAtPath('/gate/geometry/mesh')

# --- 1. Copy physics schemas from original /gate ---
orig_gate = orig.GetPrimAtPath('/gate')
for schema in ['PhysicsMassAPI', 'PhysicsRigidBodyAPI', 'PhysxRigidBodyAPI']:
    stage.GetRootLayer().GetPrimAtPath('/gate').SetInfo(
        'apiSchemas', 
        Sdf.TokenListOp.CreateExplicit(['PhysicsMassAPI', 'PhysicsRigidBodyAPI', 'PhysxRigidBodyAPI'])
    )

# Copy mass/transform attributes
gate_prim.CreateAttribute('physics:mass', Sdf.ValueTypeNames.Float).Set(1.0)
gate_prim.CreateAttribute('xformOp:orient', Sdf.ValueTypeNames.Quatd).Set(Gf.Quatd(1,0,0,0))
gate_prim.CreateAttribute('xformOp:scale',  Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(1,1,1))
gate_prim.CreateAttribute('xformOp:translate', Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(0,0,0))
gate_prim.CreateAttribute('xformOpOrder', Sdf.ValueTypeNames.TokenArray).Set(
    ['xformOp:translate', 'xformOp:orient', 'xformOp:scale']
)

# --- 2. Copy physics schemas onto mesh ---
mesh_sdf = stage.GetRootLayer().GetPrimAtPath('/gate/geometry/mesh')
mesh_sdf.SetInfo('apiSchemas', Sdf.TokenListOp.CreateExplicit(
    ['PhysicsMeshCollisionAPI', 'PhysicsCollisionAPI', 'PhysxCollisionAPI']
))
mesh_prim.CreateAttribute('physics:approximation', Sdf.ValueTypeNames.Token).Set('convexDecomposition')
mesh_prim.CreateAttribute('physics:collisionEnabled', Sdf.ValueTypeNames.Bool).Set(True)

# --- 3. Copy the full Looks scope from original ---
orig_looks = orig.GetPrimAtPath('/gate/geometry/Looks')
geom_prim  = stage.GetPrimAtPath('/gate/geometry')

# Use Sdf layer copy to bring over the entire Looks subtree
Sdf.CopySpec(
    orig.GetRootLayer(), '/gate/geometry/Looks',
    stage.GetRootLayer(), '/gate/geometry/Looks'
)

# --- 4. Add UV primvar to rebuilt mesh (mapped from original's UV layout) ---
fvi = list(mesh_prim.GetAttribute('faceVertexIndices').Get())
points = list(mesh_prim.GetAttribute('points').Get())

ymin, ymax = -1.35, 1.35
zmin, zmax =  0.0,  2.7

uvs = []
for vi in fvi:
    p = points[vi]
    u = 1 - (p[1] - ymin) / (ymax - ymin)
    v = (p[2] - zmin) / (zmax - zmin)
    uvs.append(Gf.Vec2f(u, v))

api = UsdGeom.PrimvarsAPI(mesh_prim)
st  = api.CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
st.Set(Vt.Vec2fArray(uvs))

# --- 5. Bind Material_002 (the textured one) to the whole mesh ---
mat = UsdShade.Material.Get(stage, '/gate/geometry/Looks/Material_002')
UsdShade.MaterialBindingAPI.Apply(mesh_prim)
UsdShade.MaterialBindingAPI(mesh_prim).Bind(mat)

stage.GetRootLayer().Save()
print("Done — gate_rebuilt_v2.usd updated with physics + texture.")