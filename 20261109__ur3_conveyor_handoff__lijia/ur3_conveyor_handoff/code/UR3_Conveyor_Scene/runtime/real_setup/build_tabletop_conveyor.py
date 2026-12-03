"""Build a metre-scale stationary conveyor from the user's photograph.

Length is measured; belt width and height are user-approved approximations.
This is a visual/static-collision asset, not a calibrated motor or belt model.
"""
import argparse
import json
import math
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade


def build(output, length=1.0, width=.20, height=.15):
    if not (length > .25 and width > .08 and height > .09):
        raise ValueError('Conveyor dimensions are too small for this frame design')
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, '/Conveyor').GetPrim()
    stage.SetDefaultPrim(root)
    for name, value in [('length_m', length), ('belt_width_m', width), ('belt_top_height_m', height)]:
        root.CreateAttribute('conveyor:'+name, Sdf.ValueTypeNames.Double, custom=True).Set(value)
    root.CreateAttribute('conveyor:belt_speed_m_s', Sdf.ValueTypeNames.Double, custom=True).Set(0.)
    root.SetCustomDataByKey('description', 'Photo-based tabletop conveyor; stationary belt; dimensions in metres')

    def material(name, color, roughness=.3, metallic=0.):
        mat = UsdShade.Material.Define(stage, '/Conveyor/Materials/'+name)
        shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild('Surface'))
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(metallic)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        physics = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        physics.CreateStaticFrictionAttr(.65)
        physics.CreateDynamicFrictionAttr(.5)
        physics.CreateRestitutionAttr(0.)
        return mat

    green = material('GreenPVC', (.012, .14, .078), .27)
    silver = material('Aluminium', (.53, .57, .60), .28, .85)
    steel = material('BrushedSteel', (.43, .46, .49), .34, .85)
    black = material('MotorBlack', (.018, .021, .023), .43, .15)
    dark = material('GrooveAndBolt', (.045, .053, .057), .4, .65)

    def finish(shape, mat, pos, collision=False):
        shape.AddTranslateOp().Set(Gf.Vec3d(*pos))
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(mat)
        if collision:
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim()).CreateCollisionEnabledAttr(True)
        return shape

    def box(name, size, pos, mat=silver, collision=False):
        shape = UsdGeom.Cube.Define(stage, '/Conveyor/'+name)
        shape.CreateSizeAttr(1.)
        finish(shape, mat, pos, collision)
        shape.AddScaleOp().Set(Gf.Vec3f(*size))
        return shape

    def cylinder(name, radius, depth, pos, mat=steel, axis='Y', collision=False):
        shape = UsdGeom.Cylinder.Define(stage, '/Conveyor/'+name)
        shape.CreateRadiusAttr(radius)
        shape.CreateHeightAttr(depth)
        shape.CreateAxisAttr(axis)
        return finish(shape, mat, pos, collision)

    radius = .02
    center_x = length/2-radius
    center_z = height-radius
    box('Belt/Top', (2*center_x, width, .002), (0, 0, height-.001), green, True)
    box('Belt/Return', (2*center_x, width, .002), (0, 0, height-2*radius+.001), green)
    for side, sign, start in [('Right', 1, -math.pi/2), ('Left', -1, math.pi/2)]:
        points = []
        segments = 40
        for i in range(segments+1):
            angle = start+math.pi*i/segments
            for y in (-width/2, width/2):
                points.append((sign*center_x+radius*math.cos(angle), y, center_z+radius*math.sin(angle)))
        mesh = UsdGeom.Mesh.Define(stage, '/Conveyor/Belt/'+side+'Wrap')
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr([4]*segments)
        mesh.CreateFaceVertexIndicesAttr([v for i in range(segments) for v in (2*i, 2*i+1, 2*i+3, 2*i+2)])
        mesh.CreateSubdivisionSchemeAttr('none')
        mesh.CreateDoubleSidedAttr(True)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(green)
        cylinder('Rollers/'+side, .018, width+.012, (sign*center_x, 0, center_z), steel, collision=True)
        for front, ysign in [('Front', -1), ('Back', 1)]:
            y = ysign*(width/2+.013)
            box('EndPlates/'+side+front, (.06, .008, .034), (sign*(length/2-.031), y, center_z), silver, True)
            cylinder('Bearings/'+side+front, .012, .010, (sign*center_x, y, center_z), steel)
            cylinder('Axles/'+side+front, .0065, .012, (sign*center_x, y, center_z), dark)
            cylinder('AxleCenters/'+side+front, .003, .013, (sign*center_x, y, center_z), silver)
            for index in range(2):
                cylinder(f'Bolts/End{side}{front}{index}', .003, .010,
                         (sign*(center_x-.025-.012*index), y, center_z), dark)
    for side, sign in [('Front', -1), ('Back', 1)]:
        y = sign*(width/2+.012)
        box('Frame/'+side+'Rail', (length-.065, .016, .03), (0, y, height-.027), silver, True)
        for row in range(4):
            box(f'Frame/{side}Groove{row}', (length-.09, .0006, .0007),
                (0, y+sign*.0084, height-.039+.005*row), dark)
        for end, xsign in [('Left', -1), ('Right', 1)]:
            x = xsign*length*.34
            support_y = sign*(width/2+.023)
            prefix = f'Supports/{side}{end}'
            box(prefix+'/Foot', (.078, .046, .007), (x, support_y, .0035), steel, True)
            box(prefix+'/Upright', (.048, .007, height-.025),
                (x, support_y, .007+(height-.025)/2), steel, True)
            for index, offset in enumerate((-.014, .014)):
                box(prefix+f'/Slot{index}', (.005, .0006, .037),
                    (x+offset, support_y+sign*.0038, height-.047), dark)
                cylinder(prefix+f'/ClampBolt{index}', .004, .010,
                    (x+offset, support_y, height-.028), dark)
                cylinder(prefix+f'/FootHole{index}', .0035, .0008,
                    (x+offset, support_y+sign*.012, .0075), dark, 'Z')
    box('Frame/BedSupport', (length-.085, width, .010), (0, 0, height-.013), steel, True)
    motor_x = -length*.36
    motor_y = -width/2-.024
    motor_z = max(.043, height-.083)
    cylinder('Drive/Motor', .028, .070, (motor_x, motor_y, motor_z), black, collision=True)
    cylinder('Drive/RearCap', .029, .012, (motor_x, motor_y-.040, motor_z), black)
    box('Drive/Gearbox', (.045, .033, .045), (motor_x-.019, motor_y+.040, motor_z+.020), silver, True)
    for i in range(8):
        theta=2*math.pi*i/8
        cylinder(f'Drive/CoolingRib{i}', .002, .060,
                 (motor_x+.028*math.cos(theta), motor_y, motor_z+.028*math.sin(theta)), dark)

    output=Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage.GetRootLayer().Export(str(output))
    cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default'], useExtentsHint=False)
    bounds=cache.ComputeWorldBound(root).ComputeAlignedRange()
    minimum=list(bounds.GetMin());maximum=list(bounds.GetMax())
    assert abs(maximum[0]-minimum[0]-length)<1e-6
    assert abs(minimum[2])<1e-6 and abs(maximum[2]-height)<1e-6
    report={'asset':str(output.resolve()),'length_m':length,'belt_width_m':width,'belt_top_height_m':height,
            'dimensions_source':{'length':'user measurement','width_and_height':'user-approved approximations'},
            'bounds_min_m':minimum,'bounds_max_m':maximum,'belt_speed_m_s':0.,
            'collision_mode':'stationary static colliders','powered_conveyance_implemented':False,
            'collision_prim_count':sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in stage.Traverse()),
            'origin':'foot-contact plane, centered along belt; X length, Y width, Z up',
            'visual_source':'user photograph; approximate frame, legs, rollers and side-mounted motor',
            'verified':True}
    output.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'assets/tabletop_conveyor_1m.usdc')
    parser.add_argument('--length',type=float,default=1.)
    parser.add_argument('--width',type=float,default=.20)
    parser.add_argument('--height',type=float,default=.15)
    args=parser.parse_args()
    print(json.dumps(build(args.output,args.length,args.width,args.height),indent=2))
