# Parkour art pass v3 (= v2 + rounded-edge bevel normals in world space + true per-instance scale; UE editor commandlet, one project per run):
#  1. /Game/Generated/Parkour/M_ParkourBox v2: object-space box mapping + per-instance colour variation (PerInstanceRandom on ISMs),
#     fake edge AO, darker wall bottoms, large-scale value-noise variation, vertical rain streaks, roughness / AO maps, emissive.
#  2. CC0 PBR sets (ambientCG, downloaded to parkour/cc0/maps) imported once per project as T_CC0_<id>_{C,N,R,AO} + MI_PK_CC0_<id>.
#  3. MI_PK_<name> for the scene's own tiling textures (as before).
#  4. parkour_materials.json: every material + per-role pools and colour palettes of the scene's style (read by ParkourCapture).
import unreal as u, traceback, os, json, re, zlib, struct
PROJ = u.SystemLibrary.get_project_directory().replace('\\', '/').rstrip('/')
SCENE = os.getenv('UNBOUNDRUN_SCENE', os.getenv('FREERUN_SCENE', PROJ.split('/')[-2]))
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.getenv('UNBOUNDRUN_MATERIAL_CACHE', os.getenv(
    'FREERUN_MATERIAL_CACHE', os.path.join(PROJ, 'Saved', 'UnboundRunMaterials')
))
os.makedirs(CACHE, exist_ok=True)
LOG = os.path.join(CACHE, 'make_parkour_material_v3_' + SCENE + '.txt')
CC0 = os.getenv('UNBOUNDRUN_TEXTURE_DIR', os.getenv(
    'FREERUN_TEXTURE_DIR', os.path.join(HERE, 'cc0', 'maps')
))
def log(m):
    with open(LOG, 'a', encoding='utf-8') as f: f.write(str(m) + '\n')
ml = u.MaterialEditingLibrary
AT = u.AssetToolsHelpers.get_asset_tools()
EAL = u.EditorAssetLibrary
PATH = '/Game/Generated/Parkour'
CPATH = PATH + '/CC0'

import sys
sys.path.insert(0, HERE)
from art_styles import STYLE_OF, POOLS, PALETTES, TILE_BY_CAT, build_roles

def node(mat, cls, x=0, y=0):
    return ml.create_material_expression(mat, cls, x, y)

def custom(mat, code, inputs, out=u.CustomMaterialOutputType.CMOT_FLOAT3, x=0, y=0):
    c = node(mat, u.MaterialExpressionCustom, x, y)
    c.set_editor_property('code', code); c.set_editor_property('output_type', out)
    ins = []
    for nm in inputs:
        ci = u.CustomInput(); ci.set_editor_property('input_name', nm); ins.append(ci)
    c.set_editor_property('inputs', ins)
    return c

def conn(a, a_out, b, b_in):
    if not ml.connect_material_expressions(a, a_out, b, b_in):
        raise RuntimeError('connect %s.%s -> %s' % (a.get_name(), a_out, b_in))

def scalar(mat, name, val, x, y):
    s = node(mat, u.MaterialExpressionScalarParameter, x, y); s.set_editor_property('parameter_name', name); s.set_editor_property('default_value', val); return s

def vector(mat, name, val, x, y):
    s = node(mat, u.MaterialExpressionVectorParameter, x, y); s.set_editor_property('parameter_name', name); s.set_editor_property('default_value', u.LinearColor(*val)); return s

def tex_param(mat, name, tex, sampler, x, y):
    t = node(mat, u.MaterialExpressionTextureSampleParameter2D, x, y)
    t.set_editor_property('parameter_name', name); t.set_editor_property('texture', tex); t.set_editor_property('sampler_type', sampler)
    return t

def white_linear():
    p = CPATH + '/T_PK_WhiteLinear'
    t = u.load_asset(p)
    if t: return t
    raw = b''.join(b'\x00' + b'\xff\xff\xff' * 4 for _ in range(4))
    def chunk(tag, data): return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)
    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 4, 4, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b'')
    f = os.path.join(CACHE, 'white4.png'); open(f, 'wb').write(png)
    t = import_tex(f, 'T_PK_WhiteLinear', 'linear')
    return t

def import_tex(src, name, kind):
    task = u.AssetImportTask()
    task.set_editor_property('filename', src); task.set_editor_property('destination_path', CPATH); task.set_editor_property('destination_name', name)
    task.set_editor_property('automated', True); task.set_editor_property('replace_existing', True); task.set_editor_property('save', False)
    AT.import_asset_tasks([task])
    t = u.load_asset(CPATH + '/' + name)
    if not t: return None
    if kind == 'normal':
        t.set_editor_property('compression_settings', u.TextureCompressionSettings.TC_NORMALMAP); t.set_editor_property('srgb', False)
        t.set_editor_property('lod_group', u.TextureGroup.TEXTUREGROUP_WORLD_NORMAL_MAP)
    elif kind == 'linear':
        t.set_editor_property('compression_settings', u.TextureCompressionSettings.TC_DEFAULT); t.set_editor_property('srgb', False)
        t.set_editor_property('lod_group', u.TextureGroup.TEXTUREGROUP_WORLD)
    else:
        t.set_editor_property('srgb', True); t.set_editor_property('lod_group', u.TextureGroup.TEXTUREGROUP_WORLD)
    EAL.save_loaded_asset(t, False)
    return t

SHADE = r'''
struct PkN {
  float h(float3 p){ return frac(sin(dot(p, float3(127.1, 311.7, 74.7))) * 43758.5453); }
  float v(float3 p){ float3 i = floor(p); float3 f = frac(p); f = f * f * (3.0 - 2.0 * f);
    float a = lerp(lerp(h(i), h(i + float3(1,0,0)), f.x), lerp(h(i + float3(0,1,0)), h(i + float3(1,1,0)), f.x), f.y);
    float b = lerp(lerp(h(i + float3(0,0,1)), h(i + float3(1,0,1)), f.x), lerp(h(i + float3(0,1,1)), h(i + float3(1,1,1)), f.x), f.y);
    return lerp(a, b, f.z); }
};
PkN N;
float3 os = float3(length(AX), length(AY), length(AZ));
float3 p = LP * os;
float3 he = 50.0 * os;
float3 an = abs(LN);
float2 dd = (an.x >= an.y && an.x >= an.z) ? he.yz - abs(p.yz) : ((an.y >= an.z) ? he.xz - abs(p.xz) : he.xy - abs(p.xy));
float de = min(dd.x, dd.y);
float edge = lerp(1.0 - EA, 1.0, smoothstep(0.0, EW, de));
float bottom = lerp(1.0 - BG, 1.0, smoothstep(0.0, 350.0, p.z + he.z));
float3 Q = p + float3(RND * 9173.0, RND * 5371.0, 0.0);
float n1 = N.v(Q / 900.0) * 0.6 + N.v(Q / 260.0) * 0.4;
float n2 = N.v(float3(Q.x / 70.0, Q.y / 70.0, Q.z / 700.0));
float macro = 1.0 + MV * (n1 - 0.5) * 2.0;
float streak = 1.0 - SA * smoothstep(0.55, 0.92, n2) * (an.z < 0.5 ? 1.0 : 0.25);
// dust / water stains on walkable tops (large flat roofs otherwise read as one flat colour at true texture scale)
float top = (an.z > 0.5 && LN.z > 0.0) ? 1.0 : 0.0;
float sn = N.v(Q / 170.0) * 0.6 + N.v(Q / 47.0) * 0.4;
float stain = 1.0 - TS * top * smoothstep(0.5, 0.8, sn);
return float3(edge * bottom * macro * streak * stain, frac(RND * 7.31 + 0.13), RND);
'''

def build_material():
    name = 'M_ParkourBox'
    mat = u.load_asset(PATH + '/' + name)
    if not mat: mat = AT.create_asset(name, PATH, u.Material, u.MaterialFactoryNew())
    ml.delete_all_material_expressions(mat)
    if hasattr(u, 'MaterialExpressionLocalPosition'):
        lp = node(mat, u.MaterialExpressionLocalPosition, -1800, -200)
    else:
        wp0 = node(mat, u.MaterialExpressionWorldPosition, -2000, -200)
        lp = node(mat, u.MaterialExpressionTransformPosition, -1800, -200)
        lp.set_editor_property('transform_source_type', u.MaterialPositionTransformSource.TRANSFORMPOSSOURCE_WORLD)
        lp.set_editor_property('transform_type', u.MaterialPositionTransformSource.TRANSFORMPOSSOURCE_LOCAL)
        conn(wp0, '', lp, '')
    nws = node(mat, u.MaterialExpressionVertexNormalWS, -1800, 0)
    axes = []
    # Instance axes (world direction * instance scale). NOT a Local->World Transform node: in the pixel shader that uses the
    # primitive (ISM component) transform, so every box got scale 1 -> textures / edge AO / bevels were sized to the unit
    # cube and stretched over the real box (huge magnified, streaky textures on long roofs and walls). The instance
    # world->local matrix is available in the PS because LocalPosition (instance origin) is used: column j = axis_j / s_j.
    for i in range(3):
        t = custom(mat, 'FDFInverseMatrix W = GetWorldToInstanceDF(Parameters);\nfloat3 c = float3(W.M[0][%d], W.M[1][%d], W.M[2][%d]);\nreturn c / max(dot(c, c), 1e-12);' % (i, i, i),
                   ['LP'], x=-1600, y=200 + 120 * i)
        conn(lp, '', t, 'LP'); axes.append(t)
    # Instance-local normal = world normal projected on the instance axes. (A World->Local Transform node uses the
    # primitive (ISM component) transform, not the instance's, so rotated instances picked the wrong box face and
    # their walls showed the texture smeared into stripes.)
    # On the engine cube (+-50 cm) the face axis is also exactly where |local position| = 50, which is used first;
    # cylinder sides fall back to the projected normal.
    tn = custom(mat, r'''
float3 n = normalize(N);
float3 ln = float3(dot(n, normalize(AX)), dot(n, normalize(AY)), dot(n, normalize(AZ)));
float3 m = abs(LP);
if (m.x > 49.5 && m.x >= m.y && m.x >= m.z) return float3(sign(LP.x), 0, 0);
if (m.y > 49.5 && m.y >= m.z) return float3(0, sign(LP.y), 0);
if (m.z > 49.5) return float3(0, 0, sign(LP.z));
return ln;''', ['N', 'AX', 'AY', 'AZ', 'LP'], x=-1500, y=0)
    conn(nws, '', tn, 'N'); conn(lp, '', tn, 'LP')
    for t, n in zip(axes, ['AX', 'AY', 'AZ']): conn(t, '', tn, n)
    rnd = node(mat, u.MaterialExpressionPerInstanceRandom, -1800, 1000)
    uvc = custom(mat, r'''
float3 os = float3(length(AX), length(AY), length(AZ));
float3 an = abs(LN);
float3 p = LP * os / max(S, 1.0) + O;
float2 uv = (an.x >= an.y && an.x >= an.z) ? float2(p.y, -p.z) : ((an.y >= an.z) ? float2(p.x, -p.z) : float2(p.x, p.y));
return uv;''', ['LP', 'LN', 'AX', 'AY', 'AZ', 'S', 'O'], out=u.CustomMaterialOutputType.CMOT_FLOAT2, x=-1300, y=0)
    conn(lp, '', uvc, 'LP'); conn(tn, '', uvc, 'LN')
    for t, n in zip(axes, ['AX', 'AY', 'AZ']): conn(t, '', uvc, n)
    conn(scalar(mat, 'TexScale', 300.0, -1600, 600), '', uvc, 'S'); conn(scalar(mat, 'TexOffset', 0.0, -1600, 680), '', uvc, 'O')
    sh = custom(mat, SHADE, ['LP', 'LN', 'AX', 'AY', 'AZ', 'RND', 'EA', 'EW', 'BG', 'MV', 'SA', 'TS'], x=-1300, y=500)
    conn(scalar(mat, 'TopStain', 0.24, -1600, 1500), '', sh, 'TS')
    conn(lp, '', sh, 'LP'); conn(tn, '', sh, 'LN')
    for t, n in zip(axes, ['AX', 'AY', 'AZ']): conn(t, '', sh, n)
    conn(rnd, '', sh, 'RND')
    for nm, val, y in (('EdgeAO', .28, 1100), ('EdgeWidth', 30.0, 1180), ('BottomGrime', .22, 1260), ('MacroVar', .2, 1340), ('StreakAmt', .2, 1420)):
        conn(scalar(mat, nm, val, -1600, y), '', sh, {'EdgeAO': 'EA', 'EdgeWidth': 'EW', 'BottomGrime': 'BG', 'MacroVar': 'MV', 'StreakAmt': 'SA'}[nm])
    base = tex_param(mat, 'BaseTex', u.load_asset('/Engine/EngineResources/DefaultTexture'), u.MaterialSamplerType.SAMPLERTYPE_COLOR, -900, -300)
    conn(uvc, '', base, 'UVs')
    nrm = tex_param(mat, 'NormalTex', u.load_asset('/Engine/EngineMaterials/DefaultNormal'), u.MaterialSamplerType.SAMPLERTYPE_NORMAL, -900, 100)
    conn(uvc, '', nrm, 'UVs')
    wl = white_linear()
    rgh = tex_param(mat, 'RoughTex', wl, u.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR, -900, 400); conn(uvc, '', rgh, 'UVs')
    aot = tex_param(mat, 'AOTex', wl, u.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR, -900, 650); conn(uvc, '', aot, 'UVs')
    comb = custom(mat, r'''
float3 pal = lerp(PA, PB, SH.y);
float3 c = B * T * pal * SH.x * lerp(1.0, A, AS);
c = lerp(c, dot(c, float3(0.3, 0.59, 0.11)).xxx, DS);   // optional desaturation (rocks: the CC0 rock sets are yellow / olive)
// soft knee on very bright albedo (white plaster / snow): keeps sunlit tops out of the tonemapper shoulder so their detail survives
float l = dot(c, float3(0.3, 0.59, 0.11));
c *= lerp(1.0, AK, smoothstep(0.55, 0.95, l));
return c;''', ['B', 'T', 'PA', 'PB', 'SH', 'A', 'AS', 'AK', 'DS'], x=-400, y=-300)
    conn(base, 'RGB', comb, 'B'); conn(vector(mat, 'Tint', (1, 1, 1, 1), -700, -500), '', comb, 'T')
    conn(vector(mat, 'PalA', (1, 1, 1, 1), -700, -600), '', comb, 'PA'); conn(vector(mat, 'PalB', (1, 1, 1, 1), -700, -700), '', comb, 'PB')
    conn(sh, '', comb, 'SH'); conn(aot, 'R', comb, 'A'); conn(scalar(mat, 'AOStrength', 0.0, -700, -400), '', comb, 'AS')
    conn(scalar(mat, 'AlbedoKnee', 0.84, -700, -460), '', comb, 'AK'); conn(scalar(mat, 'Desat', 0.0, -700, -520), '', comb, 'DS')
    ml.connect_material_property(comb, '', u.MaterialProperty.MP_BASE_COLOR)
    # flat walkable tops (roofs / ground) seen at grazing first-person angles: weaker normal map, no glossy sparkle
    nmix = custom(mat, 'float3 n = N; n.xy *= K * (abs(LN.z) > 0.5 ? FK : 1.0); return normalize(n);', ['N', 'K', 'LN', 'FK'], x=-400, y=100)
    conn(nrm, 'RGB', nmix, 'N'); conn(scalar(mat, 'NormalStrength', 1.0, -700, 200), '', nmix, 'K')
    conn(tn, '', nmix, 'LN'); conn(scalar(mat, 'FlatNormalScale', 0.6, -700, 260), '', nmix, 'FK')
    # v3: world-space normal = texture normal (tangent -> world) + a rounded bevel on box edges (radius grows with the box
    # size, 2-14 cm), so edges catch light / specular instead of the razor-sharp CG look. Only on box faces (axis-aligned
    # instance-local face normal); cylinders / spheres keep the plain normal.
    mat.set_editor_property('tangent_space_normal', False)
    nw = node(mat, u.MaterialExpressionTransform, -250, 100)
    nw.set_editor_property('transform_source_type', u.MaterialVectorCoordTransformSource.TRANSFORMSOURCE_TANGENT)
    nw.set_editor_property('transform_type', u.MaterialVectorCoordTransform.TRANSFORM_WORLD)
    conn(nmix, '', nw, '')
    bev = custom(mat, r'''
float3 os = float3(length(AX), length(AY), length(AZ));
float3 ax = AX / max(os.x, 1e-4), ay = AY / max(os.y, 1e-4), az = AZ / max(os.z, 1e-4);
float3 p = LP * os; float3 he = 50.0 * os;
float3 an = abs(LN);
float3 n = normalize(NW);
if (max(an.x, max(an.y, an.z)) < 0.999) return n;
float2 hp = (an.x > 0.5) ? he.yz : ((an.y > 0.5) ? he.xz : he.xy);
float br = clamp(min(hp.x, hp.y) * BS, BMIN, BMAX);
float3 add = float3(0, 0, 0);
if (an.x < 0.5) add += ax * sign(p.x) * (1.0 - smoothstep(0.0, br, he.x - abs(p.x)));
if (an.y < 0.5) add += ay * sign(p.y) * (1.0 - smoothstep(0.0, br, he.y - abs(p.y)));
if (an.z < 0.5) add += az * sign(p.z) * (1.0 - smoothstep(0.0, br, he.z - abs(p.z)));
return normalize(n + add * 1.15);''', ['NW', 'LP', 'LN', 'AX', 'AY', 'AZ', 'BS', 'BMIN', 'BMAX'], x=-80, y=100)
    conn(nw, '', bev, 'NW'); conn(lp, '', bev, 'LP'); conn(tn, '', bev, 'LN')
    for t, n in zip(axes, ['AX', 'AY', 'AZ']): conn(t, '', bev, n)
    conn(scalar(mat, 'BevelScale', 0.03, -250, 220), '', bev, 'BS'); conn(scalar(mat, 'BevelMin', 2.0, -250, 280), '', bev, 'BMIN'); conn(scalar(mat, 'BevelMax', 14.0, -250, 340), '', bev, 'BMAX')
    ml.connect_material_property(bev, '', u.MaterialProperty.MP_NORMAL)
    rmix = custom(mat, 'float r = saturate(lerp(R, RT * RS, U) + G * (1.0 - SH.x) * 0.5); return abs(LN.z) > 0.5 ? max(r, FR) : r;', ['R', 'RT', 'RS', 'U', 'G', 'SH', 'LN', 'FR'], out=u.CustomMaterialOutputType.CMOT_FLOAT1, x=-400, y=400)
    conn(tn, '', rmix, 'LN'); conn(scalar(mat, 'FlatMinRough', 0.78, -700, 470), '', rmix, 'FR')
    conn(scalar(mat, 'Roughness', 0.8, -700, 350), '', rmix, 'R'); conn(rgh, 'R', rmix, 'RT'); conn(scalar(mat, 'RoughScale', 1.0, -700, 430), '', rmix, 'RS')
    conn(scalar(mat, 'UseRoughTex', 0.0, -700, 510), '', rmix, 'U'); conn(scalar(mat, 'GrimeRough', 0.3, -700, 590), '', rmix, 'G'); conn(sh, '', rmix, 'SH')
    ml.connect_material_property(rmix, '', u.MaterialProperty.MP_ROUGHNESS)
    ml.connect_material_property(scalar(mat, 'Metallic', 0.0, -400, 600), '', u.MaterialProperty.MP_METALLIC)
    emi = custom(mat, 'return C * E + EC * EL * (0.45 + 1.1 * SH.z);', ['C', 'E', 'EC', 'EL', 'SH'], x=-400, y=750)
    conn(comb, '', emi, 'C'); conn(scalar(mat, 'Emissive', 0.0, -700, 700), '', emi, 'E')
    conn(vector(mat, 'EmissiveColor', (1, .72, .42, 1), -700, 780), '', emi, 'EC'); conn(scalar(mat, 'EmissiveLit', 0.0, -700, 860), '', emi, 'EL'); conn(sh, '', emi, 'SH')
    ml.connect_material_property(emi, '', u.MaterialProperty.MP_EMISSIVE_COLOR)
    mat.set_editor_property('used_with_instanced_static_meshes', True)
    ml.recompile_material(mat)
    EAL.save_loaded_asset(mat, False)
    return mat

GOLD = r"""
// coin relief on the engine cylinder (radius 50, caps at local z = +-50): raised rim, recessed field with fine
// concentric rings, raised centre boss; reeded edge on the side. Returns the world normal.
float3 ax = normalize(AX), ay = normalize(AY), az = normalize(AZ);
float r2 = length(LP.xy);
float r = r2 / 50.0;
float2 d = LP.xy / max(r2, 1e-3);
float3 dw = d.x * ax + d.y * ay;
if (abs(LP.z) > 49.0) {
  float e = 0.01;
  float h0 = (smoothstep(.74, .80, r - e) - smoothstep(.95, 1.0, r - e)) + (1.0 - smoothstep(.40, .46, r - e)) * .8 + .02 * sin((r - e) * 140.0);
  float h1 = (smoothstep(.74, .80, r + e) - smoothstep(.95, 1.0, r + e)) + (1.0 - smoothstep(.40, .46, r + e)) * .8 + .02 * sin((r + e) * 140.0);
  float dh = (h1 - h0) / (2.0 * e);
  return normalize(sign(LP.z) * az - K * dh * dw);
}
float a = atan2(LP.y, LP.x);
float3 tw = -sin(a) * ax + cos(a) * ay;
return normalize(dw + tw * .35 * sin(a * 90.0));
"""

def build_gold():
    # the same polished gold coin in every scene / appearance (own material: relief normal, metallic, slight glow)
    name = 'M_PK_Gold'
    mat = u.load_asset(PATH + '/' + name)
    if not mat: mat = AT.create_asset(name, PATH, u.Material, u.MaterialFactoryNew())
    ml.delete_all_material_expressions(mat)
    lp = node(mat, u.MaterialExpressionLocalPosition, -1200, 0)
    axes = []
    for i in range(3):
        t = custom(mat, 'FDFInverseMatrix W = GetWorldToInstanceDF(Parameters);\nfloat3 c = float3(W.M[0][%d], W.M[1][%d], W.M[2][%d]);\nreturn c / max(dot(c, c), 1e-12);' % (i, i, i),
                   ['LP'], x=-1000, y=200 + 120 * i)
        conn(lp, '', t, 'LP'); axes.append(t)
    mat.set_editor_property('tangent_space_normal', False)
    nr = custom(mat, GOLD, ['LP', 'AX', 'AY', 'AZ', 'K'], x=-600, y=100)
    conn(lp, '', nr, 'LP')
    for t, n in zip(axes, ['AX', 'AY', 'AZ']): conn(t, '', nr, n)
    conn(scalar(mat, 'Relief', 0.045, -800, 600), '', nr, 'K')
    ml.connect_material_property(nr, '', u.MaterialProperty.MP_NORMAL)
    zone = custom(mat, 'float r = length(LP.xy) / 50.0; return (abs(LP.z) > 49.0 && r > .46 && r < .74) ? 1.0 : 0.0;', ['LP'], out=u.CustomMaterialOutputType.CMOT_FLOAT1, x=-600, y=500)
    conn(lp, '', zone, 'LP')
    col = vector(mat, 'Gold', (1.0, 0.74, 0.32, 1), -600, -300)
    bc = custom(mat, 'return C * lerp(1.0, .82, Z);', ['C', 'Z'], x=-300, y=-300); conn(col, '', bc, 'C'); conn(zone, '', bc, 'Z')
    ml.connect_material_property(bc, '', u.MaterialProperty.MP_BASE_COLOR)
    ml.connect_material_property(scalar(mat, 'Metallic', 1.0, -300, 300), '', u.MaterialProperty.MP_METALLIC)
    rg = custom(mat, 'return lerp(R, R + .16, Z);', ['R', 'Z'], out=u.CustomMaterialOutputType.CMOT_FLOAT1, x=-300, y=400)
    conn(scalar(mat, 'Roughness', 0.2, -600, 400), '', rg, 'R'); conn(zone, '', rg, 'Z')
    ml.connect_material_property(rg, '', u.MaterialProperty.MP_ROUGHNESS)
    em = custom(mat, 'return C * E;', ['C', 'E'], x=-300, y=700); conn(col, '', em, 'C'); conn(scalar(mat, 'Glow', 0.12, -600, 750), '', em, 'E')
    ml.connect_material_property(em, '', u.MaterialProperty.MP_EMISSIVE_COLOR)
    mat.set_editor_property('used_with_instanced_static_meshes', True)
    ml.recompile_material(mat)
    EAL.save_loaded_asset(mat, False)
    return mat

def make_mic(name, mat, params):
    mic = u.load_asset(PATH + '/' + name)
    if not mic: mic = AT.create_asset(name, PATH, u.MaterialInstanceConstant, u.MaterialInstanceConstantFactoryNew())
    mic.set_editor_property('parent', mat)
    for k, v in params.items():
        if isinstance(v, u.Texture): ml.set_material_instance_texture_parameter_value(mic, k, v)
        else: ml.set_material_instance_scalar_parameter_value(mic, k, float(v))
    ml.update_material_instance(mic)
    EAL.save_loaded_asset(mic, False)
    return mic

try:
    mat = build_material()
    log('material v3 ok')
    build_gold()
    log('gold ok')
    entries = []
    # scene textures
    texdir = '/Game/Generated/Textures'
    names = sorted(set(re.sub(r'_base$', '', a.split('.')[-1][len('T_M_Environment_'):]) for a in EAL.list_assets(texdir, recursive=False)
                       if a.split('.')[-1].startswith('T_M_Environment_') and a.endswith('_base')))
    for n in names:
        if '_gen_' in n or n.startswith('gen_'): continue
        bt = u.load_asset('%s/T_M_Environment_%s_base' % (texdir, n)); nt = u.load_asset('%s/T_M_Environment_%s_normal' % (texdir, n))
        if not bt: continue
        prm = {'BaseTex': bt}
        if nt and nt.get_editor_property('compression_settings') == u.TextureCompressionSettings.TC_NORMALMAP: prm['NormalTex'] = nt
        mic = make_mic('MI_PK_' + n, mat, prm)
        entries.append({'name': n, 'mic': mic.get_path_name(), 'source': 'scene'})
    # CC0 sets
    man = json.load(open(os.path.join(CC0, 'cc0_manifest.json')))
    for aid, a in sorted(man['assets'].items()):
        d = os.path.join(CC0, aid)
        if not os.path.exists(os.path.join(d, 'color.jpg')): continue
        mic_name = 'MI_PK_CC0_' + aid
        mic = u.load_asset(PATH + '/' + mic_name)
        if not mic or not u.load_asset('%s/T_CC0_%s_C' % (CPATH, aid)):
            prm = {'BaseTex': import_tex(os.path.join(d, 'color.jpg'), 'T_CC0_%s_C' % aid, 'color')}
            if os.path.exists(os.path.join(d, 'normal.jpg')): prm['NormalTex'] = import_tex(os.path.join(d, 'normal.jpg'), 'T_CC0_%s_N' % aid, 'normal')
            if os.path.exists(os.path.join(d, 'roughness.jpg')):
                prm['RoughTex'] = import_tex(os.path.join(d, 'roughness.jpg'), 'T_CC0_%s_R' % aid, 'linear'); prm['UseRoughTex'] = 1.0
            if os.path.exists(os.path.join(d, 'ao.jpg')):
                prm['AOTex'] = import_tex(os.path.join(d, 'ao.jpg'), 'T_CC0_%s_AO' % aid, 'linear'); prm['AOStrength'] = 0.6
            prm = {k: v for k, v in prm.items() if v is not None}
            mic = make_mic(mic_name, mat, prm)
            log('imported %s %s' % (aid, sorted(prm)))
        cat = re.match(r'[A-Za-z]+', aid).group(0)
        entries.append({'name': 'cc0_' + aid.lower(), 'mic': mic.get_path_name(), 'source': 'cc0', 'cc0_id': aid, 'category': cat, 'tile_cm': TILE_BY_CAT.get(cat, a['tile_cm'])})
    # style pools
    style = STYLE_OF.get(SCENE[:2], 'mediterranean')
    roles = build_roles(entries, style)
    out = os.path.join(PROJ, 'Content', 'Generated', 'Parkour', 'parkour_materials.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        json.dump({'scene': SCENE, 'style': style, 'version': 2, 'materials': entries, 'roles': roles, 'palettes': PALETTES.get(style, {}),
                   'glass_base': '/Engine/EngineResources/WhiteSquareTexture'}, f, indent=1)
    log('OK %d materials (%d cc0), style %s, roles %s -> %s' % (len(entries), sum(e['source'] == 'cc0' for e in entries), style, {k: len(v) for k, v in roles.items()}, out))
except Exception:
    log('FAILED\n' + traceback.format_exc())
