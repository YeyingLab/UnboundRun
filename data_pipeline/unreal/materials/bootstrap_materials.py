"""Run in the Unreal Editor Python environment to create minimal capture assets.

Creates simple, untextured materials and semantic postprocessing. For production
PBR appearances, use make_parkour_material_v3.py with your own texture library.
"""
import json
from pathlib import Path
import unreal as u

tools=u.AssetToolsHelpers.get_asset_tools()
edit=u.MaterialEditingLibrary
assets=u.EditorAssetLibrary


def material(folder,name,color):
    assets.make_directory(folder)
    obj=u.load_asset(folder+'/'+name)
    if not obj:obj=tools.create_asset(name,folder,u.Material,u.MaterialFactoryNew())
    edit.delete_all_material_expressions(obj)
    node=edit.create_material_expression(obj,u.MaterialExpressionConstant3Vector,0,0)
    node.set_editor_property('constant',u.LinearColor(*color))
    edit.connect_material_property(node,'',u.MaterialProperty.MP_BASE_COLOR)
    rough=edit.create_material_expression(obj,u.MaterialExpressionConstant,0,100)
    rough.set_editor_property('r',.8)
    edit.connect_material_property(rough,'',u.MaterialProperty.MP_ROUGHNESS)
    edit.recompile_material(obj);assets.save_loaded_asset(obj)
    return obj


root='/Game/Generated/Parkour'
material(root,'M_PK_Whitebox',(.75,.75,.75,1))
material(root,'M_ParkourBox',(.65,.65,.65,1))
entries=[]
for name,color in [('plaster',(.55,.42,.30,1)),('concrete',(.45,.48,.50,1)),
                   ('wood',(.30,.19,.10,1)),('metal',(.30,.34,.38,1)),
                   ('dark_window',(.08,.10,.13,1)),('rock',(.35,.32,.27,1))]:
    obj=material(root,'M_UnboundRun_'+name,color)
    entries.append({'name':name,'mic':obj.get_path_name(),'source':'generated','tile_cm':200})

folder='/Game/Generated/Data';name='M_Semantic'
assets.make_directory(folder)
obj=u.load_asset(folder+'/'+name)
if not obj:obj=tools.create_asset(name,folder,u.Material,u.MaterialFactoryNew())
edit.delete_all_material_expressions(obj)
obj.set_editor_property('material_domain',u.MaterialDomain.MD_POST_PROCESS)
texture=edit.create_material_expression(obj,u.MaterialExpressionSceneTexture,0,0)
texture.set_editor_property('scene_texture_id',u.SceneTextureId.PPI_CUSTOM_STENCIL)
multiply=edit.create_material_expression(obj,u.MaterialExpressionMultiply,200,0)
multiply.set_editor_property('const_b',1/255)
edit.connect_material_expressions(texture,'Color',multiply,'A')
edit.connect_material_property(multiply,'',u.MaterialProperty.MP_EMISSIVE_COLOR)
edit.recompile_material(obj);assets.save_loaded_asset(obj)

output=Path(u.SystemLibrary.get_project_content_directory())/'Generated/Parkour/parkour_materials.json'
output.parent.mkdir(parents=True,exist_ok=True)
output.write_text(json.dumps({'style':'generic','materials':entries,'roles':{},'palettes':{}},indent=2))
u.log(f'UnboundRun minimal materials ready: {output}')
