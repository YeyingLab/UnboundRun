"""Art-pass style tables shared by make_parkour_material_v2.py (inside UE) and repool.py (plain Python)."""
import re

STYLE_OF = {'01': 'mediterranean', '02': 'woodland', '03': 'desert', '04': 'snow', '05': 'japanese', '06': 'tropical', '07': 'industrial', '08': 'gothic', '09': 'cyberpunk', '10': 'habitat'}
# role -> sources: 'cc:<ambientCG category>' or 'scene:<keyword in the scene texture name>'
POOLS = {
    'mediterranean': {'wall': ['cc:PaintedPlaster', 'cc:Plaster', 'scene:plaster', 'scene:limestone'], 'roof': ['cc:Concrete', 'cc:Plaster', 'cc:Asphalt'],
                      'tiles': ['cc:RoofingTiles', 'scene:terracotta'], 'trim': ['cc:Marble', 'cc:Plaster', 'scene:facade_trim'], 'wood': ['cc:PaintedWood', 'cc:Planks', 'scene:wood'],
                      'shutter': ['cc:PaintedWood'], 'frame': ['cc:PaintedWood', 'cc:PaintedMetal'], 'metal': ['cc:PaintedMetal', 'cc:Metal', 'scene:bronze'],
                      'concrete': ['cc:Concrete', 'cc:Plaster'], 'ground': ['cc:PavingStones', 'scene:paving']},
    'woodland': {'wall': ['cc:Planks', 'cc:Wood', 'cc:Plaster', 'scene:plaster', 'scene:timber'], 'roof': ['cc:Concrete', 'cc:Asphalt', 'cc:Planks'], 'tiles': ['cc:RoofingTiles'],
                 'trim': ['cc:Wood', 'scene:timber'], 'wood': ['cc:Planks', 'cc:Wood'], 'shutter': ['cc:PaintedWood'], 'frame': ['cc:Wood', 'cc:PaintedWood'],
                 'metal': ['cc:Metal', 'cc:Rust'], 'concrete': ['cc:Concrete', 'cc:Rock'], 'ground': ['cc:Gravel', 'cc:PavingStones']},
    'desert': {'wall': ['cc:Plaster', 'cc:PaintedPlaster', 'scene:sandstone', 'scene:plaster'], 'roof': ['scene:roof_earth', 'cc:Plaster', 'cc:Concrete'], 'tiles': ['cc:RoofingTiles'],
               'trim': ['scene:timber', 'cc:Wood', 'cc:Plaster'], 'wood': ['scene:timber', 'cc:Wood', 'cc:Planks'], 'shutter': ['cc:PaintedWood', 'cc:Wood'], 'frame': ['cc:Wood', 'scene:timber'],
               'metal': ['cc:Metal', 'cc:Rust'], 'concrete': ['cc:Plaster', 'cc:Concrete'], 'ground': ['scene:sand', 'cc:Gravel']},
    'snow': {'wall': ['cc:Bricks', 'cc:Wood', 'cc:PaintedWood', 'cc:Plaster'], 'roof': ['cc:Concrete', 'cc:Asphalt'], 'tiles': ['cc:RoofingTiles'], 'trim': ['cc:Wood', 'cc:Rock'],
             'wood': ['cc:Wood', 'cc:Planks'], 'shutter': ['cc:PaintedWood'], 'frame': ['cc:Wood', 'cc:PaintedWood'], 'metal': ['cc:Metal', 'cc:PaintedMetal'],
             'concrete': ['cc:Concrete', 'cc:Rock'], 'ground': ['cc:PavingStones', 'cc:Gravel']},
    'japanese': {'wall': ['cc:Plaster', 'scene:warm_plaster', 'cc:Wood', 'scene:lacquered'], 'roof': ['cc:Concrete', 'cc:Asphalt', 'scene:deck'], 'tiles': ['cc:RoofingTiles', 'scene:roof_tile'],
                 'trim': ['cc:Wood', 'scene:lacquered', 'scene:timber'], 'wood': ['cc:Wood', 'scene:deck', 'cc:Planks'], 'shutter': ['cc:Wood'], 'frame': ['cc:Wood', 'scene:lacquered'],
                 'metal': ['cc:PaintedMetal', 'cc:Metal'], 'concrete': ['cc:Concrete', 'scene:foundation'], 'ground': ['cc:PavingStones', 'scene:gravel']},
    'tropical': {'wall': ['cc:PaintedPlaster', 'cc:Plaster', 'cc:Concrete', 'scene:render'], 'roof': ['cc:Concrete', 'cc:Asphalt'], 'tiles': ['cc:RoofingTiles'],
                 'trim': ['cc:Concrete', 'cc:Wood'], 'wood': ['cc:Planks', 'cc:Wood'], 'shutter': ['cc:PaintedWood'], 'frame': ['cc:PaintedMetal', 'cc:Wood'],
                 'metal': ['cc:Rust', 'cc:PaintedMetal'], 'concrete': ['cc:Concrete'], 'ground': ['cc:PavingStones', 'cc:Gravel']},
    'industrial': {'wall': ['cc:Bricks', 'cc:Concrete', 'cc:MetalPlates', 'cc:CorrugatedSteel', 'scene:brick'], 'roof': ['cc:Asphalt', 'cc:Concrete', 'cc:MetalPlates'],
                   'tiles': ['cc:CorrugatedSteel', 'cc:RoofingTiles'], 'trim': ['cc:MetalPlates', 'cc:Concrete', 'cc:Rust'], 'wood': ['cc:Planks', 'cc:Wood'], 'shutter': ['cc:PaintedMetal'],
                   'frame': ['cc:PaintedMetal', 'cc:Rust'], 'metal': ['cc:Rust', 'cc:MetalPlates', 'cc:PaintedMetal', 'cc:CorrugatedSteel'], 'concrete': ['cc:Concrete'],
                   'ground': ['cc:Asphalt', 'cc:PavingStones']},
    'gothic': {'wall': ['cc:Bricks', 'cc:Rock', 'cc:Plaster', 'scene:stone'], 'roof': ['cc:Concrete', 'cc:Asphalt', 'cc:Plaster'], 'tiles': ['cc:RoofingTiles', 'scene:slate'],
               'trim': ['cc:Rock', 'cc:Marble', 'scene:stone'], 'wood': ['cc:Wood', 'cc:Planks'], 'shutter': ['cc:Wood'], 'frame': ['cc:PaintedMetal', 'cc:Wood'],
               'metal': ['cc:Metal', 'cc:Rust'], 'concrete': ['cc:Rock', 'cc:Concrete'], 'ground': ['cc:PavingStones']},
    'cyberpunk': {'wall': ['cc:Concrete', 'cc:PaintedMetal', 'cc:MetalPlates', 'cc:Tiles', 'scene:render', 'scene:storefront', 'scene:plaster'], 'roof': ['cc:Asphalt', 'cc:Concrete', 'cc:MetalPlates'],
                  'tiles': ['cc:CorrugatedSteel'], 'trim': ['cc:PaintedMetal', 'cc:Concrete'], 'wood': ['cc:Planks'], 'shutter': ['cc:PaintedMetal'], 'frame': ['cc:PaintedMetal', 'cc:Metal'],
                  'metal': ['cc:PaintedMetal', 'cc:MetalPlates', 'cc:Metal', 'scene:painted_metal'], 'concrete': ['cc:Concrete'], 'ground': ['cc:Asphalt', 'scene:asphalt']},
    'habitat': {'wall': ['cc:MetalPlates', 'cc:PaintedMetal', 'cc:Concrete'], 'roof': ['cc:MetalPlates', 'cc:Concrete'], 'tiles': ['cc:CorrugatedSteel', 'cc:MetalPlates'],
                'trim': ['cc:PaintedMetal', 'cc:Metal'], 'wood': ['cc:Planks'], 'shutter': ['cc:PaintedMetal'], 'frame': ['cc:PaintedMetal', 'cc:Metal'],
                'metal': ['cc:Metal', 'cc:MetalPlates', 'cc:PaintedMetal', 'cc:Rust'], 'concrete': ['cc:Concrete'], 'ground': ['cc:Concrete', 'cc:Asphalt']},
}
# real-world size (cm) covered by one texture tile, per ambientCG category (overrides the download defaults)
TILE_BY_CAT = {'Gravel': 90, 'Asphalt': 340, 'PavingStones': 180, 'Tiles': 120, 'Planks': 200, 'CorrugatedSteel': 140, 'Bricks': 170,
               'PaintedBricks': 170, 'RoofingTiles': 200, 'MetalPlates': 200, 'PaintedPlaster': 240, 'Plaster': 260, 'Concrete': 340,
               'PaintedWood': 180, 'Wood': 150, 'PaintedMetal': 150, 'Metal': 130, 'Rust': 150, 'Marble': 180, 'Rock': 260}
W = (1.0, 1.0, 1.0)
PALETTES = {
    'mediterranean': {'roof': [(.78, .74, .68), (.68, .66, .62), (.72, .7, .7), (.6, .58, .55)], 'wall': [(1, .96, .88), (1, .9, .74), (.98, .8, .62), (.86, .93, 1), W, (.96, .84, .8), (1, .86, .55)],
                      'shutter': [(.3, .55, .42), (.3, .45, .7), (.55, .33, .22), (.25, .4, .35), (.4, .6, .75)], 'frame': [W, (.3, .42, .35), (.9, .9, .85)]},
    'woodland': {'roof': [(.62, .62, .6), (.55, .55, .55), (.7, .68, .64)], 'wall': [W, (.9, .82, .7), (.75, .6, .45)], 'shutter': [(.45, .25, .15), (.25, .3, .2)], 'frame': [(.4, .28, .18), W]},
    'desert': {'roof': [(.82, .74, .62), (.75, .66, .55), (.7, .64, .56)], 'wall': [W, (1, .9, .75), (.95, .82, .65), (1, .95, .88)], 'shutter': [(.35, .5, .6), (.55, .35, .2)], 'frame': [(.45, .32, .2), W]},
    'snow': {'roof': [(.6, .62, .65), (.52, .54, .57), (.68, .68, .68)], 'wall': [W, (.85, .5, .4), (.9, .85, .75), (.5, .55, .6)], 'shutter': [(.6, .2, .15), (.25, .35, .3)], 'frame': [W, (.3, .2, .15)]},
    'japanese': {'roof': [(.62, .62, .62), (.55, .56, .58), (.7, .68, .65), (.5, .5, .52)], 'wall': [W, (.98, .95, .88), (.45, .32, .22)], 'shutter': [(.3, .22, .15)], 'frame': [(.25, .18, .12), (.35, .25, .18)]},
    'tropical': {'roof': [(.66, .64, .6), (.58, .6, .6), (.72, .7, .66), (.52, .54, .55)], 'wall': [W, (.75, .92, .88), (1, .92, .8), (.85, .95, .75)], 'shutter': [(.2, .5, .45), (.8, .5, .3)], 'frame': [W, (.25, .3, .28)]},
    'industrial': {'roof': [(.55, .55, .55), (.62, .6, .58), (.48, .5, .52)], 'wall': [W, (.9, .75, .65), (.7, .72, .75)], 'shutter': [(.35, .4, .35)], 'frame': [(.2, .22, .24), (.45, .2, .15)]},
    'gothic': {'roof': [(.55, .54, .53), (.48, .48, .5), (.62, .6, .58)], 'wall': [W, (.85, .82, .78), (.7, .68, .66)], 'shutter': [(.3, .25, .2)], 'frame': [(.15, .15, .17), (.3, .3, .32)]},
    'cyberpunk': {'roof': [(.5, .52, .56), (.42, .44, .48), (.58, .58, .6)], 'wall': [W, (.6, .65, .75), (.8, .8, .85), (.5, .45, .55), (.75, .9, 1)], 'shutter': [(.2, .25, .3)], 'frame': [(.1, .1, .12), (.6, .62, .66)]},
    'habitat': {'roof': [(.68, .7, .72), (.6, .62, .65), (.75, .74, .72)], 'wall': [W, (.85, .9, .95), (.95, .85, .6), (.6, .65, .7)], 'shutter': [(.3, .35, .4)], 'frame': [(.2, .22, .25), (.9, .6, .2)]},
}



# scene textures that are terrain / decals rather than facade materials (mossy dry-stone, soil, scans, water)
SCENE_SKIP = ('_wear', 'scan_', 'water', 'moss', 'soil', 'dry_stone')

# visually busy sets: peeling plaster with brick patches (never used) and patterned / blotchy plates (not on walkable roofs)
# + hazard-stripe and saturated-red painted metal (looked like decals on tanks / rails) and the two mossy rock sets
EXCLUDE_ALL = {'PaintedPlaster010', 'PaintedPlaster014', 'PaintedPlaster016', 'PaintedMetal004', 'PaintedMetal016', 'Rock063', 'Rock064'}
# Asphalt031: light speckled aggregate that reads as sandpaper / noise at first-person roof distance
# Concrete047A: coarse sandy speckle, same problem when the camera is low (slides, landings)
EXCLUDE_ROLE = {'roof': {'MetalPlates006', 'MetalPlates008', 'MetalPlates013', 'Asphalt031', 'Concrete047A'}, 'ground': set()}


def build_roles(entries, style):
    roles = {}
    for role, srcs in POOLS[style].items():
        pool = []
        for s in srcs:
            kind, key = s.split(':', 1)
            for e in entries:
                if e.get('cc0_id') in EXCLUDE_ALL or e.get('cc0_id') in EXCLUDE_ROLE.get(role, ()):
                    continue
                if kind == 'cc' and e['source'] == 'cc0' and e['category'] == key: pool.append(e['name'])
                if kind == 'scene' and e['source'] == 'scene' and key in e['name'] and not any(x in e['name'] for x in SCENE_SKIP): pool.append(e['name'])
        roles[role] = sorted(set(pool))
    return roles
