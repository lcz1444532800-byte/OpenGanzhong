"""把 tools/gen 生成的贴图和模型导入虚幻，配好材质，放进 L_Campus。只能在编辑器的 Python 里跑。

顺序：textures() → masters() → instances() → meshes(...) → place(...) → build_blockout.save()
重复运行会覆盖旧的。放进关卡的物件标签以 DT_ 开头；被替换的白模见 campus_layout.DETAILED。
"""
import glob
import json
import os

import unreal

import build_blockout as b
import campus_layout as c

ROOT = "/Game/Campus/Detail"
GEN = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(c.__file__)), "..", "generated"))
EAL, mel = unreal.EditorAssetLibrary, unreal.MaterialEditingLibrary
MP = unreal.MaterialProperty

# 高光强度：土、草、橡胶、水泥这类粗糙东西，斜着看不该反一层天光，反了就发白、像塑料
SPEC = {"GlassDark": 1.0, "GlassDarkB": 1.0, "GlassWarm": 1.0, "HistBrick": .16, "Bronze": .45, "Turf": .05, "Ground": .05, "Rubber": .14, "DirtField": .08, "Acrylic": .20, "OldConcrete": .18, "Asphalt": .20, "Stucco": .15, "Roughcast": .10, "Concrete": .20, "Paving": .26, "PavingEdge": .26, "PaverRed": .24, "Court": .24, "Slab": .26, "SlabDark": .26, "Curb": .22, "Bark": .15, "Woods": .06, "FarField": .04, "City": .25, "CrazyPave": .22, "FanPave": .24, "Brick": .2, "BrickTile": .18, "WhiteStrip": .3, "GranitePale": .30}
CLEAR = ("NorthSigns", "ShopSigns", "G3Posters", "Glass", "GlassTeal", "GlassTower", "Frosted", "CampusMap", "StandBoard", "SignText", "Woods", "FarField", "City")  # 不加细麻点的贴图
# 地面类材质叠加大尺度的污渍和裂缝：(强度, 裂缝)
MACRO = {"GranitePale": (.75, 0), "Rubber": (.45, 0), "Turf": (.6, 0), "DirtField": (.5, 0), "Acrylic": (.45, 0), "OldConcrete": (.5, 0), "Terrazzo": (.4, 0), "Asphalt": (.34, .7), "Paving": (.55, 0), "PavingEdge": (.7, 0), "PaverRed": (.6, 0), "Slab": (.6, 0), "SlabDark": (.6, 0), "Ground": (.9, 0), "Court": (.7, 0), "FanPave": (.3, 0), "Curb": (.5, 0), "Mortar": (.6, 0)}
# 名字: (贴图, 一张图铺几米, 粗糙度倍数, 脏污强度, 染色)
SURFACES = {
    # 校史馆、北边几栋
    "HistBrick": ("HistBrick", 2, 1, .4, (0.774, 0.845, 0.954)), "HistBrickD": ("HistBrick", 2, 1.05, .7, (0.504, 0.547, 0.604)), "HistBrickN": ("HistBrick", 2, 1.05, .2, (0.954, 1.04, 1.17)),
    "HistTrim": ("Concrete", 2.6, 1.05, .5, (.64, .67, .70)), "HistTrimD": ("Concrete", 2.6, 1.1, .8, (.42, .43, .43)), "HistTrimL": ("Concrete", 2.6, 1, .35, (.92, .97, 1.02)),
    "RoofTileRed": ("Stucco", 2.2, .95, .6, (.52, .155, .105)), "RoofTileRedD": ("Stucco", 2.2, 1.05, .9, (.34, .115, .085)),
    "Bronze": ("Bronze", 1.2, 1, .25, (.62, .62, .58)), "BronzeL": ("Bronze", 1.2, .8, .1, (1.9, 1.75, 1.35)),
    # 荷塘、文渊桥、长廊、「和園」门墙（航拍和近照上取的色）
    "HistPaveA": ("GranitePale", 2.4, 1, .30, (.400, .398, .375)), "HistPaveB": ("GranitePale", 2.4, 1, .35, (.365, .362, .340)), "HistPaveC": ("GranitePale", 2.4, 1, .25, (.435, .433, .410)), "HistPaveD": ("GranitePale", 2.4, 1.05, .5, (.315, .312, .290)),
    "BridgePaveA": ("Concrete", 1.7, .95, .4, (.44, .425, .42)), "BridgePaveB": ("Concrete", 1.5, .95, .5, (.36, .348, .345)), "BridgePaveC": ("Concrete", 1.9, .95, .35, (.52, .50, .49)),
    "BridgeBlockA": ("Concrete", 1.6, 1.05, .6, (.52, .515, .51)), "BridgeBlockB": ("Concrete", 1.4, 1.05, .7, (.43, .43, .43)), "BridgeBlockC": ("Concrete", 1.8, 1.05, .8, (.34, .335, .33)),
    "RockWarm": ("Concrete", 1.1, 1.1, 1.0, (.43, .395, .335)), "BoatWoodA": ("Bark", 1.1, .9, .5, (.86, .62, .42)), "BoatWoodB": ("Bark", .9, 1, .8, (.52, .40, .30)), "BoatWoodC": ("Bark", 1.3, .95, .6, (.98, .84, .68)), "SignWood": ("Bark", 1.6, .75, .15, (.95, .42, .22)), "HeStone": ("Concrete", 1.5, 1.1, .9, (.30, .30, .295)), "BedStone": ("GranitePale", 2.0, 1, .4, (.50, .50, .485)), "TileBeige": ("GraniteSteps", 2.4, .9, .35, (1.35, 1.95, 2.0)),
    "TileGold": ("Terracotta", 1.4, .55, .5, (1.02, .56, .22)), "TileGoldD": ("Terracotta", 1.6, .7, .9, (.62, .33, .15)),
    "PavYellow": ("Stucco", 2.6, .85, .35, (.66, .40, .115)), "PavYellowD": ("Stucco", 2.2, 1.05, .9, (.42, .27, .11)),
    "YuanWhite": ("Stucco", 3, 1, .30, (0.949, 1.03, 1.13)), "YuanGrey": ("Concrete", 2.4, 1.05, .6, (.40, .42, .44)), "YuanStain": ("Stucco", 3, 1.1, .7, (0.688, 0.736, 0.783)), "TileBlack": ("Concrete", 1.2, 1.05, .6, (.145, .155, .17)),
    # 不整齐的地面用的：石板逐块换色、积土、补丁（natural.py）
    "CurbB": ("Curb", 2, 1.05, .5, (.60, .575, .515)), "CurbC": ("Curb", 2, .95, .3, (.74, .715, .65)), "Mortar": ("Concrete", 1.7, 1.1, .7, (.50, .49, .46)),
    "JointDirt": ("Concrete", .9, 1.15, .8, (.115, .103, .085)), "StoneGrey1": ("Concrete", 1.3, .85, .4, (.325, .345, .345)), "StoneGrey2": ("Concrete", 1.1, .85, .4, (.195, .213, .215)), "StonePink": ("Concrete", 1.3, .85, .4, (.44, .335, .315)),
    "StoneWhite": ("Concrete", 1.5, .8, .3, (.56, .525, .49)), "StoneRust": ("Concrete", 1.2, .9, .4, (.325, .235, .175)), "StoneDark": ("Concrete", 1.2, .8, .3, (.105, .114, .118)),
    "Silt": ("Asphalt", 1.4, 1.05, .5, (1.152, 0.893, 0.648)), "SoilDry": ("Ground", 1.7, 1.05, .3, (.74, .62, .56)), "PatchPink": ("Concrete", 1.9, 1.05, .7, (.98, .74, .68)), "AsphaltPatch": ("Asphalt", 2.3, 1.05, 0, (.385, .378, .328)),
    "Rock": ("Concrete", 1.6, 1.1, .7, (.58, .56, .52)),
    "Terracotta": ("Terracotta", 2, .85, .4, (0.465, 0.475, 0.447)), "WhiteTile": ("WhiteTile", 2, 1, .45, (0.874, 0.902, 0.9)),
    "GreyBrick": ("GreyBrick", 2.4, 1, .4, (.50, .485, .445)), "GraniteRed": ("GraniteRed", 2.4, 1, .1, (.82, 1.12, 1.15)),
    "GraniteSteps": ("GraniteSteps", 2.4, 1, .2, (.88, 1.06, 1.08)), "GraniteDark": ("GraniteDark", 2, 1, .1, (1, 1, 1)),
    "Concrete": ("Concrete", 3, 1, .4, (1, 1, 1)), "Roof": ("Roof", 4, 1, .6, (.42, .42, .43)),
    "Asphalt": ("Asphalt", 3, 1, 0, (.56, .555, .43)), "Paving": ("Paving", 2, 1, .45, (.66, .78, .84)),
    "PaverRed": ("PaverRed", 3, 1, .3, (.42, .39, .37)), "CampusMap": ("CampusMap", 1, 1, 0, (.52, .52, .52)), "SignText": ("SignText", 1, 1, 0, (.60, .60, .60)), "Curb": ("Curb", 2, 1, .4, (.565, .545, .490)),
    "Ground": ("Turf", 2, 1, .25, (.51, .40, .57)), "Bark": ("Bark", 1, 1, 0, (.62, .60, .57)),
    "Glass": ("Glass", 4, 1, 0, (1, 1, 1)), "GlassCurve": ("Glass", 5.6, 1, 0, (1, 1, 1)), "GlassTeal": ("GlassTeal", 4, 1, 0, (1, 1, 1)), "GlassTealOff": ("GlassTeal", 4, 1, 0, (1, 1, 1)), "GlassLit": ("GlassTeal", 4, 1, 0, (1, 1, 1)),
    "Frosted": ("Frosted", 3, 1, .2, (1, 1, 1)), "AC": ("AC", 1, 1, 0, (1, 1, 1)),
    "Frieze": ("Frieze", 1, 1, 0, (1, 1, 1)), "Vase": ("Vase", 1, 1, 0, (1, 1, 1)),
    "PvRed": ("PaverRelief", 1, 1, .30, (.375, .165, .155)), "PvGreen": ("PaverRelief", 1, 1, .30, (.415, .385, .215)), "PvWhite": ("PaverRelief", 1, 1, .30, (.80, .75, .66)), "PvYellow": ("PaverRelief", 1, 1, .30, (.66, .41, .135)),
    "PvRedD": ("PaverRelief", 1, 1.1, .5, (.275, .140, .130)), "PvGreenD": ("PaverRelief", 1, 1.1, .5, (.300, .285, .175)), "PvWhiteD": ("PaverRelief", 1, 1.1, .5, (.55, .51, .44)), "PvYellowD": ("PaverRelief", 1, 1.1, .5, (.44, .29, .115)),
    "StepTaupe": ("GranitePale", 1.6, .72, .35, (.265, .240, .215)), "TowerBlock": ("GranitePale", 1.1, 1.15, .4, (.60, .61, .62)), "LedgeWhite": ("DormWall", 2.7, .95, .18, (0.8, 0.745, 0.657)), "GraniteBlack": ("GraniteDark", 2, .55, .1, (.30, .30, .31)), "OxStone": ("OxStone", 1.4, .85, .15, (.62, .66, .60)), "StepGrey": ("GranitePale", 1.6, 1, .4, (.46, .44, .41)), "DormBase": ("GreyBrick", 1.65, .8, .30, (.86, .90, .95)), "BedRed": ("Concrete", 1.7, .75, .4, (.30, .085, .070)), "BedRedD": ("Concrete", 1.7, .9, .6, (.19, .068, .058)), "DormRoof": ("OldConcrete", 3, 1.1, .6, (.40, .365, .325)),
    "PavingEdge": ("PavingEdge", 2, 1, .4, (.80, .78, .78)), "Court": ("Court", 4, .85, .4, (.84, .78, .77)), "FanPave": ("FanPave", 4, 1, .4, (.70, .66, .62)), "MottoStone": ("Concrete", 1.0, 1, .5, (.62, .62, .62)), "PlanterTile": ("WhiteTile", 1.2, 1, .5, (.42, .29, .20)), "GranitePink": ("GraniteSteps", 2.4, 1, .3, (2.2, 2.7, 3.0)), "Drain": ("Drain", .4, 1, 0, (1, 1, 1)),
    "CrazyPave": ("CrazyPave", 3.6, 1, .4, (1, 1, 1)), "RockFace": ("RockFace", 2.0, 1, .5, (.46, .43, .43)), "PavingWhite": ("Slab", 1.8, .9, .3, (.92, .90, .87)), "PinkStucco": ("Concrete", 2.6, 1.05, .4, (.68, .54, .60)), "PinkDeep": ("Concrete", 2.6, 1.05, .4, (.58, .38, .37)),
    "Terracotta2": ("Concrete", 2.4, 1, .4, (.58, .35, .32)), "GraniteMaroon": ("GraniteRed", 2.4, .8, .15, (.42, .34, .38)), "Floor2": ("Terrazzo", 3.0, 1.0, .25, (.80, .74, .64)), "RoofGrey": ("Concrete", 3, 1.1, .9, (1.05, 1.05, 1.02)),
    "RailStone": ("Concrete", 1.1, 1, .55, (.72, .755, .78)), "SlabWalk": ("Slab", 2.4, 1, .5, (.56, .545, .50)), "BridgeSide": ("Concrete", 2.6, 1, .8, (.66, .66, .64)),
    "BankStone": ("BankStone", 2.6, 1, .6, (1, 1, 1)), "BankSlope": ("Concrete", 2.4, 1, 1.0, (.50, .49, .45)), "WcSign": ("WcSign", 1, 1, 0, (.8, .8, .8)),
    "WoodsA": ("Woods", 6, 1, 0, (.90, 1.0, .80)), "WoodsB": ("Woods", 7, 1, 0, (1.12, 1.0, .95)), "WoodsC": ("Woods", 6, 1, 0, (1.32, 1.08, .90)), "FarField": ("FarField", 120, 1, .2, (.62, .66, .60)), "FarField2": ("FarField", 150, 1, .2, (.75, .70, .58)),
    "City": ("City", 27, 1, .3, (.68, .665, .655)), "CityRed": ("City", 27, 1, .3, (.66, .47, .40)), "CityGrey": ("City", 27, 1, .3, (.57, .60, .65)),
    "Motto": ("Motto", 1, 1, 0, (1, 1, 1)), "Marble": ("Concrete", 3, .55, .45, (1.10, 1.16, 1.24)),
    "Floor": ("Concrete", 3, .7, .3, (1.0, 1.0, .92)),
    "Panel": ("Panel", 3.55, 1, .03, (0.837, 0.957, 0.97)), "PanelH": ("PanelH", 3.55, 1, .03, (0.837, 0.957, 0.97)), "AluPanel": ("AluPanel", 2.4, 1, .4, (1, 1, 1)),
    "RedMesh": ("RedMesh", 1.2, 1, .06, (1.86, 3.18, 4.15)), "Slab": ("Slab", 3.6, 1, .4, (.55, .53, .43)), "SlabDark": ("SlabDark", 2.4, 1, .4, (1, 1, 1)),
    "BrownStone": ("BrownStone", 2.4, 1, .25, (.85, .72, .55)), "WallStone": ("BrownStone", 2.4, 1, .25, (.92, .88, .76)), "RoofBlue": ("RoofBlue", 3, 1, .3, (1, 1, 1)),
    "GateAluTop": ("GateAluTop", 4.8, 1, .15, (1.75, 1.75, 1.72)), "GateAlu": ("GateAlu", 4.8, 1, .12, (1.25, 1.22, 1.18)), "LedOff": ("LedOff", .96, 1.9, 0, (1.3, 1.15, 1.05)), "RoofUnder": ("RoofBlue", 3, 1.2, .3, (.85, .74, .66)),
    # 体育馆、食堂。带 D/S/N 的是同一张贴图换个颜色，给水痕、返黄、换过的砖用（ageing.py），砖缝和旁边对得上
    "GymWhite": ("GymWhite", 4.2, 1, .15, (0.593, 0.591, 0.569)), "GymWhiteD": ("GymWhite", 4.2, 1.1, .3, (0.377, 0.391, 0.391)), "GymGrey": ("GymGrey", 4.9, 1, .12, (0.626, 0.642, 0.588)), "GymGreyD": ("GymGrey", 4.9, 1, .2, (.24, .28, .325)), "GymGreyS": ("GymGrey", 4.9, 1.1, .3, (.25, .29, .335)),
    "SquareTile": ("ShopTile", 2.2, 1, .10, (0.792, 0.779, 0.716)), "SquareTileD": ("ShopTile", 2.2, 1.2, .25, (0.674, 0.655, 0.585)), "SquareTileN": ("ShopTile", 2.2, .85, .08, (0.902, 0.893, 0.828)), "SquareTileP": ("ShopTile", 2.2, 1, .12, (.80, .535, .365)), "SquareTileT": ("ShopTile", 2.2, 1, .18, (.75, .54, .38)), "SquareTileTD": ("ShopTile", 2.2, 1.2, .3, (.62, .45, .315)),
    # 书店楼（餐厅-2）
    "BaseTile": ("BaseTile", 2.4, 1, .4, (.86, .87, .90)), "BaseTileD": ("BaseTile", 2.4, 1.15, .6, (.62, .62, .62)), "ShopSigns": ("ShopSigns", 1, 1, 0, (.86, .86, .86)), "AluPanelD": ("AluPanel", 2.4, 1.1, .5, (.70, .69, .67)), "CanopyTop": ("Concrete", 3, 1.1, .8, (.40, .41, .43)),
    "RoofShop": ("Roof", 4, 1.1, .5, (.66, .67, .70)), "RoofShopD": ("Roof", 4, 1.1, .5, (.36, .37, .39)), "RoofWhite": ("Roof", 4, 1.0, .3, (1.75, 1.78, 1.82)), "RoofSeam": ("Roof", 4, 1.1, .5, (.52, .53, .56)),
    "ShopPaveA": ("GranitePale", 2.4, 1, .25, (.60, .60, .585)), "ShopPaveB": ("GranitePale", 2.4, 1, .3, (.55, .545, .525)), "ShopPaveC": ("GranitePale", 2.4, 1, .2, (.65, .65, .635)), "ShopPaveD": ("GranitePale", 2.4, 1, .35, (.48, .47, .45)), "PillarStone": ("BrownStone", 2.4, .85, .2, (.38, .44, .50)), "PanelWhite": ("Stucco", 3, .95, .10, (0.865, 0.92, 0.974)), "PanelWhiteD": ("Stucco", 3, 1.05, .25, (0.67, 0.699, 0.722)), "StepStone": ("GranitePale", 2.4, 1, .6, (.42, .41, .39)), "StepEdge": ("GranitePale", 2.4, 1.05, .5, (.58, .57, .55)),
    "TowerStucco": ("DormWall", 3.1, 1.05, .16, (0.828, 0.759, 0.696)), "TowerStuccoD": ("Concrete", 2.6, 1.1, .5, (.70, .635, .56)), "RoofSky": ("RoofBlue", 3, 1, .20, (1.6, 1.55, 1.5)), "RoofPale": ("Concrete", 3, 1.1, .7, (.48, .53, .61)), "StepBeige": ("GraniteSteps", 2.4, 1, .5, (1.65, 2.5, 2.7)), "GlassTower": ("Glass", 5.6, 1, 0, (.55, .78, 1.0)),
    "AsphaltDark": ("Asphalt", 3, .95, 0, (.455, .452, .392)), "AsphaltDust": ("Asphalt", 3, 1.05, .1, (.665, .625, .530)), "SlabWalkB": ("Slab", 2.4, 1.05, .6, (.45, .43, .385)), "CourtB": ("Court", 4, .95, .5, (.68, .60, .575)),
    "GatePlaque": ("GatePlaque", 1, 1, 0, (1, 1, 1)), "Plaques": ("Plaques", 1, 1, 0, (.8, .8, .8)), "Notice": ("Notice", 1, 1, 0, (.7, .7, .7)), "BallStone": ("BrownStone", 1.6, 1.5, .5, (1.65, 2.6, 3.2)), "StoneGrey": ("BrownStone", 2.4, 1.2, .2, (.50, .68, .92)),
    # 宿舍、操场、看台。D 是脏的、N 是补刷过的
    "DormCream": ("DormWall", 3, 1, .06, (0.835, 0.87, 0.857)), "DormCreamD": ("DormWall", 3, 1.1, .20, (0.682, 0.692, 0.655)), "DormCreamN": ("DormWall", 3, .95, .06, (0.889, 0.927, 0.922)),
    "DormPink": ("DormWall", 3, 1, .10, (0.764, 0.516, 0.534)), "DormGable": ("DormWall", 3, 1, .06, (0.835, 0.87, 0.857)), "DormGableD": ("DormWall", 3, 1.1, .20, (0.682, 0.692, 0.655)),
    "DormGableN": ("DormWall", 3, 1, .06, (0.889, 0.927, 0.922)), "Rubber": ("Rubber", 2.4, 1, 0.25, (.60, .46, .46)), "RubberD": ("Rubber", 2.4, 1.05, 0.4, (.38, .32, .34)),
    "RubberN": ("Rubber", 2.4, 1, 0.2, (.76, .70, .72)), "Acrylic": ("Acrylic", 4, 1, 0.4, (.55, .82, .70)), "AcrylicD": ("Acrylic", 4, 1.05, 0.5, (1.071, 0.661, 0.690)),
    "CourtRed": ("Acrylic", 4, 1, 0.4, (4.286, 0.450, 0.428)), "FieldDry": ("Turf", 2, 1, .6, (1.02, .78, .47)), "DirtDry": ("DirtField", 3, 1, .5, (.66, .60, .54)), "FieldGrass": ("Turf", 2, 1, 0.35, (.58, .69, .42)), "DirtPale": ("DirtField", 3, 1, 0.3, (1.129, 1.154, 1.224)),
    "DirtField": ("DirtField", 3, 1, 0.3, (0.846, 0.855, 0.884)), "OldConcrete": ("OldConcrete", 3, 1, 0.5, (0.962, 0.976, 1.012)), "OldConcreteD": ("OldConcrete", 3, 1.1, 0.7, (0.481, 0.488, 0.496)),
    "ApronPink": ("OldConcrete", 3, 1, 0.5, (1.154, 0.871, 0.888)), "StepOld": ("OldConcrete", 3, 1, 0.5, (0.865, 0.854, 0.888)), "StandRed": ("OldConcrete", 2.4, 1, 0.6, (1.154, 0.366, 0.393)),
    "StandRedD": ("OldConcrete", 2.4, 1.1, 0.7, (0.641, 0.261, 0.281)), "StandWhite": ("Stucco", 3, 1, 0.6, (0.772, 0.846, 0.993)), "StandYellow": ("Stucco", 3, 1, 0.45, (0.839, 0.789, 0.624)),
    "StandYellowD": ("Stucco", 3, 1.1, 0.6, (0.520, 0.479, 0.381)), "BrickPink": ("Stucco", 2.6, 1.05, 0.55, (0.604, 0.320, 0.277)), "BrickPinkD": ("Stucco", 2.6, 1.1, 0.6, (0.336, 0.188, 0.173)),
    # 高三楼：横贴小条砖、白条砖、花岗石、黑卷材
    "G3Brick": ("BrickTile", 2, .95, .18, (0.349, 0.357, 0.355)), "G3BrickD": ("BrickTile", 2, 1.1, .3, (0.266, 0.267, 0.268)), "G3BrickN": ("BrickTile", 2, .95, .12, (0.341, 0.348, 0.346)), "G3Posters": ("G3Posters", 1, 1, 0, (.80, .80, .80)), "RingGrey": ("GranitePale", 2.4, 1, .4, (.40, .405, .41)), "RingGreyD": ("GranitePale", 2.4, 1, .5, (.33, .335, .34)), "WainTile": ("BaseTile", 2.4, .8, .25, (1.02, 1.0, .93)), "WhiteStrip": ("WhiteStrip", 2, 1, .4, (0.843, 0.828, 0.729)),
    "CapStone": ("Concrete", 2.4, 1, .45, (1.12, 1.16, 1.14)), "CapDirty": ("Concrete", 2.4, 1.1, .9, (0.82, 0.749, 0.607)), "PlanterCream": ("SquareTile", 2, 1, .45, (.66, .60, .47)), "G3Floor": ("Terrazzo", 3, .75, .25, (.84, .80, .66)),
    "RoofBlack": ("Roof", 4, 1.1, .4, (.024, .031, .047)), "RoofBlackL": ("Roof", 4, 1.1, .5, (.27, .27, .28)), "StepMaroon": ("GraniteSteps", 2.4, 1, .25, (.50, .40, .42)),
    "PlazaA": ("GranitePale", 2.4, 1, .3, (.335, .318, .282)), "PlazaB": ("GranitePale", 2.4, 1, .35, (.312, .296, .262)), "PlazaC": ("GranitePale", 2.4, 1, .25, (.358, .340, .302)), "PlazaD": ("GranitePale", 2.4, 1, .4, (.272, .257, .227)), "PlazaBrown": ("GraniteSteps", 2.4, 1, .3, (.95, .95, .98)),
    "CourtStone": ("OldConcrete", 3, 1, .5, (1.10, 1.06, .98)), "CourtStoneB": ("OldConcrete", 3, 1, .6, (.98, .94, .87)), "CourtStoneC": ("OldConcrete", 3, 1, .4, (1.22, 1.18, 1.10)), "StatueStone": ("Concrete", 1.1, .85, .5, (.066, .082, .098)), "TaihuWhite": ("RockFace", 1.6, .95, .6, (.74, .85, .92)), "PolishBlack": ("Concrete", 2.4, .22, .1, (.022, .024, .026)), "StagePink2": ("GraniteRed", 2.4, 1.4, .3, (1.0, .80, .82)),
    # 北门、怀仁北路、门外的街
    "GateStone": ("Concrete", 2.1, .8, .30, (.835, .800, .720)), "GateStoneB": ("Concrete", 1.7, .85, .40, (.73, .695, .62)), "GateStoneC": ("Concrete", 2.6, .8, .25, (.94, .90, .815)), "GateStoneD": ("Concrete", 1.9, .9, .5, (.62, .588, .52)), "GateStoneX": ("Concrete", 2.4, 1.05, .7, (.59, .555, .48)),
    "NorthSigns": ("NorthSigns", 1, 1, 0, (.80, .80, .80)), "OutAsphalt": ("Asphalt", 3, 1.02, .1, (0.7, 0.67, 0.585)), "OutAsphaltB": ("Asphalt", 2.4, 1.02, .2, (0.63, 0.595, 0.52)), "CrossRed": ("Concrete", 1.3, .95, .6, (.345, .135, .105)), "CrossYellow": ("Concrete", 1.3, .95, .6, (.50, .365, .165)), "CrossWhite": ("Concrete", 1.3, .95, .6, (.565, .54, .48)), "CrossRedD": ("Concrete", 1.1, 1.05, .9, (.235, .100, .078)), "CrossYellowD": ("Concrete", 1.1, 1.05, .9, (.38, .285, .145)), "CrossWhiteD": ("Concrete", 1.1, 1.05, .9, (.44, .42, .37)), "FieldLime": ("Turf", 2.3, 1, .35, (.74, .72, .40)),
    "TownGround": ("OldConcrete", 6, 1.1, .8, (.50, .49, .47)), "TownRoof": ("RoofTile", 3.0, 1, .5, (.62, .57, .56)), "TownRoofB": ("RoofTile", 3.0, 1.05, .7, (.48, .45, .45)), "TownRoofC": ("RoofTile", 3.0, 1.05, .8, (.76, .62, .54)), "TownWall": ("Stucco", 3, 1, .7, (.86, .82, .70)), "TownWallB": ("Stucco", 3, 1, .7, (.86, .90, .96)), "TownWallC": ("Stucco", 3, 1.05, .9, (.55, .54, .52)),
    "BaldSoil": ("DirtField", 2.7, 1.05, .5, (.40, .37, .315)), "BedSoil": ("DirtField", 3, 1.05, .6, (.235, .265, .255)), "BedSoilB": ("DirtField", 2.3, 1.05, .6, (.185, .220, .190)),
    # 科技楼、大报告厅
    "TechWhite": ("DormWall", 3, 1, .07, (0.683, 0.624, 0.64)), "TechWhiteD": ("DormWall", 3, 1.1, .20, (0.607, 0.558, 0.547)), "TechWhiteN": ("DormWall", 3, .95, .06, (0.724, 0.665, 0.684)), "TechPeach": ("DormWall", 3, 1, .10, (0.792, 0.493, 0.4)), "TechPeachD": ("DormWall", 3, 1.1, .3, (0.681, 0.405, 0.304)), "TechCoping": ("OldConcrete", 2.6, 1.05, .5, (.80, .74, .66)), "TechSoot": ("OldConcrete", 2.6, 1.05, .7, (.40, .355, .30)), "RoofBlack": ("OldConcrete", 4, .8, .5, (.085, .080, .080)), "RoofBlackB": ("OldConcrete", 4, .8, .6, (.125, .118, .115)),
    "RoofBlueSheetB": ("RoofBlue", 3, 1.1, .5, (.72, .80, .86)), "RustSheet": ("RoofBlue", 3, 1.2, .6, (3.2, .62, .20)),
    "StandBoard": ("StandBoard", 1, 1, 0, (.80, .80, .80)), "RoofBlueSheet": ("RoofBlue", 3, 1, .35, (1, 1, 1)),
}
# 名字: (颜色, 粗糙度, 金属度, 脏污)
PAINTS = {
    "TownBlue": ((.030, .115, .42), .45, .1, .4), "TownBlueB": ((.075, .22, .42), .5, .2, .6),
    "IronBrown": ((.050, .030, .024), .55, .35, .55), "GateGold": ((.215, .118, .030), .38, .45, .35), "IronGold": ((.115, .070, .034), .50, .4, .5), "RustRed": ((.27, .055, .035), .7, 0, .4), "BoardRed": ((.46, .022, .030), .42, .1, .35), "BinSteel": ((.44, .45, .455), .36, .8, .45),
    "TowerAlu": ((.36, .37, .385), .40, .35, .40), "TowerAluB": ((.30, .31, .325), .45, .3, .55), "TowerDirt": ((.17, .17, .165), .7, .1, .6), "TowerBlack": ((.030, .032, .035), .42, .3, .35),
    "LotusCore": ((.62, .46, .06), .6, 0, .1), "LotusPod": ((.17, .22, .07), .65, 0, .3), "RaftCyan": ((.13, .42, .40), .45, 0, .45), "RaftGreen": ((.05, .27, .17), .5, 0, .5), "Rope": ((.30, .25, .17), .9, 0, .5), "Moss": ((.045, .060, .018), .95, 0, .4), "BenchRed": ((.115, .030, .022), .45, 0, .35), "RedPillar": ((.40, .032, .020), .42, 0, .25), "DoorRed": ((.21, .020, .016), .40, 0, .35),
    "BoardGreen": ((.016, .038, .043), .45, .05, .15), "BoardGreenD": ((.012, .029, .033), .55, 0, .3), "SoffitDark": ((.050, .047, .047), .55, .1, .35), "CurtainWhite": ((.50, .575, .53), .16, 0, .10), "SignOrange": ((.62, .20, .015), .5, 0, .2), "BandLine": ((.150, .058, .052), .85, 0, .3), "SignBlue": ((.020, .125, .36), .45, 0, .2), "SignRed": ((.60, .026, .040), .42, 0, .15), "PeachPanel": ((.46, .30, .23), .5, 0, .4), "Pelmet": ((.27, .29, .12), .8, 0, .2), "CurtainBlue": ((.21, .26, .32), .85, 0, .2), "CurtainBlack": ((.012, .012, .015), .8, 0, .1),
    "BlindWhite": ((.52, .56, .55), .7, 0, .15), "RoomDark": ((.030, .033, .036), .9, 0, 0), "RoomGrey": ((.085, .088, .088), .8, 0, .2), "AwningOrange": ((.50, .115, .035), .5, 0, .45), "AwningOld": ((.20, .115, .10), .7, 0, .6), "PolySheet": ((.17, .195, .215), .30, .1, .5),
    "RailBlack": ((.022, .023, .024), .5, .3, .3), "PoleGrey": ((.055, .060, .062), .5, .3, .3), "SportGreen": ((.03, .26, .12), .5, 0, .2), "Turf2": ((.10, .20, .05), .6, 0, .2),
    "PaintDirty": ((.36, .345, .31), .7, 0, .5), "TowerGrey": ((.20, .235, .275), .5, .1, .35), "MullDark": ((.028, .032, .035), .42, .3, .15), "RailWhite": ((.575, .57, .535), .4, .2, .3), "RailGrey": ((.20, .205, .205), .5, .3, .3), "ScreenBlack": ((.008, .008, .009), .5, 0, .1), "BoardNavy": ((.018, .048, .19), .4, 0, .2), "GoldG3": ((.50, .415, .20), .45, .45, .3), "GoldG3D": ((.20, .125, .038), .5, .5, .3),
    "PosterBlue": ((.05, .27, .52), .35, 0, .1), "PosterYellow": ((.72, .52, .07), .4, 0, .1), "BoardBlue": ((.035, .055, .24), .4, 0, .15), "ShedRed": ((.30, .030, .045), .45, .1, .4), "DoorRust": ((.13, .040, .026), .5, 0, .35),
    "PaintWhite": ((.60, .585, .53), .55, 0, .4), "Alu": ((.50, .51, .53), .42, .45, .15), "Steel": ((.55, .56, .57), .30, .9, .1),
    "Gold": ((.78, .56, .22), .22, 1, .05), "Dark": ((.018, .019, .021), .45, 0, .2), "Cream": ((.60, .55, .44), .5, 0, .3),
    "DoorRed": ((.085, .028, .022), .4, 0, .2), "Lamp": ((.8, .8, .78), .3, 0, 0), "LedGold": ((.60, .585, .54), .35, 0, .1), "LedGoldD": ((.56, .54, .49), .4, 0, .2), "SkyGlass": ((.42, .48, .50), .16, 0, .35),
    "LineWhite": ((.52, .505, .465), .75, 0, .8), "LineYellow": ((.50, .33, .075), .75, 0, .8), "Blue": ((.02, .09, .34), .4, 0, .2),
    "Red": ((.20, .017, .016), .5, 0, .1), "Paper": ((.62, .64, .62), .3, 0, 0), "Soil": ((.07, .045, .028), .95, 0, .3), "Tar": ((.013, .013, .014), .92, 0, 0), "Rust": ((.085, .048, .032), .75, .3, .5),
    "RoofFar": ((.055, .15, .30), .5, 0, .5), "PoleBlue": ((.035, .13, .42), .35, 0, .25), "PanelBlue": ((.05, .14, .31), .4, 0, .3), "PanelGreen": ((.16, .42, .36), .3, 0, .1), "FlagRed": ((.62, .012, .012), .6, 0, .05),
    "TrackGreen": ((.03, .15, .10), .8, 0, .4), "SignGrey": ((.30, .31, .25), .45, .5, .2), "GoldPale": ((.58, .50, .30), .34, .75, .15), "BlindGlass": ((.215, .27, .30), .10, 0, 0), "DomeSteelB": ((.13, .135, .14), .5, .5, .5), "RailRust": ((.085, .045, .028), .75, .2, .4), "SignBronze": ((.060, .045, .022), .42, .6, .2), "BluePale": ((.36, .47, .62), .45, 0, .2), "DomeSteel": ((.44, .455, .475), .36, .75, .35), "StagePink": ((.12, .045, .045), .6, 0, .5), "CityRoof": ((.125, .118, .112), .9, 0, .4), "CityTrim": ((.37, .355, .325), .8, 0, .6), "RoofRedFar": ((.23, .075, .045), .85, 0, .5),
    "HedgeCore": ((.006, .010, .003), 1, 0, 0), "ClipCore": ((.022, .030, .006), 1, 0, 0),
    "GateAluPost": ((.50, .51, .54), .42, .35, .35), "Petal": ((.80, .79, .70), .5, 0, 0), "GoldPale": ((1.0, .68, .33), .45, .35, .4), "MottoPaint": ((.86, .78, .30), .6, 0, .45), "TrussGrey": ((.40, .36, .32), .5, .2, .4), "SteelGrey": ((.34, .35, .36), .45, .3, .25), "PaintYellow": ((.62, .30, .02), .38, 0, .3), "LampOrange": ((.80, .26, .03), .25, 0, 0),
    "TrimWhite": ((.57, .565, .535), .35, 0, .15), "FinGrey": ((.105, .122, .125), .5, .2, .2), "LouvGrey": ((.055, .057, .062), .55, .3, .3), "Orange": ((.72, .20, .015), .45, 0, .3),
    "SteelWhite": ((.55, .56, .55), .4, .1, .3), "Curtain": ((.42, .46, .40), .35, 0, .3),
    "RedLacquer": ((.115, .014, .012), .34, 0, .3), "RoofTileGrey": ((.075, .078, .082), .7, 0, .5), "RoofTileGreen": ((.018, .13, .055), .16, 0, .25),
    "BoardWood": ((.150, .125, .100), .85, 0, .5), "BoardWoodB": ((.105, .085, .066), .88, 0, .5), "DoorGrey": ((.075, .070, .066), .45, .1, .3), "Twig": ((.16, .15, .05), .7, 0, .2),
    "AcFin": ((.045, .055, .075), .5, .3, .3), "BluePanel": ((.110, .245, .430), .45, .1, .4), "HydrantPink": ((.36, .10, .10), .5, 0, .5), "RoofMetal": ((.24, .26, .285), .45, .2, .4),
    "RedWood": ((.17, .018, .014), .45, 0, .3), "TrunkWhite": ((.60, .60, .56), .85, 0, .5),
    # 宿舍：衣服、窗帘、管子、旧空调
    "UniBlue": ((.022, .085, .36), .8, 0, .1), "UniNavy": ((.012, .018, .05), .8, 0, .1), "ClothRed": ((.34, .025, .03), .85, 0, .15), "ClothPink": ((.50, .20, .24), .85, 0, .15), "ClothGrey": ((.20, .205, .21), .85, 0, .2), "ClothKhaki": ((.29, .23, .15), .85, 0, .2),
    "DormCurtain": ((.16, .21, .27), .85, 0, .3), "DoorCream": ((.42, .37, .28), .5, 0, .4), "FlaskGreen": ((.03, .20, .11), .35, 0, .1), "AcOld": ((.44, .42, .345), .5, 0, .5), "PipeFoil": ((.46, .46, .45), .38, .75, .45), "PipeGrey": ((.27, .27, .26), .6, 0, .5), "PipeWrap": ((.36, .345, .31), .7, 0, .5), "TankSteel": ((.50, .51, .52), .26, .9, .3),
    "RoofSilver": ((.50, .52, .54), .34, .75, .35), "RoofSilverB": ((.42, .44, .46), .42, .7, .45),
    "LineWorn": ((.50, .485, .455), .8, 0, .8), "LimeLine": ((.40, .39, .33), .95, 0, .7), "GlassDark": ((.016, .027, .033), .045, 0, .04), "GlassDarkB": ((.030, .046, .050), .07, 0, .05), "GlassWarm": ((.075, .066, .050), .06, 0, .1), "WineFrame": ((.105, .018, .016), .42, 0, .45), "SignOrange": ((.62, .13, .030), .45, 0, .35), "GateBlack": ((.022, .022, .024), .45, .3, .45), "LotusStem": ((.10, .15, .055), .6, 0, .3), "FenceGreen": ((.022, .115, .06), .45, .1, .4), "DoorIron": ((.24, .035, .025), .5, .1, .4),
}
# 楼名字的染色：文晏楼、文晟楼在 2026 年航拍里是黑褐色，文昌楼和南门是金色
SIGNS = {"HeSeal": (1, 1, 1), "HeCouplet": (.9, .9, .88), "SignLed": (1, 1, 1), "SignKongzi": (.86, .80, .66), "SignHistory": (1, .92, .6), "SignDing": (1, 1, 1), "SignNorth": (1, .95, .85), "SignWenyan": (.22, .15, .10), "SignWensheng": (.22, .15, .10), "SignWenchang": (1.05, 1, .95), "SignGate": (1.05, 1, .95), "SignVirtue": (1, 1, 1), "SignValues": (1, 1, 1), "SignSmallHall": (1, 1, 1), "SignTech": (1, 1, 1), "SignUnity": (.22, .15, .16), "RoadFire": (1, 1, 1), "RoadNoPark": (1, 1, 1), "SignCanteen": (1.0, .92, .75)}
# 带镂空的贴图: (贴图, 一张图几米, 染色)
MASKS = {"ChainLink": ("ChainLink", 1, (1, 1, 1)), "NetDark": ("ChainLink", .42, (.25, .22, .24))}
# 叶子: (染色, 透光色, 粗糙度)
LEAVES = {
    "LeafPagoda": ((.255, .322, .088), (.040, .062, .010), .48),
    "LeafGinkgo": ((.262, .345, .080), (.050, .085, .010), .48), "LeafFallenG": ((7.2, 4.3, .75), (.16, .10, .006), .7),
    "LeafMeta": ((.128, .172, .070), (.014, .024, .003), .5), "LeafLotus": ((.215, .345, .155), (.020, .040, .006), .46), "LotusPetal": ((1.0, .92, .95), (.34, .20, .23), .5), "LotusStem": ((.62, .74, .32), (.03, .05, .01), .6), "LotusCore": ((3.4, 2.5, .55), (.20, .15, .02), .6), "LotusPod": ((.9, 1.15, .5), (.03, .04, .01), .65),
    "LeafInner": ((.060, .082, .022), (.004, .008, .001), .7), "LeafDark": ((.185, .206, .105), (.012, .02, .002), .42), "LeafLight": ((.181, .206, .093), (.013, .02, .003), .42),
    "LeafHedge": ((.131, .174, .071), (.008, .016, .002), .42), "LeafPalm": ((.271, .302, .127), (.028, .044, .007), .45),
    "LeafClip": ((.66, .64, .040), (.030, .042, .003), .55), "LeafFeather": ((.235, .335, .085), (.055, .090, .014), .50), "LeafRound": ((.225, .27, .085), (.014, .022, .002), .42), "LeafPineL": ((.27, .34, .115), (.018, .026, .005), .50), "LeafPlum": ((.62, .150, .235), (.050, .010, .014), .45),
    "LeafCamph": ((.285, .335, .130), (.030, .044, .006), .46), "LeafMag": ((.149, .174, .088), (.01, .015, .002), .30), "LeafPine": ((.14, .166, .088), (.01, .015, .003), .42),
    "LeafWillow": ((.364, .323, .095), (.035, .036, .005), .5), "LeafRed": ((1.55, .52, .62), (.17, .035, .028), .45), "LeafDry": ((3.2, .85, 1.0), (.03, .012, .004), .75), "LeafDryB": ((6.5, 1.9, 1.2), (.06, .03, .006), .7), "LeafCedar": ((.112, .148, .11), (.008, .015, .006), .6),
    "LeafFallen": ((5.8, 2.35, .9), (.10, .05, .006), .7), "LeafFallenB": ((4.4, 1.25, .8), (.07, .022, .006), .7),
    "LeafShoot": ((.372, .197, .085), (.041, .019, .006), .40), "LeafMat": ((.62, .86, .060), (.075, .12, .006), .50), "LeafGold": ((.35, .318, .059), (.032, .036, .003), .42), "LeafWeed": ((.214, .257, .088), (.019, .029, .003), .5),
    "LeafSakura": ((1.78, 1.18, 1.40), (.40, .19, .26), .6), "LeafCherry": ((.214, .228, .088), (.019, .028, .003), .42), "LeafVine": ((.236, .246, .085), (.024, .034, .005), .45), "LeafWist": ((.92, .66, 1.50), (.18, .10, .30), .6), "LeafIvy": ((.191, .219, .088), (.013, .019, .002), .40),
}
# 四季：每种叶子在 春、夏、秋、冬 的颜色倍数；没写的按常绿树（EVER）
EVER = ((1.16, 1.14, .86), (.80, .96, .78), (1.34, 1.04, .62), (.70, .68, .74))
SEASON = {
    "LeafPagoda": ((1.40, 1.45, .68), (.84, .95, .76), (3.4, 1.9, .34), (2.4, 1.2, .5)),
    "LeafMeta": ((1.45, 1.55, .62), (.86, 1.0, .85), (4.6, .98, .36), (3.6, 1.0, .5)), "LeafGinkgo": ((1.15, 1.30, .7), (.74, .95, .8), (3.9, 2.25, .22), (3.0, 1.8, .3)),
    "LeafLotus": ((1.15, 1.18, .8), (.92, 1.0, .85), (2.3, 1.10, .42), (2.6, 1.05, .60)), "LotusPetal": ((1, 1, 1),) * 4,
    "LeafWillow": ((2.0, 2.15, .55), (.62, .90, .74), (2.5, 1.55, .32), (2.0, 1.1, .4)), "LeafCherry": ((1.5, .85, .55), (.86, .98, .85), (5.4, 1.05, .34), (3.0, 1.0, .6)),
    "LeafVine": ((1.20, 1.26, .70), (.85, .98, .85), (3.8, 1.5, .32), (3.0, 1.4, .5)), "LeafIvy": ((1.2, 1.2, .75), (.85, .98, .85), (6.2, .62, .42), (4.0, .8, .6)),
    "LeafShoot": ((1.7, .82, .70), (.56, 1.02, .85), (.95, .95, .70), (.62, .80, .85)), "LeafWeed": ((1.10, 1.15, .82), (.85, 1.02, .8), (2.3, 1.25, .5), (3.0, 1.6, 1.0)),
    "LeafFeather": ((1.35, 1.42, .70), (.84, .95, .76), (3.3, 1.65, .34), (2.4, 1.2, .5)), "LeafRound": ((1.12, 1.12, .85), (.82, .96, .78), (1.45, 1.06, .58), (.74, .70, .74)),
    "LeafPlum": ((1.6, 1.1, 1.15), (.85, .95, .9), (1.8, .85, .55), (1.1, .9, .75)),
    "LeafSakura": ((1, 1, 1),) * 4, "LeafWist": ((1, 1, 1),) * 4, "LeafFallen": ((1, 1, 1),) * 3 + ((.45, .40, .45),), "LeafFallenB": ((1, 1, 1),) * 3 + ((.45, .40, .45),), "LeafFallenG": ((1, 1, 1),) * 3 + ((.40, .30, .45),),
    "LeafDry": ((1, 1, 1),) * 4, "LeafDryB": ((1, 1, 1),) * 4, "GrassBlade": ((1.22, 1.30, .74), (.88, .92, .62), (1.80, 1.22, .62), (3.3, 2.0, 1.55)),
}
# 草皮、土地这些贴图也跟着季节变：春嫩绿、夏深绿、秋枯黄、冬干草色
LAWN = ((1.12, 1.16, .86), (.70, .88, .62), (1.40, 1.09, .74), (1.75, 1.32, 1.15))
SURF_SEASON = {"Ground": LAWN, "FieldGrass": LAWN, "FieldLime": LAWN, "World_ground": LAWN, "World_grass": LAWN, "FieldDry": ((1, 1.04, .95), (.80, .95, .72), (1.22, 1.04, .85), (1.25, 1.12, 1.05))}
# 用户 2026-12-24：全校都是老旧楼，照片和校庆片都调亮过；只有文昌楼、体育馆稍新，也不扎眼。所以按照片量出来的颜色统一往回收：
# 名字: (颜色乘多少 r g b, 脏污, 雨痕, 积灰)。旧是发灰发黄、有水印，不是到处掉皮
OLD = {"TechWhite": (.79, .75, .68, .34, .62, .5), "TechWhiteD": (.70, .665, .60, .42, .6, .6), "TechWhiteN": (.82, .79, .73, .26, .45, .4), "TechPeach": (.80, .78, .76, .30, .5, .4), "TechPeachD": (.72, .72, .72, .45, .6, .5), "TechCoping": (.62, .58, .54, .7, .4, .7),
       **{k: (.79, .765, .715, .33, .58, .5) for k in ("DormCream", "DormGable")}, **{k: (.70, .675, .63, .42, .6, .6) for k in ("DormCreamD", "DormGableD")}, **{k: (.82, .80, .76, .26, .45, .4) for k in ("DormCreamN", "DormGableN")}, "DormPink": (.80, .80, .80, .32, .5, .4),
       "SquareTile": (.73, .715, .68, .35, .45, .5), "SquareTileD": (.62, .605, .57, .5, .5, .6), "SquareTileN": (.82, .81, .79, .25, .35, .4), "SquareTileP": (.86, .86, .88, .28, .4, .4), "SquareTileT": (.78, .80, .82, .4, .4, .5), "SquareTileTD": (.70, .72, .74, .5, .4, .6),
       "TowerStucco": (.80, .79, .76, .45, .6, .5), "TowerStuccoD": (.70, .69, .66, .6, .6, .6), "LedgeWhite": (.76, .75, .72, .6, .3, .6), "PanelWhite": (.70, .69, .66, .40, .5, .5), "PanelWhiteD": (.62, .61, .58, .5, .5, .6), "RoofWhite": (.66, .65, .62, .6, 0, .6),
       "YuanWhite": (.68, .67, .64, .45, .65, .5), "YuanStain": (.70, .69, .66, .7, .6, .6), "WhiteTile": (.72, .715, .69, .5, .4, .5), "CapStone": (.72, .71, .68, .55, .75, .6), "Marble": (.78, .77, .75, .5, .4, .5), "WhiteStrip": (.74, .73, .70, .5, .65, .5),
       "StandWhite": (.76, .75, .72, .65, .9, .6), "StandYellow": (.80, .80, .82, .55, .75, .5), "HistTrimL": (.80, .79, .76, .5, .8, .5), "Concrete": (.80, .80, .78, .5, 0, .5), "RoofGrey": (.68, .67, .65, .9, 0, .7), "GateStoneC": (.86, .86, .85, .4, .55, .5), "BaseTile": (.84, .83, .80, .5, .35, .5),
       "Slab": (.60, .59, .57, .5, 0, .4), "AluPanel": (.78, .78, .77, .45, .35, .4),      # 文昌楼前广场的石板、铝板
       "Panel": (1, 1, 1, .06, .05, .10), "PanelH": (1, 1, 1, .06, .05, .10), "RedMesh": (1, 1, 1, .1, .05, .15), "GymWhite": (.80, .79, .77, .30, .28, .28), "GymWhiteD": (.72, .71, .69, .4, .3, .3), "GymGrey": (.82, .80, .77, .28, .22, .28), "GymGreyS": (.82, .80, .77, .4, .25, .3), "GymGreyD": (.85, .84, .82, .3, .2, .3)}
AGE = .50      # 旧的程度：0 是照片里那种干净样子，1 是上面的表原样。用户看了 1 说「旧过头了」，看了 0 和 .22 都说「太新」（2026-12-24）
OLD = {n: (*(1 - (1 - q) * AGE for q in v[:3]), SURFACES[n][3] + (v[3] - SURFACES[n][3]) * AGE, v[4] * .85, v[5] * .75) for n, v in OLD.items()}
SURFACES.update({n: (t, size, r, round(OLD[n][3], 3), tuple(round(a * b, 4) for a, b in zip(tint, OLD[n]))) for n, (t, size, r, _, tint) in SURFACES.items() if n in OLD})
# 白漆、不锈钢、铝框也没有这么亮
PAINTS.update({n: (tuple(round(q * (1 - (1 - k) * AGE), 4) for q in c), r, metal, max(d, dirt * AGE)) for n, k, dirt in (("PaintWhite", .70, .55), ("SteelWhite", .74, .5), ("RailWhite", .74, .5), ("Alu", .78, .35), ("Steel", .80, .3), ("TrimWhite", .72, .3), ("GoldPale", .78, .3)) for c, r, metal, d in (PAINTS[n],)})
# 会落叶、只在某季开花的：春夏秋冬各剩几成（八分之一一档）
SHOW = {"LeafPagoda": (.88, 1, .88, 0), "LotusStem": (0, 1, 1, .9), "LotusCore": (0, 1, 0, 0), "LotusPod": (0, 1, 1, 1), "LeafGinkgo": (.75, 1, .9, 0), "LeafMeta": (.8, 1, .95, .05), "LeafLotus": (.13, 1, .75, .13), "LotusPetal": (0, 1, .13, 0), "LeafWillow": (.9, 1, .85, .05), "LeafCherry": (.13, 1, .75, 0), "LeafSakura": (1, 0, 0, 0), "LeafPlum": (.9, 1, .75, .05), "LeafFeather": (.9, 1, .8, .12), "LeafVine": (.75, 1, .75, 0), "LeafWist": (1, 0, 0, 0), "LeafIvy": (.9, 1, .9, .15), "LeafDry": (.38, .13, 1, .75), "LeafDryB": (.38, .13, 1, .75), "LeafFallen": (0, 0, 1, .4), "LeafFallenB": (0, 0, 1, .3), "LeafFallenG": (0, 0, 1, .4)}
# 冬天的积雪：1 是盖满，中间是斑驳，0 是室内或者有顶的地方。没写的是 1
SNOW = {"PvRed": .42, "PvGreen": .42, "PvWhite": .42, "PvYellow": .42, "PvRedD": .42, "PvGreenD": .42, "PvWhiteD": .42, "PvYellowD": .42, "NorthSigns": .1, "OutAsphalt": .30, "CrossRed": .42, "CrossYellow": .42, "CrossWhite": .42, "CrossRedD": .42, "CrossYellowD": .42, "CrossWhiteD": .42, "IronBrown": .5, "PondWater": 0, "HistPaveA": .42, "HistPaveB": .42, "HistPaveC": .42, "HistPaveD": .42, "BridgePaveA": .42, "BridgePaveB": .42, "BridgePaveC": .42, "CurtainBlue": 0, "CurtainBlack": 0, "BlindWhite": 0, "RoomDark": 0, "RoomGrey": 0, "Pelmet": 0, "StepStone": .5, "StepEdge": .5, "DormCurtain": 0, "Curtain": 0, "Rubber": .6, "RubberD": .6, "RubberN": .6, "LineWorn": .5, "Acrylic": .6, "AcrylicD": .6, "CourtRed": .6, "ApronPink": .5, "StepOld": .45, "Floor": 0, "Floor2": 0, "Drain": 0, "Water": 0, "Asphalt": .30, "LineWhite": .30, "LineYellow": .30, "RoadFire": 0, "Paving": .42, "PavingEdge": .42, "PavingWhite": .42, "CrazyPave": .40, "Court": .40, "FanPave": .40, "PaverRed": .5,
        "GraniteSteps": .34, "StepBeige": .34, "GraniteDark": .2, "SlabWalk": .5, "Curb": .8, "BoardWood": .55, "BoardWoodB": .55, "RedWood": .6, "Bark": .6, "AsphaltPatch": .30, "AsphaltDark": .30, "AsphaltDust": .30, "SlabWalkB": .5, "CourtB": .40, "Mortar": .40, "StoneGrey1": .40, "StoneGrey2": .40, "StonePink": .40, "StoneWhite": .40, "StoneRust": .40, "StoneDark": .40, "PatchPink": .42, "Silt": .5, "Tar": .1, "Rust": .2, "World_asphalt": .30, "World_paving": .42, "World_track": .6, "World_stone": .6, "Red": 0, "Dark": .6}
# 雨水痕：窗台、檐口下面往下淌的黑印子，浅色墙上最明显（P0014、V0001:514）
STREAK = {"GateStone": .6, "GateStoneB": .6, "GateStoneC": .5, "GateStoneD": .5, "YuanWhite": .6, "YuanGrey": .5, "PavYellow": .45, "BridgeBlockA": .7, "BridgeBlockB": .7, "HeStone": .5, "BedStone": .5, "G3Brick": .22, "G3BrickD": .22, "G3BrickN": .15, "WhiteStrip": .6, "CapStone": .75, "PlanterCream": .5, "StatueStone": .6, "HistBrick": .5, "HistTrim": .7, "HistTrimL": .8, "Bronze": .5, "TechWhite": 0.42, "TechWhiteD": 0.45, "TechWhiteN": 0.35, "TechPeach": 0.4, "BluePanel": .5, "DormCream": .42, "DormCreamD": .45, "DormCreamN": .35, "DormPink": .45, "DormGable": .45, "DormGableD": .45, "DormGableN": .35, "StandWhite": .9, "StandYellow": .7, "StandYellowD": .6, "BrickPink": .6, "AcOld": .6, "BaseTile": .25, "AluPanel": .3, "SquareTileT": .2, "SquareTileTD": .2, "PanelWhite": .2, "SquareTile": .2, "SquareTileP": .25, "SquareTileD": .5, "SquareTileN": .4, "TowerStucco": .5, "TowerStuccoD": .5, "StepBeige": .4, "GymWhite": .35, "GymWhiteD": .35, "GymGrey": .35, "GymGreyD": .3, "GymGreyS": .35, "WhiteTile": .85, "PaintWhite": .70, "Concrete": .8, "Terracotta": .55, "Terracotta2": .7, "PinkStucco": .75, "PinkDeep": .6, "Panel": .35, "PanelH": .35, "AluPanel": .4, "GreyBrick": .5, "RailStone": .7, "Marble": .6, "BankStone": .6, "BridgeSide": .8, "Cream": .5, "TrunkWhite": .5, "GraniteMaroon": .25, "Facade": .7}
STREAK.update({n: v[4] for n, v in OLD.items()})
GLOW = {"GlassDark": .6, "GlassDarkB": 1.0, "GlassWarm": 1.5, "Lamp": 12.0, "Glass": .85, "GlassCurve": .75, "GlassTeal": .8, "GlassTower": .75, "Frosted": 1.2, "GlassLit": 2.2, "LedGold": 60.0, "LedGoldD": 26.0}  # 晚上自己发亮的
GLOWCOL = {"LedGold": (1.0, .29, .018), "LedGoldD": (1.0, .27, .015), "GlassLit": (.90, .96, 1.0), "Lamp": (.88, .96, 1.0)}  # 灯的颜色：文昌楼灯带是金黄，顶层灯和路灯是冷白（用户给的 2026-06-24 夜景）
NOHIT = ("WenchangGlow", "TeachTrim", "GardenVines", "YardVines", "RiverWater", "PondWater", "PondNWater", "Skyline", "AirPetal", "AirLeaf", "AirSnow")  # 看得见、碰不着
WALK = ("RiverRails", "Grounds", "GateSouth", "SouthSite", "TeachRows", "RiverGarden", "NorthMisc", "NorthSite", "NorthGate", "PondN", "Ponds", "G3", "Wenchang", "Sports", "Canteen", "Tech", "SmallHall", "Shops", "DormN", "DormM", "DormS", "DormU", "Gym", "River", "TrackN", "Wenyan", "Wensheng", "TeachCentre", "Groves", "History")  # 棱角磨损后面数多，开 Nanite；人要踩、要撞，后备模型保留全部面
NOSHADOW = ("RiverWater", "PondWater", "PondNWater", "WenchangGlow")  # 水面和灯带不投影。没开 Nanite 的大块模型一投影，刚进游戏时就冒「非 Nanite 标记工作队列溢出」
SMOOTH = ("GardenVines", "YardVines", "Skyline", "TeachTrim", "RowBoat", "Oar", *WALK)  # 不是草木，但面多，也开 Nanite
PLANTS = ("UmbA", "UmbB", "UmbC", "CampA", "CampB", "CampC", "DiscA", "DiscB", "PineE", "PineF", "MetaA", "MetaB", "GinkoA", "GinkoB", "FallG", "FallR", "FeatherA", "FeatherB", "RoundA", "RoundB", "ClipA", "ClipB", "ClipC", "ClipH", "ClipI", "PineC", "PineD", "PineT", "PineU", "TreeR", "Osmanthus", "OsmanthusB", "PineBush", "PineBushB", "LotusA", "LotusB", "LotusC", "MatA", "MatB", "MatC", "RootA", "RootB", "RootC", "RootD", "IvyA", "IvyB", "WaterWeed", "FallA", "FallB", "CherryD", "CherryE", "CherryF", "HedgeC", "HedgeD", "HedgeE", "HedgeF", "BallC", "BallD", "BallE", "BallG", "GrassC", "WeedA", "WeedB", "TreeG", "TreeH", "TreeI", "TreeJ", "CherryA", "CherryB", "CherryC", "PetalA", "PetalB", "WillowA", "WillowB", "Mound", "LitterA", "LitterB", "Cedar", "TreeF", "TreeA", "TreeB", "TreeC", "TreeD", "TreeE", "TreeM", "TreeP", "Palm", "HedgeA", "HedgeB", "BallA", "BallB", "RockA", "RockB", "GrassA", "GrassB")
# 全校白模地面换成真实材质（按世界坐标铺）：白模颜色 → 贴图
WORLD = {"asphalt": ("Asphalt", 3, 0, (.545, .540, .462)), "paving": ("Paving", 2, .3, (.66, .78, .84)), "ground": ("Turf", 2, .25, (.51, .40, .57)),
         "grass": ("Turf", 2, .25, (.51, .40, .57)), "track": ("Asphalt", 4, .3, (2.7, .60, .52)), "stone": ("Curb", 2, .3, (.70, .68, .62))}


# 还没细做的楼（白模）先贴上带窗的外墙：白模颜色 → (染色, 一张图几米)
FACADE = {"white": ((1.10, 1.14, 1.20), 27), "cream": ((1.08, 1.02, .90), 25), "grey": ((.72, .80, .86), 34), "brick": ((.72, .42, .34), 28)}


def _import(files, folder, setup=None):
    tasks = []
    for f in files:
        t = unreal.AssetImportTask()
        for k, v in dict(filename=f, destination_path=folder, automated=True, replace_existing=True, save=False).items():
            t.set_editor_property(k, v)
        tasks.append(t)
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks(tasks)
    return len(tasks)


def textures(only=None):
    files = [f for f in sorted(glob.glob(GEN + "/textures/T_*.png")) if not only or os.path.basename(f).split("_")[1] in only]
    sets, bad = {}, []
    for f in files:
        sets.setdefault(os.path.basename(f).split("_")[1], []).append(f)
    for k, part in sets.items():  # 一套一套来：一张 4K 图编译要 330 MB，二十几张一起编会把内存撑爆、编辑器卡死（2026-12-24 发生过，占到 47 GB）
        _texture_set(part, bad)
        unreal.SystemLibrary.execute_console_command(None, "Editor.AsyncAssetCompilationFinishAll")
        EAL.save_directory(ROOT + "/Textures", only_if_is_dirty=True)
        unreal.SystemLibrary.collect_garbage()
    return len(files), bad


def _texture_set(files, bad):
    _import(files, ROOT + "/Textures")
    for f in files:
        n = os.path.basename(f)[:-4]
        t = unreal.load_asset(ROOT + "/Textures/" + n)
        if not t:
            bad.append(n)
            continue
        kind = n.rsplit("_", 1)[1]
        if kind == "N":
            t.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_NORMALMAP)
        elif kind == "ORM":
            t.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_MASKS)
        else:  # 发蓝的彩图会被误认成法线贴图，这里写死
            t.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_DEFAULT)
        t.set_editor_property("srgb", kind == "D")
        if n == "T_ChainLink_D":  # 远处的细铁丝在小图里会整片消失，按覆盖率放大
            t.set_editor_property("alpha_coverage_thresholds", unreal.Vector4(0, 0, 0, .333))
        t.set_editor_property("never_stream", True)  # 全部常驻显存（约 600 MB）。流送会把水磨石这类细纹理只加载到几十像素，近看是糊的


def _new(name, cls=unreal.Material, fac=unreal.MaterialFactoryNew):
    path = ROOT + "/Materials/" + name
    if EAL.does_asset_exist(path):
        return unreal.load_asset(path), False
    return unreal.AssetToolsHelpers.get_asset_tools().create_asset(name, ROOT + "/Materials", cls, fac()), True


OLDWALL = """
struct Q {
  float h(float3 p) { p = frac(p * .1031); p += dot(p, p.zyx + 31.32); return frac((p.x + p.y) * p.z); }
  float v(float3 p) {
    float3 i = floor(p), f = frac(p); f = f * f * (3 - 2 * f);
    return lerp(lerp(lerp(h(i), h(i + float3(1, 0, 0)), f.x), lerp(h(i + float3(0, 1, 0)), h(i + float3(1, 1, 0)), f.x), f.y),
                lerp(lerp(h(i + float3(0, 0, 1)), h(i + float3(1, 0, 1)), f.x), lerp(h(i + float3(0, 1, 1)), h(i + float3(1, 1, 1)), f.x), f.y), f.z);
  }
} q;
float side = A * saturate(1.35 - abs(N.z) * 1.9);
[branch] if (side < .01) return C;
float3 p = P * .01 + 512;                                                    // 米
float a = q.v(p * float3(.15, .15, .21)), b = q.v(p * float3(.47, .47, .39) + 17.1), c = q.v(p * float3(1.9, 1.9, 1.4) + 5.3);
float d = lerp(q.v(p * float3(8.5, 8.5, 6.5) + 41.7), .5, saturate(Z / 5000));     // 十几厘米一块的花，远了淡掉免得闪
float run = q.v(float3(p.xy * 2.6, p.z * .14) + 29.3);                       // 竖着淌开的
float m = a * .37 + b * .29 + c * .21 + d * .13;
float film = smoothstep(.33, .70, m);
float wash = smoothstep(.55, .90, run) * smoothstep(.42, .66, a * .55 + b * .45);
float low = 1 - smoothstep(0, .35 + .75 * b + .30 * c, p.z - 512.12);
float3 k = lerp(1, float3(.73, .69, .605), film * .85);
k *= lerp(1, float3(.76, .73, .67), wash * .55);
k *= lerp(1, float3(.64, .57, .48), low * .60);
k *= 1 + .06 * smoothstep(.45, .25, m);
return C * lerp(1, k, side);
"""
# 哪些墙有这层老膜，多重（1 是二十年没刷过的抹灰墙；文昌楼、体育馆新一点）
OLDAMT = {"DormWall": 1.0, "Stucco": .9, "Roughcast": .9, "ShopTile": .8, "WhiteTile": .8, "WhiteStrip": .85, "BrickTile": .8, "HistBrick": .85, "Terracotta": .75, "Concrete": .7, "OldConcrete": .7, "BaseTile": .6, "GreyBrick": .7, "BrownStone": .5, "SquareTile": .7,
          "GraniteRed": .35, "City": .8, "Panel": .5, "PanelH": .5, "RedMesh": .4, "GymWhite": .55, "GymGrey": .45, "AluPanel": .5, "RoofBlue": .5}

OLDPAINT = {"PaintWhite": 1.0, "RailWhite": .7, "TrimWhite": .7, "SteelWhite": .8, "Cream": .8, "BluePanel": .7, "CityTrim": .8, "Alu": .4}      # 落水管、雨棚、栏杆这些刷漆的


class G:
    """少写几行的材质连线工具。"""

    def __init__(self, m):
        self.m, self.y = m, 0
        mel.delete_all_material_expressions(m)

    def n(self, kind, **kw):
        e = mel.create_material_expression(self.m, getattr(unreal, "MaterialExpression" + kind), -1200 + (self.y % 5) * 200, self.y * 60)
        self.y += 1
        for k, v in kw.items():
            e.set_editor_property(k, v)
        return e

    def link(self, a, b, pin="", out=""):
        if not mel.connect_material_expressions(a, out, b, pin):
            raise RuntimeError("连不上 %s.%s → %s.%s" % (a.get_name(), out, b.get_name(), pin))
        return b

    def op(self, kind, a, b, ao="", bo="", **kw):
        e = self.n(kind, **kw)
        self.link(a, e, "A", ao)
        self.link(b, e, "B", bo)
        return e

    def lerp(self, a, b, t, ao="", bo="", to=""):
        e = self.op("LinearInterpolate", a, b, ao, bo)
        return self.link(t, e, "Alpha", to)

    def s(self, name, v):
        return self.n("ScalarParameter", parameter_name=name, default_value=v)

    def v(self, name, v):
        return self.n("VectorParameter", parameter_name=name, default_value=unreal.LinearColor(*v, *(() if len(v) == 4 else (1,))))

    def tex(self, name, t, uv=None):
        e = self.n("TextureSampleParameter2D", parameter_name=name, texture=unreal.load_asset(ROOT + "/Textures/" + t))
        kind = t.rsplit("_", 1)[1]
        e.set_editor_property("sampler_type", {"D": unreal.MaterialSamplerType.SAMPLERTYPE_COLOR, "N": unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL,
                                               "ORM": unreal.MaterialSamplerType.SAMPLERTYPE_MASKS}[kind])
        if uv:
            self.link(uv, e, "UVs")
        return e

    def out(self, a, prop, o=""):
        if not mel.connect_material_property(a, o, prop):
            raise RuntimeError("接不上输出 %s" % prop)

    def wear(self, cm=95.0):
        """小尺度的磨损：几十厘米一块的深浅不匀，用来打散粗糙度。漆面和金属没有它就像塑料。"""
        pos, nz = self.n("WorldPosition"), self.up()
        xy, z = self.n("ComponentMask", r=True, g=True, b=False, a=False), self.n("ComponentMask", r=False, g=False, b=True, a=False)
        self.link(pos, xy), self.link(pos, z)
        dot = self.n("DotProduct")
        self.link(xy, dot, "A"), self.link(self.n("Constant2Vector", r=1.0, g=.83), dot, "B")
        side = self.n("AppendVector")
        self.link(self.op("Divide", dot, self.n("Constant", r=cm)), side, "A"), self.link(self.op("Divide", z, self.n("Constant", r=cm * 1.6)), side, "B")
        a = self.tex("WearSide", "T_Macro_ORM", side)
        b_ = self.tex("WearFlat", "T_Macro_ORM", self.op("Divide", xy, self.n("Constant", r=cm)))
        return self.lerp(a, b_, nz, "B", "B")

    def worn(self, col, uv):
        """凑近看的旧：棱上露底掉漆（模型顶点色里带「离棱多近」，见 gen/worn.py）、每块料深浅不同、细裂缝、污点。uv 按米。返回 (颜色, 露底多少)。"""
        vc = self.n("VertexColor")
        t = self.tex("WearTex", "T_Wear_ORM", self.op("Divide", uv, self.n("Constant", r=1.3)))
        x_, y_, sw = self.n("ComponentMask", r=True, g=False, b=False, a=False), self.n("ComponentMask", r=False, g=True, b=False, a=False), self.n("AppendVector")
        self.link(uv, x_), self.link(uv, y_), self.link(y_, sw, "A"), self.link(x_, sw, "B")
        t2 = self.tex("WearTurn", "T_Wear_ORM", self.op("Divide", sw, self.n("Constant", r=2.17)))      # 转 90 度、换个大小再叠一遍，按大块深浅轮着用，看不出 1.3 米一重复
        far = self.tex("WearFar", "T_Wear_ORM", self.op("Divide", uv, self.n("Constant", r=7.9)))
        code = """
T = lerp(T, U, smoothstep(.40, .60, F.r * .6 + F.b * .4));
float3 v = V.r + V.g + V.b < .004 ? float3(1, 1, 1) : V.rgb;   // 没写磨损标记的面，引擎给的是全 0：当成干净的，不是「全脏全磨」
float e = 1 - v.r, tone = v.g > .985 ? 0 : v.g - .47;
float3 c = C * (1 + tone * P.x);
float w = saturate((1 - v.b) * (.70 + .75 * F.r));
c *= lerp(float3(1, 1, 1), float3(.52, .49, .43), w);
float cr = saturate(T.g * 1.5) * lerp(.35, 1, F.b);
c *= 1 - .62 * cr * P.y;
c *= 1 - saturate(T.b * (.35 + F.r)) * P.z;
c *= 1 + (F.r - .5) * .30 * P.z;
float grime = smoothstep(.08, .55, e) * (1 - smoothstep(.55, .95, e)) * F.r;
c *= 1 - .38 * grime * min(P.w * 2, 1);
float k = saturate((e * 1.22 + T.r * .75 + (F.r - .5) * .55 - 1.45) * 7) * P.w;
float s = saturate((T.r * .72 + F.r * .5 - 1.10 + .12 * Q) * 9) * saturate(Q);
k = max(k, s);
return float4(lerp(c, E * (.72 + .56 * T.b + .3 * (F.r - .5)), k), k);
"""
        e = self.custom(code, {"C": col, "V": (vc, ""), "T": (t, "RGB"), "U": (t2, "RGB"), "F": (far, "RGB"), "P": (self.v("Worn", (.3, .4, .4, .6)), "RGBA"), "Q": self.s("Flake", 0.0), "E": self.v("EdgeCol", (.30, .285, .26))}, 3, "worn")
        T = unreal.CustomMaterialOutputType
        e.set_editor_property("output_type", T.CMOT_FLOAT4)
        c, k = self.n("ComponentMask", r=True, g=True, b=True, a=False), self.n("ComponentMask", r=False, g=False, b=False, a=True)
        self.link(e, c), self.link(e, k)
        return c, k

    def mpc(self, name):
        """季节、昼夜、积雪：全场共用的一组数，由 BP_CampusEnv 改。"""
        e = self.n("CollectionParameter", collection=unreal.load_asset(ROOT + "/Materials/MPC_Campus"))
        e.set_editor_property("parameter_name", name)
        return e

    def custom(self, code, pins, n=3, name="Code"):
        """一段 HLSL。pins = {名字: 节点}；n 是输出几个数。"""
        T = unreal.CustomMaterialOutputType
        e = self.n("Custom", code=code, output_type={1: T.CMOT_FLOAT1, 2: T.CMOT_FLOAT2, 3: T.CMOT_FLOAT3}[n], description=name)
        ins = []
        for k in pins:
            q = unreal.CustomInput()
            q.set_editor_property("input_name", k)
            ins.append(q)
        e.set_editor_property("inputs", ins)
        for k, x in pins.items():
            x, out = x if isinstance(x, tuple) else (x, "")
            self.link(x, e, k, out)
        return e

    def four(self, prefix, vec=True):
        """四季加权：prefix + Sp/Su/Au/Wi 四个参数。"""
        r = None
        for k, w in (("Sp", "Spring"), ("Su", "Summer"), ("Au", "Autumn"), ("Wi", "Winter")):
            e = self.op("Multiply", self.v(prefix + k, (1, 1, 1)) if vec else self.s(prefix + k, 1.0), self.mpc(w))
            r = self.op("Add", r, e) if r else e
        return r

    def snowy(self, col, w):
        """朝上的面积雪，返回 (颜色, 雪有多少)。w 是 0～1 的杂纹，雪薄的地方露出地面。"""
        k = self.op("Multiply", self.op("Subtract", self.op("Multiply", self.op("Multiply", self.mpc("Snow"), self.s("SnowAmt", 1.0)), self.n("Constant", r=2.0)), w), self.n("Constant", r=2.2))
        u = self.link(self.op("Subtract", self.op("Multiply", self.up(), self.n("Constant", r=2.2)), self.n("Constant", r=1.0)), self.n("Saturate"))
        f = self.op("Multiply", self.link(k, self.n("Saturate")), u)
        return self.lerp(col, self.n("Constant3Vector", constant=unreal.LinearColor(.70, .73, .78, 1)), f), f

    def up(self):
        """朝上的面是 1，竖直的面是 0。"""
        z = self.n("ComponentMask", r=False, g=False, b=True, a=False)
        self.link(self.n("VertexNormalWS"), z)
        return self.link(z, self.n("Saturate"))

    def foot(self):
        """离地半米以内：越低越大。"""
        z = self.n("ComponentMask", r=False, g=False, b=True, a=False)
        self.link(self.n("WorldPosition"), z)
        h = self.op("Divide", self.op("Subtract", z, self.n("Constant", r=8.0)), self.n("Constant", r=55.0))
        return self.link(self.link(h, self.n("Saturate")), self.n("OneMinus"))

    def streaks(self, col):
        """竖墙上的雨水痕，按世界坐标铺，不跟着模型重复。"""
        pos = self.n("WorldPosition")
        xy, z = self.n("ComponentMask", r=True, g=True, b=False, a=False), self.n("ComponentMask", r=False, g=False, b=True, a=False)
        self.link(pos, xy), self.link(pos, z)
        dot = self.n("DotProduct")
        self.link(xy, dot, "A"), self.link(self.n("Constant2Vector", r=1.0, g=.83), dot, "B")
        uv = self.n("AppendVector")
        self.link(self.op("Divide", dot, self.n("Constant", r=900.0)), uv, "A"), self.link(self.op("Divide", z, self.n("Constant", r=-610.0)), uv, "B")
        t = self.tex("StreakTex", "T_Streak_ORM", uv)
        far = self.tex("StreakFar", "T_Streak_ORM", self.op("Add", self.op("Multiply", uv, self.n("Constant2Vector", r=.293, g=.187)), self.n("Constant2Vector", r=.37, g=.61)))
        amt = self.op("Multiply", self.s("Streak", 0.0), self.link(self.up(), self.n("OneMinus")))
        mask = self.custom("return T.r * saturate(F.g * 3.2 - 1.9);", {"T": (t, "RGB"), "F": (far, "RGB")}, 1, "patchy")      # 只在少数几片墙上露出来，三十米内不重样
        col = self.lerp(col, self.op("Multiply", col, self.n("Constant3Vector", constant=unreal.LinearColor(.62, .59, .53, 1))), self.op("Multiply", mask, amt))
        mix = self.custom("return saturate(T.g * .35 + F.g * .65);", {"T": (t, "RGB"), "F": (far, "RGB")}, 1, "broad")
        tone = self.lerp(self.n("Constant3Vector", constant=unreal.LinearColor(.90, .88, .845, 1)), self.n("Constant3Vector", constant=unreal.LinearColor(1.06, 1.065, 1.07, 1)), mix)
        return self.op("Multiply", col, self.lerp(self.n("Constant", r=1.0), tone, amt))

    def aged(self, col, w):
        """墙根溅的泥、朝上的面积的灰。Dust 控制强弱，地面类材质设 0。"""
        amt, nz = self.s("Dust", .5), self.up()
        side = self.link(nz, self.n("OneMinus"))
        f = self.op("Multiply", self.op("Multiply", self.foot(), side), self.op("Multiply", w, amt))
        col = self.lerp(col, self.op("Multiply", col, self.n("Constant3Vector", constant=unreal.LinearColor(.34, .29, .24, 1))), self.link(self.op("Multiply", f, self.n("Constant", r=1.7)), self.n("Saturate")))
        t = self.op("Multiply", self.op("Multiply", nz, w), self.op("Multiply", amt, self.n("Constant", r=.8)))
        return self.lerp(col, self.n("Constant3Vector", constant=unreal.LinearColor(.17, .155, .14, 1)), self.link(t, self.n("Saturate")))

    def oldwall(self, col):
        """老外墙：十几二十年没刷过，成片发灰发黄、有的地方晒白，几处雨水往下淌开的软印子，墙脚溅泥。全按世界坐标现算，不用贴图，走到哪都不重样。Old 控制强弱（0 不算）。"""
        return self.custom(OLDWALL, {"C": col, "P": self.n("WorldPosition"), "N": self.n("VertexNormalWS"), "A": self.s("Old", 0.0), "Z": self.n("PixelDepth")}, 3, "oldwall")

    def grime(self):
        """按世界坐标的大块深浅变化：竖直方向拉长，像雨水痕。同一张墙砖贴图不会看出重复。"""
        pos = self.n("WorldPosition")
        xy, z = self.n("ComponentMask", r=True, g=True, b=False, a=False), self.n("ComponentMask", r=False, g=False, b=True, a=False)
        self.link(pos, xy), self.link(pos, z)
        dot = self.n("DotProduct")
        self.link(xy, dot, "A"), self.link(self.n("Constant2Vector", r=1.0, g=.83), dot, "B")
        side = self.n("AppendVector")
        self.link(self.op("Divide", dot, self.n("Constant", r=430.0)), side, "A")
        self.link(self.op("Divide", z, self.n("Constant", r=1900.0)), side, "B")
        flat = self.op("Divide", xy, self.n("Constant", r=1300.0))
        a = self.tex("Grime", "T_Concrete_ORM", side)
        d = self.tex("GrimeFlat", "T_Concrete_D", flat)
        mix = self.op("Multiply", a, d, "G", "R")
        return self.link(self.op("Multiply", mix, self.n("Constant", r=2.3)), self.n("Saturate"))


def _boat_params(m):
    """小船在哪：Boat = (x, y, 朝向弧度, 有没有船)，BoatV = 快慢 0～1。荷叶让开、水面起波纹都看它，由 BP_RowBoat 每帧写。"""
    v = list(m.get_editor_property("vector_parameters"))
    if "Boat" not in [str(p.get_editor_property("parameter_name")) for p in v]:
        p = unreal.CollectionVectorParameter()
        p.set_editor_property("parameter_name", "Boat"), p.set_editor_property("default_value", unreal.LinearColor(0, 0, 0, 0))
        m.set_editor_property("vector_parameters", v + [p])
    v = list(m.get_editor_property("scalar_parameters"))
    if "BoatV" not in [str(p.get_editor_property("parameter_name")) for p in v]:
        p = unreal.CollectionScalarParameter()
        p.set_editor_property("parameter_name", "BoatV"), p.set_editor_property("default_value", 0.0)
        m.set_editor_property("scalar_parameters", v + [p])


def collection():
    """全场共用的季节、昼夜参数。默认春天中午。"""
    path = ROOT + "/Materials/MPC_Campus"
    if EAL.does_asset_exist(path):
        m = unreal.load_asset(path)
        ps = list(m.get_editor_property("scalar_parameters"))
        if "Open" not in [str(p.get_editor_property("parameter_name")) for p in ps]:    # 头顶有没有遮挡：0 = 在屋檐下，不飘东西
            p = unreal.CollectionScalarParameter()
            p.set_editor_property("parameter_name", "Open"), p.set_editor_property("default_value", 1.0)
            m.set_editor_property("scalar_parameters", ps + [p])
        _boat_params(m)
        EAL.save_loaded_asset(m)
        return m
    m = unreal.AssetToolsHelpers.get_asset_tools().create_asset("MPC_Campus", ROOT + "/Materials", unreal.MaterialParameterCollection, unreal.MaterialParameterCollectionFactoryNew())
    ps = []
    for k, v in (("Spring", 1.0), ("Summer", 0.0), ("Autumn", 0.0), ("Winter", 0.0), ("Snow", 0.0), ("Night", 0.0), ("Open", 1.0)):
        p = unreal.CollectionScalarParameter()
        p.set_editor_property("parameter_name", k)
        p.set_editor_property("default_value", v)
        ps.append(p)
    m.set_editor_property("scalar_parameters", ps)
    _boat_params(m)
    return m


def masters():
    collection()
    made = []
    # 贴图类。M_World 不用模型的 UV，直接按世界坐标平铺，给地面用
    for name, masked in (("M_Surface", False), ("M_Sign", True), ("M_World", False), ("M_Facade", False)):
        m, _ = _new(name)
        g = G(m)
        if masked:
            m.set_editor_property("blend_mode", unreal.BlendMode.BLEND_MASKED)
            m.set_editor_property("two_sided", True)
        src = "SignWenyan" if masked else "Concrete"
        base = g.n("TextureCoordinate")
        if name == "M_World":
            base = g.n("ComponentMask", r=True, g=True, b=False, a=False)
            g.link(g.n("WorldPosition"), base)
            base = g.op("Divide", base, g.n("Constant", r=100.0))
        if name == "M_Facade":  # 还没细做的楼：按世界坐标把窗格贴到竖墙上，屋顶是灰的，先不当白方块
            pos, xy, z = g.n("WorldPosition"), g.n("ComponentMask", r=True, g=True, b=False, a=False), g.n("ComponentMask", r=False, g=False, b=True, a=False)
            g.link(pos, xy), g.link(pos, z)
            dot, base = g.n("DotProduct"), g.n("AppendVector")
            g.link(xy, dot, "A"), g.link(g.n("Constant2Vector", r=1.0, g=.95), dot, "B")
            g.link(g.op("Divide", dot, g.n("Constant", r=100.0)), base, "A"), g.link(g.op("Divide", z, g.n("Constant", r=-100.0)), base, "B")
        uv = g.op("Divide", base, g.s("Size", 1.0))
        d, nn, o = g.tex("D", "T_%s_D" % src, uv), g.tex("N", "T_%s_N" % src, uv), g.tex("ORM", "T_%s_ORM" % src, uv)
        col = g.op("Multiply", d, g.v("Tint", (1, 1, 1)), "RGB")
        if name in ("M_Surface", "M_World"):
            col = g.op("Multiply", col, g.four("Season"))
        if name == "M_Facade":
            col = g.lerp(col, g.n("Constant3Vector", constant=unreal.LinearColor(.15, .15, .15, 1)), g.up())
        if not masked:
            gr = g.lerp(g.n("Constant", r=1.0), g.grime(), g.s("Dirt", .3))
            col = g.op("Multiply", col, gr)
            wp = g.n("ComponentMask", r=True, g=True, b=False, a=False)
            g.link(g.n("WorldPosition"), wp)
            mac = g.tex("Macro", "T_Macro_ORM", g.op("Divide", wp, g.n("Constant", r=2600.0)))
            mic = g.tex("Macro2", "T_Macro_ORM", g.op("Divide", wp, g.n("Constant", r=710.0)))
            big = g.op("Add", g.op("Multiply", mac, g.n("Constant", r=.62), "R"), g.op("Multiply", mic, g.n("Constant", r=.62), "R"))
            big = g.op("Add", big, g.n("Constant", r=.38))
            col = g.op("Multiply", col, g.lerp(g.n("Constant", r=1.0), big, g.s("Macro", 0.0)))
            crk = g.op("Multiply", g.op("Multiply", mac, g.s("Crack", 0.0), "G"), g.n("Constant", r=.62))
            col = g.op("Multiply", col, g.link(crk, g.n("OneMinus")))
        rough = g.op("Multiply", o, g.s("Rough", 1.0), "G")
        if name in ("M_Surface", "M_World"):
            col, bare = g.worn(col, base)
            rough = g.lerp(rough, g.n("Constant", r=.92), bare)
        if not masked:
            w = g.wear(170.0)
            col = g.aged(g.streaks(g.oldwall(col) if name != "M_World" else col), w)
            sw = g.op("Add", g.op("Multiply", mac, g.n("Constant", r=.45), "B"), g.op("Multiply", mic, g.n("Constant", r=.38), "B"))
            sw = g.op("Add", sw, g.op("Multiply", w, g.n("Constant", r=.17)))  # 薄雪按大片深浅走，小斑点太密会像迷彩
            col, snow = g.snowy(col, sw)
            rough = g.link(g.op("Multiply", rough, g.lerp(g.n("Constant", r=.88), g.n("Constant", r=1.14), w)), g.n("Saturate"))
            rough = g.lerp(rough, g.n("Constant", r=.82), snow)
            # 晚自习：玻璃贴图是 4×4 间不同的屋子，随机约七成亮灯
            cell = g.link(g.op("Multiply", uv, g.n("Constant", r=4.0)), g.n("Floor"))
            h = g.n("DotProduct")
            g.link(cell, h, "A"), g.link(g.n("Constant2Vector", r=.3819, g=.7549), h, "B")
            lit = g.link(g.op("Multiply", g.op("Subtract", g.link(h, g.n("Frac")), g.n("Constant", r=.28)), g.n("Constant", r=50.0)), g.n("Saturate"))
            glow = g.op("Multiply", g.op("Multiply", g.mpc("Night"), g.s("Glow", 0.0)), lit)
            room = g.op("Multiply", g.op("Add", g.op("Multiply", d, g.n("Constant", r=1.9), "RGB"), g.n("Constant", r=.045)), g.v("GlowCol", (1.0, .90, .70)))
            g.out(g.op("Multiply", room, glow), MP.MP_EMISSIVE_COLOR)
        g.out(col, MP.MP_BASE_COLOR)
        if name in ("M_Surface", "M_World"):  # 走近了还能看见细麻点：叠一层 0.6 米一张的水泥颗粒
            fine = g.tex("Fine", "T_Wear_N", g.op("Divide", base, g.n("Constant", r=1.3)))
            nn_ = g.op("Add", nn, g.op("Multiply", g.op("Multiply", fine, g.n("Constant3Vector", constant=unreal.LinearColor(1, 1, 0, 1)), "RGB"), g.s("Detail", 0.0)), "RGB")
            g.out(nn_, MP.MP_NORMAL)
        else:
            g.out(nn, MP.MP_NORMAL, "RGB")
        g.out(g.s("Spec", .5), MP.MP_SPECULAR)
        g.out(rough, MP.MP_ROUGHNESS)
        g.out(o, MP.MP_METALLIC, "B")
        g.out(o, MP.MP_AMBIENT_OCCLUSION, "R")
        if masked:
            g.out(d, MP.MP_OPACITY_MASK, "A")
        m.set_editor_property("used_with_nanite", True)
        m.set_editor_property("used_with_instanced_static_meshes", True)
        mel.recompile_material(m)
        made.append(name)
    # 刷漆、金属、玻璃
    m, _ = _new("M_Paint")
    g = G(m)
    gr = g.grime()
    w = g.wear()
    col = g.op("Multiply", g.v("Color", (.5, .5, .5)), g.lerp(g.n("Constant", r=1.0), gr, g.s("Dirt", .3)))
    pu = g.n("TextureCoordinate")
    col, bare = g.worn(col, pu)
    fine = g.tex("Fine", "T_Wear_N", g.op("Divide", pu, g.n("Constant", r=1.3)))
    g.out(g.op("Add", g.op("Multiply", g.op("Multiply", fine, g.n("Constant3Vector", constant=unreal.LinearColor(1, 1, 0, 1)), "RGB"), g.s("Detail", 0.35)), g.n("Constant3Vector", constant=unreal.LinearColor(0, 0, 1, 1))), MP.MP_NORMAL)
    col, snow = g.snowy(g.aged(g.streaks(g.oldwall(col)), w), w)
    g.out(col, MP.MP_BASE_COLOR)
    g.out(g.op("Multiply", g.v("GlowCol", (1.0, .78, .50)), g.op("Multiply", g.op("Multiply", g.mpc("Night"), g.s("Glow", 0.0)), g.custom("return 1 + F * min(Z, 30000) / 4500;", {"Z": (g.n("PixelDepth"), ""), "F": (g.s("FarGlow", 0.0), "")}, 1, "far"))), MP.MP_EMISSIVE_COLOR)
    ro = g.lerp(g.link(g.op("Multiply", g.s("Rough", .5), g.lerp(g.n("Constant", r=.82), g.n("Constant", r=1.24), w)), g.n("Saturate")), g.n("Constant", r=.9), bare)
    g.out(g.lerp(ro, g.n("Constant", r=.82), snow), MP.MP_ROUGHNESS)
    g.out(g.op("Multiply", g.s("Metal", 0), g.link(bare, g.n("OneMinus"))), MP.MP_METALLIC)
    m.set_editor_property("used_with_nanite", True)
    m.set_editor_property("used_with_instanced_static_meshes", True)
    mel.recompile_material(m)
    return made + ["M_Paint", water_master()] + plant_masters()


CLEARS = {"HallGlass": ((.020, .036, .034), .42, .04), "ClearGlass": ((.012, .020, .020), .30, .04), "CanopyGlass": ((.16, .19, .185), .55, .22)}  # 名字: (颜色, 不透明度, 粗糙度)


HALO = """
float d = length(float2(abs(UV.x) - Pair, UV.y)), r = length(UV);     // UV 的单位就是米：离灯带中心多远
float px = Z * .0000078;                                              // 这么远处一个像素有多宽（米）
float w = max(.030, px * 1.25);
float core = 1 - smoothstep(w * .55, w * 1.45, d);
float glow = (.95 * exp(-d / (.085 + px * 1.6)) + .24 * exp(-d / (.30 + px * 2.5))) * (1 - smoothstep(.55, 1.08, r));
return Night * (Core * core * 3.4 + Col * glow * Amt);
"""


def halo():
    """灯带的光晕：贴着墙的加色面片。手机拍夜景时灯条会过曝、周围一圈金光；走多远灯条都至少有一个多像素宽，不会断成虚线。"""
    m, _ = _new("M_Halo")
    g = G(m)
    m.set_editor_property("blend_mode", unreal.BlendMode.BLEND_ADDITIVE), m.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_UNLIT)
    g.out(g.custom(HALO, {"UV": (g.n("TextureCoordinate"), ""), "Z": (g.n("PixelDepth"), ""), "Pair": (g.s("Pair", 0.0), ""), "Amt": (g.s("Amt", 1.0), ""), "Night": (g.mpc("Night"), ""),
                          "Core": (g.v("CoreCol", (1.0, .385, .025)), "RGB"), "Col": (g.v("GlowCol", (1.0, .32, .015)), "RGB")}, 3, "halo"), MP.MP_EMISSIVE_COLOR)
    mel.recompile_material(m)
    _mi("HaloGold", "M_Halo", {"Pair": 0.0, "Amt": 1.35}, {}), _mi("HaloGoldP", "M_Halo", {"Pair": .11, "Amt": 1.5}, {})


def clear_glass():
    """看得穿的玻璃：楼梯间、门厅幕墙、雨篷。里面是真的楼梯和走廊。"""
    m, _ = _new("M_Clear")
    g = G(m)
    m.set_editor_property("blend_mode", unreal.BlendMode.BLEND_TRANSLUCENT)
    m.set_editor_property("translucency_lighting_mode", unreal.TranslucencyLightingMode.TLM_SURFACE_PER_PIXEL_LIGHTING)
    m.set_editor_property("two_sided", True)
    g.out(g.v("Color", (.02, .03, .03)), MP.MP_BASE_COLOR), g.out(g.s("Opacity", .3), MP.MP_OPACITY), g.out(g.s("Rough", .05), MP.MP_ROUGHNESS)
    g.out(g.n("Constant", r=1.0), MP.MP_SPECULAR)
    mel.recompile_material(m)
    for n, (col, op, r) in CLEARS.items():
        _mi(n, "M_Clear", {"Opacity": op, "Rough": r}, {"Color": col})
    return len(CLEARS)


# 小船压过的荷叶：船身椭圆里的往两边让、往水下沉，边上的跟着歪一点；离船远的只随风轻轻晃
PRESS = """
float2 d = W.xy - Boat.xy;
float2 l = float2(d.x * cos(Boat.z) + d.y * sin(Boat.z), -d.x * sin(Boat.z) + d.y * cos(Boat.z));
float e = length(float2(l.x / 205, l.y / 82));
float k = (1 - smoothstep(.92, 1.55, e)) * Boat.w;
float h = max(W.z + 100, 0);
float2 side = normalize(d + float2(.01, 0));
float a = dot(W.xy, float2(.0061, .0047));
float2 sway = float2(sin(T * 1.1 + a), sin(T * .83 + a * 1.7)) * h * .022;
return float3(side * k * 34 + sway * (1 - k), -k * (h + 30) * saturate(k * 1.6));
"""
# 船边的水：一圈圈往外散的波纹，划快了船尾拖出人字形的浪
WAKE = """
float2 d = W.xy - Boat.xy;
float r = length(d);
if (r > 1500 || Boat.w < .5) return N;
float2 l = float2(d.x * cos(Boat.z) + d.y * sin(Boat.z), -d.x * sin(Boat.z) + d.y * cos(Boat.z));
float e = length(float2(max(abs(l.x) - 100, 0), l.y));
float2 dir = d / max(r, 1);
float wob = sin(l.x * .021 + l.y * .013) * .8;
float2 g = dir * sin(e * .115 - T * 3.4 + wob) * exp(-e / 190) * (.030 + .10 * V);
float back = saturate((-l.x - 60) / 120) * exp(l.x / 620);
float arm = (abs(l.y) - 34 + l.x * .30) / 26;
float2 sd = float2(-sin(Boat.z), cos(Boat.z)) * sign(l.y);
g += (sd * .9 + dir * .4) * sin(arm * 2.2 + sin(l.x * .06) * .7) * exp(-arm * arm * .55) * back * V * .34;
g += float2(sin(W.x * .11 + T * 2.1), cos(W.y * .13 - T * 1.7)) * exp(-pow(l.y / 42, 2)) * back * V * .10;
return float3(N.xy + g, N.z);
"""


HULL = """
if (Boat.w < .5) return 1;
float2 d = W.xy - Boat.xy;
if (dot(d, d) > 40000) return 1;
float c = cos(Boat.z), s = sin(Boat.z);
float2 q = float2(d.x * c + d.y * s, abs(-d.x * s + d.y * c));
float t = abs(q.x) / 182.0;
if (t > .9) return 1;
float h = 60 * pow(1 - pow(t, 2.7), .72) + 5.5, k = -20 + 30 * pow(t, 3.2), g = 30 + 20 * pow(t, 2.2);
if (k > -1) return 1;
float ca = 1 - pow(-k / (g - k), 1.087);
return q.y < h * pow(sqrt(saturate(1 - ca * ca)), .62) - 2.0 ? 0 : 1;
"""     # 船舱里不该看见池水：按 northpond.boat() 的船壳在水线上的外形挖掉


def water_master():
    """河水：深绿、不透明、几乎全靠反光；两层细波纹朝不同方向慢慢移动。"""
    m, _ = _new("M_Water")
    m.set_editor_property("used_with_nanite", True)     # 小船里的水要用：少了这个，整条船退回老式画法
    g = G(m)
    wp = g.n("ComponentMask", r=True, g=True, b=False, a=False)
    g.link(g.n("WorldPosition"), wp)
    ns = []
    for i, (size, sx, sy) in enumerate(((520.0, .010, .016), (230.0, -.020, .011))):
        pan = g.n("Panner", speed_x=sx, speed_y=sy)
        g.link(g.op("Divide", wp, g.n("Constant", r=size)), pan, "Coordinate")
        ns.append(g.tex("N%d" % i, "T_Ripple_N", pan))
    mix = g.lerp(ns[0], ns[1], g.n("Constant", r=.45), "RGB", "RGB")
    calm = g.op("Multiply", mix, g.n("Constant3Vector", constant=unreal.LinearColor(.075, .075, 1, 1)))
    g.out(g.custom(WAKE, {"N": calm, "W": g.n("WorldPosition"), "Boat": g.mpc("Boat"), "V": g.mpc("BoatV"), "T": g.n("Time")}, 3, "Wake"), MP.MP_NORMAL)
    m.set_editor_property("blend_mode", unreal.BlendMode.BLEND_MASKED)
    g.out(g.custom(HULL, {"W": g.n("WorldPosition"), "Boat": g.mpc("Boat")}, 1, "Hull"), MP.MP_OPACITY_MASK)
    mac = g.tex("Macro", "T_Macro_ORM", g.op("Divide", wp, g.n("Constant", r=2100.0)))
    g.out(g.lerp(g.v("Deep", (.006, .013, .008)), g.v("Murky", (.020, .034, .016)), mac, to="R"), MP.MP_BASE_COLOR)
    g.out(g.s("Rough", .045), MP.MP_ROUGHNESS)
    g.out(g.n("Constant", r=.6), MP.MP_SPECULAR)
    mel.recompile_material(m)
    return "M_Water"


LOTUS = ("LeafLotus", "LotusPetal", "LotusStem", "LotusCore", "LotusPod")       # 会给小船让路的


def plant_masters():
    """叶子：双面透光，每片颜色略有不同；草：根部暗、尖部亮。M_LeafFall 是会落叶、开花的，按季节藏掉一部分叶片。"""
    for name in ("M_Leaf", "M_LeafFall", "M_Lotus", "M_Grass"):
        m, _ = _new(name)
        g = G(m)
        m.set_editor_property("two_sided", True)
        m.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_TWO_SIDED_FOLIAGE)
        m.set_editor_property("used_with_instanced_static_meshes", True)
        m.set_editor_property("used_with_nanite", True)
        uv = g.n("TextureCoordinate")
        u, v = g.n("ComponentMask", r=True, g=False, b=False, a=False), g.n("ComponentMask", r=False, g=True, b=False, a=False)
        g.link(uv, u), g.link(uv, v)
        # u 的整数部分是叶子编号，加上每棵树自己的随机数，得到 0～1 的变化
        rnd = g.link(g.op("Add", g.op("Multiply", g.link(u, g.n("Floor")), g.n("Constant", r=.3819)), g.n("PerInstanceRandom")), g.n("Frac"))
        vary = g.lerp(g.n("Constant3Vector", constant=unreal.LinearColor(.62, .72, .75, 1)), g.n("Constant3Vector", constant=unreal.LinearColor(1.3, 1.18, .85, 1)), rnd)
        if name in ("M_LeafFall", "M_Lotus"):
            m.set_editor_property("blend_mode", unreal.BlendMode.BLEND_MASKED)
        if name != "M_Grass":
            back = g.link(g.link(g.n("TwoSidedSign"), g.n("OneMinus")), g.n("Saturate"))
            half = g.op("Add", g.op("Multiply", v, g.n("Constant", r=.5)), g.op("Multiply", back, g.n("Constant", r=.5)))
            tuv = g.n("AppendVector")
            g.link(u, tuv, "A"), g.link(half, tuv, "B")
            d, nn = g.tex("D", "T_Leaf_D", tuv), g.tex("N", "T_Leaf_N", tuv)
            tone = g.lerp(d, g.n("Constant3Vector", constant=unreal.LinearColor(.5, .5, .5, 1)), g.s("Flat", 0.0), "RGB")
            col = g.op("Multiply", g.op("Multiply", tone, g.v("Tint", (1, 1, 1))), vary)
            g.out(nn, MP.MP_NORMAL, "RGB")
        else:
            col = g.op("Multiply", g.lerp(g.v("Root", (.018, .028, .008)), g.v("Tint", (.12, .19, .035)), v), vary)
        tint = g.four("Season")
        col = g.op("Multiply", col, tint)
        thru = g.op("Multiply", g.op("Multiply", g.v("Through", (.12, .22, .03)), vary), tint)
        # 雪：朝上的叶片和草尖
        k = g.op("Multiply", g.mpc("Snow"), g.s("SnowAmt", .75))
        f = g.op("Multiply", v, k) if name == "M_Grass" else g.op("Multiply", g.link(g.op("Subtract", g.op("Multiply", g.up(), g.n("Constant", r=2.4)), g.op("Add", rnd, g.n("Constant", r=.35))), g.n("Saturate")), k)
        g.out(g.lerp(col, g.n("Constant3Vector", constant=unreal.LinearColor(.68, .71, .76, 1)), f), MP.MP_BASE_COLOR)
        g.out(g.lerp(thru, g.n("Constant3Vector", constant=unreal.LinearColor(.10, .11, .12, 1)), f), MP.MP_SUBSURFACE_COLOR)
        if name == "M_Lotus":
            wp = g.n("WorldPosition")
            wp.set_editor_property("world_position_shader_offset", unreal.WorldPositionIncludedOffsets.WPT_EXCLUDE_ALL_SHADER_OFFSETS)
            g.out(g.custom(PRESS, {"W": wp, "Boat": g.mpc("Boat"), "T": g.n("Time")}, 3, "Press"), MP.MP_WORLD_POSITION_OFFSET)
        if name in ("M_LeafFall", "M_Lotus"):
            r8 = g.link(g.op("Multiply", g.op("Add", g.link(u, g.n("Floor")), g.n("Constant", r=.5)), g.n("Constant", r=.125)), g.n("Frac"))
            g.out(g.link(g.op("Multiply", g.op("Subtract", g.four("Show", False), r8), g.n("Constant", r=100.0)), g.n("Saturate")), MP.MP_OPACITY_MASK)
        g.out(g.s("Rough", .45), MP.MP_ROUGHNESS)
        g.out(g.n("Constant", r=.08 if name == "M_Grass" else .24), MP.MP_SPECULAR)
        mel.recompile_material(m)
    return ["M_Leaf", "M_LeafFall", "M_Lotus", "M_Grass"]


def _mi(name, parent, scal, vec, tex=None):
    mi, new = _new("MI_" + name, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew)
    mel.set_material_instance_parent(mi, unreal.load_asset(ROOT + "/Materials/" + parent))
    for k, v in scal.items():
        mel.set_material_instance_scalar_parameter_value(mi, k, float(v))
    for k, v in vec.items():
        mel.set_material_instance_vector_parameter_value(mi, k, unreal.LinearColor(*v, *(() if len(v) == 4 else (1,))))
    for k in (("D", "N") if tex in ("Lotus", "LotusPetal") else ("D", "N", "ORM")) if tex else ():
        mel.set_material_instance_texture_parameter_value(mi, k, unreal.load_asset("%s/Textures/T_%s_%s" % (ROOT, tex, k)))
    mel.update_material_instance(mi)


def _seasonal(name):
    ks, d = ("Sp", "Su", "Au", "Wi"), {}
    for k, t in zip(ks, SEASON.get(name, EVER)):
        d["Season" + k] = t
    return d, dict(zip(("Show" + k for k in ks), SHOW[name])) if name in SHOW else {}


def _lawn(n):
    return dict(zip(("SeasonSp", "SeasonSu", "SeasonAu", "SeasonWi"), SURF_SEASON.get(n, ((1, 1, 1),) * 4)))


AIR_POS = """
float3 B = float3(1800, 1800, 1000);
float3 c = floor(W) + .5;
float r = frac(dot(c, float3(.0613, .0937, .1271)));
float r2 = frac(r * 17.31 + c.x * .0317);
float w = T * (Spin * (.6 + .8 * r)) + r * 6.283;
float3 v = float3(Wind * (.7 + .6 * r2), Wind * .55 * (.6 + .8 * r), -Fall * (.7 + .6 * r));
float3 p = c + v * T + Sway * float3(sin(w * .6 + r2 * 6.283), cos(w * .47 + r * 6.283), .25 * sin(w));
p = Cam + (frac((p - Cam) / B) - .5) * B;
float2 e = UV - .5;
float3 a = float3(cos(w), sin(w), .35 * sin(w * .7));
float3 b = normalize(cross(a, float3(sin(w * .8) * .6, cos(w * .53) * .6, 1)));
float near = saturate((distance(p, Cam) - 55) / 90);
float on = step(r2, Amt * Open) * near * step(p.z, Top);
if (AreaOn > .5) {
  float4 A[4] = {A0, A1, A2, A3};
  float k = 0;
  for (int i = 0; i < 4; i++) k = max(k, step(A[i].x, p.x) * step(A[i].y, p.y) * step(p.x, A[i].z) * step(p.y, A[i].w));
  on *= k;
}
return p + (normalize(a) * e.x * Len + b * e.y * Wid) * on * (.7 + .6 * r) - W + (on > 0 ? 0 : float3(0, 0, -90000));
"""


def air():
    """天上飘的花瓣、落叶、雪花：一盒子小片围着镜头转，位置全在材质里算。樱花瓣只在有樱花树的地方。"""
    m, _ = _new("M_Air")
    g = G(m)
    m.set_editor_property("two_sided", True), m.set_editor_property("blend_mode", unreal.BlendMode.BLEND_MASKED)
    m.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_TWO_SIDED_FOLIAGE)
    wp = g.n("WorldPosition")
    wp.set_editor_property("world_position_shader_offset", unreal.WorldPositionIncludedOffsets.WPT_EXCLUDE_ALL_SHADER_OFFSETS)
    pins = [("W", wp), ("Cam", g.n("CameraPositionWS")), ("T", g.n("Time")), ("UV", g.n("TextureCoordinate")), ("Amt", g.four("Show", False)), ("Open", g.mpc("Open"))]
    pins += [(k, g.s(k, v)) for k, v in (("Spin", 1.0), ("Wind", 40.0), ("Fall", 90.0), ("Sway", 25.0), ("Top", 1.0e6), ("Len", 2.0), ("Wid", 2.0), ("AreaOn", 0.0))]
    for i in range(4):
        k = g.n("VectorParameter", parameter_name="A%d" % i, default_value=unreal.LinearColor(0, 0, 0, 0))
        pins.append(("A%d" % i, k))
    e = g.n("Custom", code=AIR_POS, output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT3, description="AirPos")
    ins = []
    for k, _x in pins:
        q = unreal.CustomInput()
        q.set_editor_property("input_name", k)
        ins.append(q)
    e.set_editor_property("inputs", ins)
    for k, x in pins:
        g.link(x, e, k, "RGBA" if k in ("A0", "A1", "A2", "A3") else "")
    g.out(e, MP.MP_WORLD_POSITION_OFFSET)
    s_ = g.n("Custom", code="float2 e = (UV - .5) * 2; return 1 - length(float2(e.x, e.y * (1 + Tip * abs(e.x) * abs(e.x))));", output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT1, description="AirShape")
    q = [unreal.CustomInput(), unreal.CustomInput()]
    q[0].set_editor_property("input_name", "UV"), q[1].set_editor_property("input_name", "Tip")
    s_.set_editor_property("inputs", q)
    g.link(g.n("TextureCoordinate"), s_, "UV"), g.link(g.s("Tip", 0.0), s_, "Tip")
    g.out(g.op("Add", s_, g.n("Constant", r=.33)), MP.MP_OPACITY_MASK)
    g.out(g.v("Tint", (1, 1, 1)), MP.MP_BASE_COLOR), g.out(g.v("Through", (.3, .3, .3)), MP.MP_SUBSURFACE_COLOR), g.out(g.n("Constant", r=.7), MP.MP_ROUGHNESS), g.out(g.n("Constant", r=.1), MP.MP_SPECULAR)
    mel.recompile_material(m)
    import json as _j
    A = _j.load(open(GEN + "/petal_areas.json"))
    show = lambda i, v: {"Show" + k: (v if j == i else 0) for j, k in enumerate(("Sp", "Su", "Au", "Wi"))}  # noqa: E731
    _mi("AirPetal", "M_Air", {**show(0, .85), "Spin": 2.2, "Wind": 55, "Fall": 62, "Sway": 34, "Top": 520, "Len": 2.3, "Wid": 1.8, "Tip": .5, "AreaOn": 1}, {"Tint": (.80, .56, .62), "Through": (.42, .22, .28)})
    for i, q in enumerate(A):
        mel.set_material_instance_vector_parameter_value(unreal.load_asset(ROOT + "/Materials/MI_AirPetal"), "A%d" % i, unreal.LinearColor(*q[1:5]))
    _mi("AirLeaf", "M_Air", {**show(2, .55), "Spin": 2.6, "Wind": 75, "Fall": 95, "Sway": 45, "Top": 900, "Len": 6.5, "Wid": 3.2, "Tip": 1.2}, {"Tint": (.42, .17, .035), "Through": (.20, .07, .01)})
    _mi("AirSnow", "M_Air", {**show(3, 1.0), "Spin": 1.2, "Wind": 38, "Fall": 105, "Sway": 16, "Len": 1.25, "Wid": 1.25, "Tip": 0}, {"Tint": (.86, .88, .92), "Through": (.5, .52, .55)})
    return [unreal.load_asset(ROOT + "/Materials/MI_" + k) is not None for k in ("AirPetal", "AirLeaf", "AirSnow")]


def weather():
    """把三个「飘的东西」放进关卡：不投影子、没有碰撞、边界放到很大，免得镜头转开就被剔掉。"""
    b._need_level()
    act = b._actors()
    for a in act.get_all_level_actors():
        if a.get_actor_label().startswith("DT_Air"):
            act.destroy_actor(a)
    for k in ("AirPetal", "AirLeaf", "AirSnow"):
        a = act.spawn_actor_from_object(unreal.load_asset(ROOT + "/Meshes/SM_" + k), unreal.Vector(0, 0, 0))
        a.set_actor_label("DT_" + k), a.set_folder_path("Gameplay"), a.set_editor_property("is_spatially_loaded", False)
        q = a.static_mesh_component
        q.set_mobility(unreal.ComponentMobility.MOVABLE)
        for p, v in dict(cast_shadow=False, bounds_scale=400.0, affect_distance_field_lighting=False, affect_dynamic_indirect_lighting=False, visible_in_ray_tracing=False, receives_decals=False).items():
            q.set_editor_property(p, v)
        q.set_collision_profile_name("NoCollision")          # 只关 collision_enabled 不行：重开关卡会按模型默认值又打开，变成空气墙
    return 3


CEMENT, RUSTY = (.265, .25, .225), (.105, .052, .028)
WORN = {"PaverRelief": ((.55, .40, .45, 0), 0, (.105, .098, .082)),  # 贴图 → ((每块深浅, 细裂缝, 污点, 棱上露底), 剥落, 露底的颜色)
    "Stucco": ((.12, .55, .35, .9), .30, CEMENT), "Roughcast": ((.12, .45, .35, .8), .25, CEMENT), "GymWhite": ((.07, 0, .08, .15), 0, CEMENT), "GymGrey": ((.07, 0, .08, .15), 0, CEMENT), "Panel": ((.08, 0, .06, .12), 0, CEMENT), "PanelH": ((.08, 0, .06, .12), 0, CEMENT),
    "Concrete": ((.28, .60, .45, .8), .12, (.33, .315, .285)), "OldConcrete": ((.3, .8, .55, .8), .25, (.25, .235, .21)), "Curb": ((.55, .50, .55, .85), .10, (.235, .222, .195)),
    "Asphalt": ((0, .80, .14, 0), 0, CEMENT), "Acrylic": ((0, .5, .45, .4), .2, (.16, .15, .14)), "Rubber": ((0, .35, .40, .4), .15, (.10, .09, .085)),
    "BrickTile": ((.25, .25, .35, .8), .10, CEMENT), "HistBrick": ((.25, .25, .35, .8), .10, CEMENT), "WhiteStrip": ((.2, .3, .3, .8), .12, CEMENT), "WhiteTile": ((.2, .35, .3, .8), .10, CEMENT),
    "Turf": ((0, 0, 0, 0), 0, CEMENT), "DirtField": ((0, .3, .3, 0), 0, CEMENT), "Ground": ((0, 0, .2, 0), 0, CEMENT), "Bark": ((.4, .2, .3, .6), .1, (.20, .14, .09)), "RockFace": ((.2, .2, .4, .3), 0, (.35, .33, .30))}
WOODY = ("BoardWood", "BoardWoodB", "RedWood", "BenchRed", "RedPillar", "RedLacquer")


def _worn(n, t=None):
    """这种材料旧起来是什么样。返回 (标量参数, 向量参数)。"""
    if t == "Concrete" and n.startswith(("Stone", "Cross", "JointDirt")):      # 石板、花砖踩旧了是棱上发黑积土，不露白
        a = ((.45, .30, .50, .22), 0 if n[0] != "C" else .06, (.105, .098, .082))
    elif t in ("GraniteRed", "GraniteSteps", "GraniteDark", "GranitePale"):      # 磨光的花岗石：棱上只是发暗、积点灰，不会露白
        a = ((.16, .25, .30, .35), .02, (.13, .115, .10) if t != "GranitePale" else (.24, .225, .20))
    elif n == "OxStone":      # 凸处磨得发黄发亮，凹处积黑
        a = ((.3, .35, .45, .35), 0, (.150, .125, .070))
    elif t == "DormWall":      # 宿舍、科技楼的老抹灰墙：发灰发黄、细裂纹、脏点子；掉皮只有零星几处
        a = ((.12, .30, .20, .60), .035, CEMENT)
    elif t:
        a = WORN.get(t)
        if a is None:
            a = ((.0, 0, .18, .0), 0, CEMENT) if t in CLEAR or t in ("Drain", "AC", "GateAlu", "GateAluTop", "RedMesh", "GatePlaque", "Plaques", "Notice", "LedOff", "Motto", "WcSign") else ((.14, 0, .35, .5), .05, (.13, .12, .11)) if t in ("AluPanel", "RoofBlue") else ((.45, .38, .45, .75), .06, (.215, .205, .185))
    elif n.startswith(("Line", "Lime")):
        a = ((0, .9, .6, .80), .55, (.056, .055, .047))
    elif n.startswith("Trim") or n == "FinGrey":      # 2021 年以后的新楼：铝型材不掉漆
        a = ((.05, 0, .10, .10), 0, CEMENT)
    elif n in WOODY:
        a = ((.6, .35, .4, .9), .30, (.20, .15, .10))
    elif n.startswith(("Glass", "Lamp", "Room", "Curtain", "Cloth", "Uni", "Lotus", "Gold", "Hedge", "Clip", "Petal", "Flag", "Sky", "Paper", "Screen", "Poster")) or n in ("Tar", "Dark", "Rope", "Moss"):
        a = ((0, 0, .15, 0), 0, CEMENT)
    else:
        a = ((.12, 0, .30, .95), .28, RUSTY)
    return {"Flake": a[1]}, {"Worn": a[0], "EdgeCol": a[2]}


def instances():
    """只能在空白地图（/Game/Dev/L_McpCheck）里跑：校园地图开着时批量改材质，显卡驱动会重置、编辑器闪退（2026-12-23 连着两次）。"""
    if unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world().get_name() == "L_Campus":
        raise RuntimeError("先 load_map('/Game/Dev/L_McpCheck') 再改材质")
    clear_glass(), halo()
    for n, (t, size, r, dirt, tint) in SURFACES.items():
        _mi(n, "M_Surface", {"Spec": SPEC.get(t, .5), "Old": OLDAMT.get(t, 0), "Detail": 0 if t in CLEAR else .55, "Dust": OLD[n][5] if n in OLD else 0 if t in MACRO else .06 if n.startswith("RoofBlack") else .12 if t in ("PaverRelief", "OxStone") else .35, "Size": size, "Rough": r, "Dirt": dirt, "Macro": MACRO.get(t, (0, 0))[0], "Crack": MACRO.get(t, (0, 0))[1], "SnowAmt": SNOW.get(n, 1), "Glow": GLOW.get(n, 0), "Streak": STREAK.get(n, 0), **_worn(n, t)[0]}, {"Tint": tint, **_lawn(n), **_worn(n, t)[1], **({"GlowCol": GLOWCOL[n]} if n in GLOWCOL else {})}, t)
    for n, tint in SIGNS.items():
        _mi(n, "M_Sign", {"Size": 1}, {"Tint": tint}, n)
    for n, (t, size, tint) in MASKS.items():
        _mi(n, "M_Sign", {"Size": size}, {"Tint": tint}, t)
    for n, (col, r, metal, dirt) in PAINTS.items():
        _mi(n, "M_Paint", {"Old": OLDPAINT.get(n, 0), "Dust": 0 if n.startswith("Line") or n in ("Tar", "HedgeCore", "ClipCore") else .5, "Rough": r, "Metal": metal, "Dirt": dirt, "SnowAmt": SNOW.get(n, 1), "Glow": GLOW.get(n, 0), "FarGlow": 1.0 if n.startswith("LedGold") else 0, "Streak": STREAK.get(n, 0), "Detail": 0 if n.startswith(("Glass", "Lamp")) else .35, **_worn(n)[0]}, {"Color": col, **_worn(n)[1], **({"GlowCol": GLOWCOL[n]} if n in GLOWCOL else {})})
    for n, (tint, thru, r) in LEAVES.items():
        vec, show = _seasonal(n)
        _mi(n, "M_Lotus" if n in LOTUS else "M_LeafFall" if show else "M_Leaf", {"Rough": r, "Flat": 1 if n in ("LeafSakura", "LeafWist") else 0, **show}, {"Tint": tint, "Through": thru, **vec}, {"LeafLotus": "Lotus", "LotusPetal": "LotusPetal"}.get(n))
    air()
    _mi("Water", "M_Water", {}, {})
    _mi("PondWater", "M_Water", {"Rough": .06}, {"Deep": (.030, .034, .019), "Murky": (.060, .064, .036)})    # 荷塘：暗橄榄绿、偏浑（航拍 11 秒、nzim42）
    _mi("GrassBlade", "M_Grass", {"Rough": .60}, {"Tint": (.090, .092, .036), "Root": (.017, .018, .009), "Through": (.048, .055, .016), **_seasonal("GrassBlade")[0]})
    for n, (t, size, dirt, tint) in WORLD.items():
        _mi("World_" + n, "M_World", {"Spec": SPEC.get(t, .5), "Detail": .4, "Dust": 0, "Size": size, "Dirt": dirt, "Macro": MACRO.get(t, (0, 0))[0], "Crack": MACRO.get(t, (0, 0))[1], "SnowAmt": SNOW.get("World_" + n, 1), **_worn(n, t)[0]}, {"Tint": tint, **_lawn("World_" + n), **_worn(n, t)[1]}, t)
    for n, (tint, size) in FACADE.items():
        _mi("Facade_" + n, "M_Facade", {"Dust": .3, "Size": size, "Dirt": .4, "SnowAmt": 1, "Old": .8, "Streak": STREAK["Facade"]}, {"Tint": tint}, "City")
    return len(SURFACES) + len(SIGNS) + len(PAINTS) + len(LEAVES) + 2 + len(WORLD) + len(FACADE)


def _slots(name):
    with open(GEN + "/meshes/SM_%s.glb" % name, "rb") as f:
        h = f.read(20)
        return {m["name"] for m in json.loads(f.read(int.from_bytes(h[12:16], "little")))["materials"]}


def meshes(*names):
    folder, res = ROOT + "/Meshes", {}
    for name in names:
        pipe = unreal.InterchangeGenericAssetsPipeline()
        pipe.material_pipeline.set_editor_property("import_materials", False)
        pipe.material_pipeline.texture_pipeline.set_editor_property("import_textures", False)
        mp = pipe.mesh_pipeline
        for k, v in dict(build_nanite=name in PLANTS or name.startswith("Kit") or name.removesuffix("More") in SMOOTH, nanite_triangle_threshold=0, collision=False, generate_lightmap_u_vs=False, max_lumen_mesh_cards=32).items():
            mp.set_editor_property(k, v)
        cm = pipe.common_meshes_properties
        for k, v in dict(recompute_normals=False, recompute_tangents=True, use_full_precision_u_vs=True, remove_degenerates=True).items():
            cm.set_editor_property(k, v)
        p = unreal.ImportAssetParameters()
        p.set_editor_property("is_automated", True)
        p.set_editor_property("replace_existing", True)
        p.set_editor_property("override_pipelines", [unreal.SoftObjectPath(pipe.get_path_name())])
        # 重新导入会留下旧的材质位（算进 Nanite 的 64 种上限里），所以材质有删减时先删掉旧模型
        old = unreal.load_asset(folder + "/SM_" + name) if EAL.does_asset_exist(folder + "/SM_" + name) else None
        if old and {str(q.material_slot_name) for q in old.get_editor_property("static_materials")} - _slots(name):
            del old
            EAL.delete_asset(folder + "/SM_" + name)
        man = unreal.InterchangeManager.get_interchange_manager_scripted()
        man.import_asset(folder, unreal.InterchangeManager.create_source_data(GEN + "/meshes/SM_%s.glb" % name), p)
        sm = unreal.load_asset(folder + "/SM_" + name)
        if not sm:
            res[name] = [str(a) for a in EAL.list_assets(folder)]
            continue
        # 重新导入不会改 Nanite 开关，所以每次写明
        ns = sm.get_editor_property("nanite_settings")
        ns.set_editor_property("enabled", name in PLANTS or name.startswith("Kit") or name.removesuffix("More") in SMOOTH)
        if name in PLANTS or name in ("GardenVines", "YardVines"):  # 默认的简化会把叶子删光；保留面积
            # 垂柳的细枝用「保留面积」会在远处胀成一根根黑刺，改用体素
            ns.set_editor_property("shape_preservation", unreal.NaniteShapePreservation.VOXELIZE if name.startswith("Willow") else unreal.NaniteShapePreservation.PRESERVE_AREA)
        if name.removesuffix("More") in WALK:  # 人要走在上面：碰撞用的是 Nanite 的「后备模型」，默认会精简到漏洞，人会穿过栈道和廊桥的板子，所以保留全部面
            ns.set_editor_property("fallback_target", unreal.NaniteFallbackTarget.PERCENT_TRIANGLES)
            ns.set_editor_property("fallback_percent_triangles", 1.0)
            ns.set_editor_property("fallback_relative_error", 0.0)
        sm.set_editor_property("nanite_settings", ns)
        sm.get_editor_property("body_setup").set_editor_property("collision_trace_flag", unreal.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
        miss, mats = [], []
        for q in sm.get_editor_property("static_materials"):
            slot = str(q.material_slot_name)
            mi = unreal.load_asset("%s/Materials/MI_%s" % (ROOT, slot)) if EAL.does_asset_exist("%s/Materials/MI_%s" % (ROOT, slot)) else None
            q.set_editor_property("material_interface", mi) if mi else miss.append(slot)
            mats.append(q)
        sm.set_editor_property("static_materials", mats)  # 一次换完。逐个 set_material 每次都会重算整个模型，四十个材质要两分钟
        bb = sm.get_bounding_box()
        res[name] = ([round(v / 100, 1) for v in (bb.min.x, bb.min.y, bb.min.z, bb.max.x, bb.max.y, bb.max.z)], miss)
    return res


ORIGIN, YAW = (500, 1524), 3.0


def place(*names):
    """楼群共用一个原点和朝向；同时去掉被替换的白模。"""
    b._need_level()
    act = b._actors()
    gone = 0
    for a in act.get_all_level_actors():
        n = a.get_actor_label()
        if n in ["DT_" + k for k in names] or (n.startswith("BO_") and n[3:] in c.DETAILED):
            act.destroy_actor(a)
            gone += 1
    x, y = c.to_world([ORIGIN])[0]
    for k in names:
        far = k == "Trunks"  # 直接用世界坐标
        a = act.spawn_actor_from_object(unreal.load_asset(ROOT + "/Meshes/SM_" + k), unreal.Vector(0 if far else x, 0 if far else y, 0),
                                        unreal.Rotator(pitch=0, yaw=0 if far else YAW, roll=0))
        a.set_actor_label("DT_" + k)
        a.set_folder_path("Detail/" + ("Far" if k in ("Trunks", "Skyline") else "South"))
        if k in NOHIT:
            a.static_mesh_component.set_collision_profile_name("NoCollision")
        if k in NOSHADOW or k.endswith("Glass"):
            a.static_mesh_component.set_cast_shadow(False)
        if k == "Trunks":  # 只用来挡人
            a.static_mesh_component.set_visibility(False)
    return gone, len(names)


FAR_BUILT = {t[0] for t in c.ground_buildings()}


def ground_materials():
    """全校白模的路面、广场、草地、跑道换上真实材质。"""
    n = 0
    for a in b._actors().get_all_level_actors():
        if a.get_actor_label().startswith("BO_") and isinstance(a, unreal.StaticMeshActor):
            comp = a.static_mesh_component
            for i in range(comp.get_num_materials()):
                cur = comp.get_material(i)
                k = cur.get_name()[3:] if cur else ""
                k = k[6:] if k.startswith("World_") else k
                if a.get_actor_label()[3:] in FAR_BUILT and (k in FACADE or k.startswith("Facade_") or k in ("blue", "RoofFar")):
                    a.modify(), comp.modify()  # 不标记的话不会存盘，重开又变回白块
                    comp.set_material(i, unreal.load_asset("%s/Materials/MI_%s" % (ROOT, "RoofFar" if k in ("blue", "RoofFar") else k if k.startswith("Facade_") else "Facade_" + k)))
                    n += 1
                if k in WORLD:
                    a.modify(), comp.modify()
                    comp.set_material(i, unreal.load_asset("%s/Materials/MI_World_%s" % (ROOT, k)))
                    n += 1
    return n


def _foliage_type(name):
    path = ROOT + "/Foliage"
    full = "%s/FT_%s" % (path, name)
    if EAL.does_asset_exist(full):
        ft = unreal.load_asset(full)
    else:
        ft = unreal.AssetToolsHelpers.get_asset_tools().create_asset("FT_" + name, path, unreal.FoliageType_InstancedStaticMesh, None)
    ft.set_editor_property("mesh", unreal.load_asset(ROOT + "/Meshes/SM_" + name))
    if name.startswith(("Grass", "Litter", "Petal", "Weed", "Fall", "Ivy", "WaterWeed")):
        ft.set_editor_property("cast_shadow", False)
        ft.set_editor_property("cull_distance", unreal.Int32Interval(min=6000, max=9000))
    return ft


MEGA = {"Loquat": "Tree_Japanese_Medlar/Tree_Japanese_Medlar_01/Tree_Japanese_Medlar_01_", "Ginkgo": "Tree_Ginkgo/Tree_Ginkgo_01/Tree_Ginkgo_01_", "Deodar": "Tree_Himalayan_Cedar/Tree_Himalayan_Cedar_01/Tree_Himalayan_Cedar_01_"}


def megaplants():
    """银杏、雪松：Fab 的 Megaplants（带骨骼的 Nanite 树，不能当植被实例刷，一棵一个物体）。

    位置在 instances*.json，键名 = 树种 + 素材编号，例如 GinkgoA、DeodarB。
    """
    b._need_level()
    act = b._actors()
    for a in act.get_all_level_actors():
        if a.get_actor_label().startswith(tuple("DT_" + k for k in MEGA)):
            act.destroy_actor(a)
    n = 0
    for f in sorted(glob.glob(GEN + "/instances*.json")):
        for k, v in json.load(open(f)).items():
            if k[:-1] not in MEGA:
                continue
            mesh = unreal.load_asset("/Game/Megaplant_Library/" + MEGA[k[:-1]] + k[-1])
            for x, y, z, yaw, s, *_t in v:
                a = act.spawn_actor_from_object(mesh, unreal.Vector(x, y, z), unreal.Rotator(pitch=0, yaw=yaw, roll=0))
                a.set_actor_scale3d(unreal.Vector(*(s if isinstance(s, list) else (s, s, s))))
                a.set_actor_label("DT_%s_%d" % (k, n))
                a.set_folder_path("Detail/Trees")
                n += 1
    return n


CEDARS = ("CedarA", "CedarB")
CEDAR_TINT = {"BaseColor Tint": (.085, .115, .175), "Translucency Tint": (.25, .36, .24)}  # 原图里偏暗、偏蓝绿


def cedars():
    """雪松：枝干是模型，几千根小枝用满精度的扫描件当实例摆（合并的话太占内存）。"""
    b._need_level()
    place_, twigs = {}, {}
    for f in sorted(glob.glob(GEN + "/instances*.json")):
        for k, v in json.load(open(f)).items():
            if k in CEDARS:
                place_.setdefault(k, []).extend(v)
    wood = {}
    for k, v in place_.items():
        items = json.load(open("%s/kit/%s.json" % (GEN, k)))
        for x, y, z, yaw, s, *_t in v:
            s = sum(s) / 3 if isinstance(s, list) else s
            T = unreal.Transform(location=[x, y, z], rotation=unreal.Rotator(pitch=0, yaw=yaw, roll=0), scale=[s, s, s])
            wood.setdefault("Kit" + k, []).append(T)
            for part, L in items.items():
                out = twigs.setdefault(part, [])
                for px, py, pz, a, b_, c_, u, v_, w_, q in L:
                    t = unreal.Transform(location=[px * 100, py * 100, pz * 100], rotation=unreal.MathLibrary.make_rot_from_zy(unreal.Vector(a, b_, c_), unreal.Vector(u, v_, w_)), scale=[q, q, q])
                    out.append(unreal.MathLibrary.compose_transforms(t, T))
    w, res = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world(), {}
    p, src = ROOT + "/Materials/MI_LeafDeodar", "/Game/Megaplant_Library/Tree_Himalayan_Cedar/Materials/MI_Himalayan_Cedar_01_Foliage"
    dark = unreal.load_asset(p) if EAL.does_asset_exist(p) else EAL.duplicate_asset(src, p)
    for k, v in CEDAR_TINT.items():
        mel.set_material_instance_vector_parameter_value(dark, k, unreal.LinearColor(*v, 1))
    mel.update_material_instance(dark)
    for k, ts in list(wood.items()) + list(twigs.items()):
        ft = _foliage_type(k)
        if k in twigs:
            sm = unreal.load_asset("/Game/Megaplant_Library/Tree_Himalayan_Cedar/Instances/" + k)
            ft.set_editor_property("mesh", sm)
            ft.set_editor_property("override_materials", [dark if s.material_interface and "Foliage" in s.material_interface.get_name() else s.material_interface for s in sm.get_editor_property("static_materials")])
        unreal.InstancedFoliageActor.remove_all_instances(w, ft)
        unreal.InstancedFoliageActor.add_instances(w, ft, ts)
        res[k] = len(ts)
    return res


KIT = {"TreeI": "LeafCamphor", "TreeJ": "LeafCamphor", "TreeG": "LeafMagnolia", "TreeH": "LeafMagnolia", "TreeA": "LeafMagnolia", "TreeC": "LeafMagnolia", "TreeB": "LeafEvergreen", "TreeD": "LeafEvergreen", "TreeE": "LeafEvergreen", "Mound": "LeafShrub"}  # 树 → 叶色
PARTS = {"Branch_Japanese_Medlar": "Tree_Japanese_Medlar", "Twig_Himalayan_Cedar": "Tree_Himalayan_Cedar"}
# 扫描叶的调色：正面、背面、杂色。广玉兰背面留一点锈色，别的常绿树偏绿
KIT_TINT = {"LeafCamphor": ((1.12, 1.52, .20), .92), "LeafShrub": ((.84, 1.10, .26), .82), "LeafMagnolia": ((.78, 1.00, .27), .80), "LeafEvergreen": ((.72, 1.06, .24), .85)}  # (绿色, 转绿的比例)


def kit_tint():
    """搭好的树用自己的叶片材质：素材贴图里叶背是灰褐色，整棵树看着像枯叶，这里按明暗转成橄榄绿，留一点原色。"""
    lib = "/Game/Megaplant_Library/Tree_Japanese_Medlar/"
    old = unreal.load_asset(lib + "Materials/MI_Japanese_Medlar_01_Foliage")
    m, _ = _new("M_KitLeaf")
    g = G(m)
    m.set_editor_property("two_sided", True)
    m.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_TWO_SIDED_FOLIAGE)
    m.set_editor_property("used_with_instanced_static_meshes", True)
    m.set_editor_property("used_with_nanite", True)
    t = mel.get_material_instance_texture_parameter_value(old, "Base Color")
    d = g.n("TextureSampleParameter2D", parameter_name="D", texture=t)
    d.set_editor_property("sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_VIRTUAL_COLOR)  # 素材用的是虚拟贴图
    lum = g.n("DotProduct")
    g.link(d, lum, "A", "RGB"), g.link(g.n("Constant3Vector", constant=unreal.LinearColor(.32, .58, .10, 1)), lum, "B")
    vary = g.lerp(g.n("Constant3Vector", constant=unreal.LinearColor(.62, .74, .80, 1)), g.n("Constant3Vector", constant=unreal.LinearColor(1.42, 1.30, .80, 1)), g.n("PerInstanceRandom"))  # 每棵树深浅、黄绿不同
    # 叶背比叶面亮五六倍，直接用会一片灰白；压成 x/(x+.12)*.16，只差两倍多
    soft = g.op("Multiply", g.op("Divide", lum, g.op("Add", lum, g.n("Constant", r=.12))), g.n("Constant", r=.16))
    green = g.op("Multiply", g.op("Multiply", soft, g.v("Tint", (.8, 1.1, .45))), vary)
    col = g.op("Multiply", g.lerp(g.op("Multiply", d, g.n("Constant", r=.6), "RGB"), green, g.s("Green", .8)), g.s("Bright", 1.0))
    col = g.op("Multiply", col, g.four("Season"))
    f = g.op("Multiply", g.link(g.op("Subtract", g.op("Multiply", g.up(), g.n("Constant", r=2.0)), g.op("Add", g.op("Multiply", lum, g.n("Constant", r=2.0)), g.n("Constant", r=.3))), g.n("Saturate")), g.op("Multiply", g.mpc("Snow"), g.n("Constant", r=.8)))
    g.out(g.lerp(col, g.n("Constant3Vector", constant=unreal.LinearColor(.68, .71, .76, 1)), f), MP.MP_BASE_COLOR)
    g.out(g.lerp(g.op("Multiply", col, g.n("Constant3Vector", constant=unreal.LinearColor(.85, 1.0, .35, 1))), g.n("Constant3Vector", constant=unreal.LinearColor(.10, .11, .12, 1)), f), MP.MP_SUBSURFACE_COLOR)
    w = g.link(g.op("Multiply", lum, g.n("Constant", r=2.2)), g.n("Saturate"))
    g.out(g.lerp(g.n("Constant", r=.34), g.n("Constant", r=.68), w), MP.MP_ROUGHNESS)
    g.out(g.n("Constant", r=.24), MP.MP_SPECULAR)
    mel.recompile_material(m)
    for name, (tint, green_) in KIT_TINT.items():
        _mi(name, "M_KitLeaf", {"Green": green_, "Bright": .62 if name == "LeafCamphor" else .52}, {"Tint": tint, **_seasonal(name)[0]})
    return _kit_leaf()


def _kit_leaf():
    """把搭好的树上素材自带的叶子材质换成校准过的。kit() 重搭之后会自动做，漏了叶子会发黄。"""
    n = 0
    for tree, leaf in KIT.items():
        if not EAL.does_asset_exist(ROOT + "/Meshes/SM_" + tree):  # 还没搭的先跳过
            continue
        sm = unreal.load_asset(ROOT + "/Meshes/SM_" + tree)
        for i, s in enumerate(sm.get_editor_property("static_materials")):
            m = s.material_interface.get_name() if s.material_interface else ""
            if m == "MI_Japanese_Medlar_01_Foliage" or m[3:] in KIT_TINT:
                sm.set_material(i, unreal.load_asset(ROOT + "/Materials/MI_" + leaf))
                n += 1
    return n


def kit(*names):
    """把 kit.py 算好的骨架和扫描枝叶合并成一个模型 SM_<名>（要先 meshes("Kit<名>") 导入枝干）。一次做一两棵，面多。"""
    AU, ME, MA, Q = unreal.GeometryScript_AssetUtils, unreal.GeometryScript_MeshEdits, unreal.GeometryScript_Materials, unreal.GeometryScript_MeshQueries
    res, src = {}, {}
    rd, lod = unreal.GeometryScriptCopyMeshFromAssetOptions(), unreal.GeometryScriptMeshReadLOD()
    # 必须读精简版（每件约 1 千面）。默认读的是原始精度，一件十几万面，合并一棵要 40 GB 内存，编辑器会崩（2026-12-22 发生过）
    lite = unreal.GeometryScriptMeshReadLOD()
    lite.set_editor_property("lod_type", unreal.GeometryScriptLODType.RENDER_DATA)
    count = unreal.GeometryScript_MeshQueries.get_num_triangle_i_ds
    for name in names:
        wood = unreal.load_asset(ROOT + "/Meshes/SM_Kit" + name)
        out = unreal.DynamicMesh()
        AU.copy_mesh_from_static_mesh(wood, out, rd, lod)
        raw = open(GEN + "/meshes/SM_Kit%s.glb" % name, "rb").read()  # 面上的材质编号按 glb 里的顺序，和模型的材质表顺序不一定一样（树心曾经贴成了白花瓣）
        mats = [unreal.load_asset(ROOT + "/Materials/MI_" + q["name"]) for q in json.loads(raw[20:20 + int.from_bytes(raw[12:16], "little")])["materials"]]
        for part, items in json.load(open("%s/kit/%s.json" % (GEN, name))).items():
            if part not in src:
                pack = [v for k, v in PARTS.items() if part.startswith(k)][0]
                sm = unreal.load_asset("/Game/Megaplant_Library/%s/Instances/%s" % (pack, part))
                dm = unreal.DynamicMesh()
                AU.copy_mesh_from_static_mesh(sm, dm, rd, lite)
                if not 0 < count(dm) < 8000:
                    raise RuntimeError("%s 有 %d 面，不是精简版" % (part, count(dm)))
                pm = [s.material_interface for s in sm.get_editor_property("static_materials")]  # 精简版里的编号和材质表顺序可能相反，下面按面积认
                area = [0.0] * len(pm)
                for i in range(count(dm)):
                    q, k = [v for v in Q.get_triangle_positions(dm, i) if isinstance(v, unreal.Vector)], MA.get_triangle_material_id(dm, i)
                    area[k[0] if isinstance(k, tuple) else k] += (q[1] - q[0]).cross(q[2] - q[0]).length()
                leaf = [i for i, m in enumerate(pm) if "Foliage" in m.get_name()]
                if len(pm) != 2 or len(leaf) != 1 or max(area) < 3 * min(area):
                    raise RuntimeError("%s 分不清叶子和树皮：%s %s" % (part, [m.get_name() for m in pm], area))
                if area.index(max(area)) != leaf[0]:  # 面积大的是叶子。不处理的话叶子会贴成树皮（2026-12-22 发生过）
                    pm = pm[::-1]
                src[part] = (dm, pm)
            dm, pm = src[part]
            tmp = unreal.DynamicMesh()
            ME.append_mesh(tmp, dm, unreal.Transform())
            for i in reversed(range(len(pm))):  # 材质编号挪到总表里
                if pm[i] not in mats:
                    mats.append(pm[i])
            for i in range(len(pm)):
                MA.remap_material_i_ds(tmp, i, 100 + mats.index(pm[i]))
            for i in range(len(mats)):
                MA.remap_material_i_ds(tmp, 100 + i, i)
            ts = []
            for x, y, z, a, b_, c_, u, v, w, s in items:
                f, up = unreal.Vector(a, b_, c_), unreal.Vector(u, v, w)
                ts.append(unreal.Transform(location=[x * 100, y * 100, z * 100], rotation=unreal.MathLibrary.make_rot_from_zy(f, up), scale=[s, s, s]))
            if count(out) + count(tmp) * len(ts) > 1600000:
                raise RuntimeError(name + " 超过 160 万面，内存不够，先减零件")
            ME.append_mesh_transformed(out, tmp, ts, unreal.Transform())
        path = ROOT + "/Meshes/SM_" + name
        if not EAL.does_asset_exist(path):
            EAL.duplicate_asset(ROOT + "/Meshes/SM_Kit" + name, path)
        sm = unreal.load_asset(path)
        o = unreal.GeometryScriptCopyMeshToAssetOptions()
        o.set_editor_property("replace_materials", True)
        o.set_editor_property("new_materials", mats)
        o.set_editor_property("enable_recompute_normals", False)
        o.set_editor_property("enable_recompute_tangents", True)
        ns = sm.get_editor_property("nanite_settings")
        ns.set_editor_property("enabled", True)
        ns.set_editor_property("shape_preservation", unreal.NaniteShapePreservation.PRESERVE_AREA)
        o.set_editor_property("apply_nanite_settings", True)
        o.set_editor_property("new_nanite_settings", ns)
        AU.copy_mesh_to_static_mesh(out, sm, o, unreal.GeometryScriptMeshWriteLOD())
        res[name] = (unreal.GeometryScript_MeshQueries.get_num_triangle_i_ds(out), [m.get_name() if m else None for m in mats])
    _kit_leaf()
    return res


def plants(*names):
    """按 instances.json 摆植物；同一种先清空再摆。"""
    b._need_level()
    data = {}
    for f in sorted(glob.glob(GEN + "/instances*.json")):  # 每片场地一个文件，合起来摆
        for k, v in json.load(open(f)).items():
            for q in v:
                data.setdefault(c.mix(k, q[0], q[1]), []).append(q)
    w, res = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world(), {}
    for k in names or PLANTS:
        ft = _foliage_type(k)
        unreal.InstancedFoliageActor.remove_all_instances(w, ft)
        ts = [unreal.Transform(location=[x, y, z], rotation=unreal.Rotator(pitch=(t or [0, 0])[0], yaw=yaw, roll=(t or [0, 0])[1]), scale=s if isinstance(s, list) else [s, s, s]) for x, y, z, yaw, s, *t in data.get(k, [])]
        unreal.InstancedFoliageActor.add_instances(w, ft, ts)
        res[k] = len(ts)
    # 白模的树去掉
    for a in b._actors().get_all_level_actors():
        n = a.get_actor_label()
        if n.startswith(("BO_TreeCrown_", "BO_TreeTrunk_")):  # 碰撞由 trunks.py 的 SM_Trunks 负责。以前只是把白模树干藏起来，小报告厅广场上却露出一根光杆，还会挡人
            b._actors().destroy_actor(a)
    return res


def save():
    return EAL.save_directory(ROOT, only_if_is_dirty=True, recursive=True), b.save()
