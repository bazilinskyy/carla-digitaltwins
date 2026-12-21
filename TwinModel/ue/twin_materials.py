"""Material pools and deterministic variant selection for the twin baker.

Pure Python (no ``unreal`` import) so it is unit-testable and shared by ``bake_level.py``
(bake time) and ``repaint_materials.py`` (repaint an already baked level in place).

Why pools. Until 2026-09-02 the baker instanced exactly one CARLA material per surface kind,
so every road / pavement / kerb / ground tile of a twin used the same texture: the map read as
one endlessly repeated block. Town15 does the opposite -- it mixes four sidewalk materials, two
kerbs and several ground automaterials (survey: ``.omc/research/town15-materials-2026-09-02.md``).
Here every surface key owns a *pool* of CARLA parents; a bake enumerates the pool into
``MI_<Name>_<key>_<i>`` and every mesh picks its member from a hash of
``map name | key | tile`` (buildings: ``map name | key | osm id``).

Selection must be deterministic and stable across rebakes -- never ``random`` and never asset
iteration order -- so the same twin always bakes to the same picture and a rebake is a no-op
for content diffing. The map name is part of the seed so two twins do not land on the same
variant sequence.

Rules the pools obey (see §5 of the survey):
  * full package paths only: ``Ground/MI_LargeLandscape_Grass`` and
    ``Landscapes/MI_LargeLandscape_Grass`` are two different assets with different masters;
  * no ``MI_Road_Asphalt_A`` / ``_B`` / ``_B_Wet``: they import
    ``LevelDesign/RoadPainterAssets/RenderTexture_Town10HD``, a render target only Town10HD
    ever writes, so outside Town10 their wear mask is whatever was last cooked;
  * no ``MI_sidewalk_01`` / ``_04`` / ``_04b``: 4K (72-74 MB) legacy source textures;
  * lane markings never vary -- they have to read uniform;
  * every member sits on a weather-aware master (``M_GeneralMaster``, ``M_RoadMaster``,
    ``M_AutomaterialLandscape_*``, ``M_GenericMaterialMaster``) so rain wets the whole street,
    not half of it. ``M_VertexPaintCB`` (Town15's own ground workhorse) is weather-inert *and*
    needs vertex colours the bake does not write, so it is not in any default pool.
    Eixample has a reviewed grass-only derivative (setup_eixample_grass.py);
    this map override retains the source shader's lack of weather wetness.
"""
import zlib

GM = "/Game/Carla/Static/GenericMaterials"


def _p(rel):
    """``Folder/MI_Foo`` -> the full ``/Game/...MI_Foo.MI_Foo`` object path."""
    return "%s/%s.%s" % (GM, rel, rel.rsplit("/", 1)[-1])


# surface key (manifest ``material``) -> pool of CARLA materials to instance. Index 0 is the
# canonical look (no jitter); a repeated entry is a deliberate second, jittered instance of
# the same parent.
MATERIAL_PARENTS = {
    # all three are RoadPainter-free M_RoadMaster instances sharing T_Asphalt01_*, so the pool
    # costs almost no extra streaming
    "road": [
        _p("Roads/MI_RoadAsphalt_Town15"),   # what every twin used until now
        _p("Roads/MI_RoadAsphalt_Town11"),
        _p("Roads/MI_Road_Rural_A"),         # worn asphalt
        _p("Roads/MI_RoadAsphalt_Town15"),   # same parent, jittered tiling/saturation
    ],
    # Town15's own mix; MI_sidewalk_1_WorldPosition is world-projected (the "World Position"
    # static switch), so it ignores UVs entirely and cannot seam at a tile border
    "sidewalk": [
        _p("Sidewalk/MI_Sidewalk_Community_v2"),   # Town15's most used pavement
        _p("Sidewalk/MI_Sidewalk_Apartment"),      # what every twin used until now
        _p("Sidewalk/MI_sidewalk_1_WorldPosition"),
        _p("Sidewalk/MI_Sidewalk_Residential"),
        _p("Sidewalk/MI_Sidewalk_Skyscrapper"),
        _p("Sidewalk/MI_Sidewalk_13"),
    ],
    # kerb strips: Town15's kerb material first, the two CurbDirty atlases after it
    "curb": [
        _p("Gutters_Curbs/largeM_curb/MI_largeM_curb01"),
        _p("Gutters_Curbs/largeM_curb/MI_largeM_curb01_2"),
        _p("Gutters_Curbs/Curb/MI_CurbDirty01"),
        _p("Gutters_Curbs/Curb/MI_CurbDirty02"),
    ],
    # the raised plates' side walls. Split off ``curb`` (they shared a key until 2026-09-02) so
    # a plate edge reads differently from a real kerb -- and so the risers stay on the
    # CurbDirty atlas the riser UVs in twinmodel/export/ue.py are calibrated against
    # (CURB_TEX_V_TOP/BOTTOM sample the stone band of T_CurbDirty01).
    "riser": [
        _p("Gutters_Curbs/Curb/MI_CurbDirty01"),
        _p("Gutters_Curbs/Curb/MI_CurbDirty02"),
    ],
    # markings must read uniform across the whole map: single-member pools on purpose
    "marking_white": [_p("Roads/MI_Road_Asphalt_B_LaneMarkingWhite")],
    "marking_yellow": [_p("Roads/MI_Road_Asphalt_B_LaneMarkingYellow")],
    # verges: UV-tiled M_GeneralMaster grasses (they keep the metric Scale X/Y fix)
    "grass": [
        _p("Ground/MI_LargeLandscape_Grass"),   # what every twin used until now
        _p("Ground/MI_Grass_Cutted_Yard"),      # mown lawn
        _p("Ground/MI_Grass_Park"),
        _p("Ground/MI_Grass_Park_2"),
    ],
    # the ground slab: world-space slope/height automaterials break a 250 m tile up on their
    # own (noise + VertexNormalWS), which the flat UV-tiled grass never did. Proven on static
    # meshes by Town15 (Landscapes/MI_LargeLandscape_Grass) and Town12 (the Interurban family).
    "ground": [
        _p("Landscapes/MI_LargeLandscape_Grass"),       # 3-material auto blend
        _p("Ground/MI_LargeLandscape_Interurban"),      # 2-material grass/dirt
        _p("Ground/MI_LargeLandscape_Interurban_2"),
        _p("Ground/MI_LargeLandscape_Grass"),           # the old flat grass, kept in the mix
    ],
    # facade slabs (--buildings slabs). MI_Facade05/07 stay out: near-black glossy curtain
    # wall on the big flat twin walls (out/look_eixample/iter4)
    "building": [
        _p("Facade/MI_Facade01"), _p("Facade/MI_Facade03"), _p("Facade/MI_Brick01"),
        _p("Facade/MI_Facade11"), _p("Facade/MI_Facade10"), _p("Facade/MI_Facade12"),
        _p("Facade/MI_Brick05_Opt"),
    ],
}

# the water step (twinmodel.water; export/water_mesh.py). Single-member pools for the surfaces: one body crossing
# a tile border must not change colour there. Rivers, canals, harbours and the sea take CARLA's river water, lakes
# and ponds its lake water; the bed under them CARLA's dirt; quay walls brick (the Dutch kademuur), then concrete.
MATERIAL_PARENTS["water"] = [_p("Water/MI_Water_River")]
MATERIAL_PARENTS["water_still"] = [_p("Water/MI_Water_Lake")]
MATERIAL_PARENTS["waterbed"] = [_p("Ground/MI_Dirt")]
MATERIAL_PARENTS["quay"] = [_p("Facade/MI_Brick01"), _p("Facade/MI_Brick05_Opt")]

# Real-size textures on the metric UVs (1 uv unit = 1 m; M_GeneralMaster's "Scale X"/"Scale Y" = texture tiles per
# metre). CARLA's brick instances are tuned for their own building meshes: on the quay walls MI_Brick01 (Scale 1)
# drew 2.8 cm courses and MI_Brick05_Opt (Scale 3) 1.1 cm ones, which aliased into a two-tone checkerboard
# (EhvCentre's Kanaal, water62) and vertical streaks (ZurichHB's Limmat). The keys below get, for each pool member
# named in REAL_SIZE_TILE_M, Scale X = Scale Y = 1 / (the metres one texture tile covers), counted off the texture
# (courses per tile) at BRICK_COURSE_M a course: a 65 mm brick and its joint, about 21 cm long in these textures.
BRICK_COURSE_M = 0.075
REAL_SIZE_KEYS = ("quay",)
REAL_SIZE_TILE_M = {
    "MI_Brick01": 36 * BRICK_COURSE_M,       # T_Brick_01_d: 36 courses, ~12.5 bricks across a tile
    "MI_Brick05_Opt": 30 * BRICK_COURSE_M,   # T_Brick_02_d: 30 courses, ~12 bricks across
}

# roofs when the twin has no aerial photo to texture them with (3DBAG roofs, see TEXTURED_PARENT)
MATERIAL_PARENTS["roof"] = [_p("Facade/MI_Facade05"), _p("Facade/MI_Facade11"), _p("Facade/MI_Facade08")]

# Textured twin surfaces (manifest ``textures``: 3DBAG facade styles and aerial-photo roofs, see
# tools/threedbag_buildings.py). Their MICs sit on MI_Brick01: an M_GeneralMaster instance that maps
# by the mesh UVs ("World Position"/"Triplanar" off, unlike MI_Facade01-12) and does not recolour
# ("Change Color" off -- MI_Facade01/03/11 tint their texture to flat grey with it, which is why
# the facade-pool slabs render as plain grey). The UVs written by the tool are in texture tiles,
# so the scale is 1. Being M_GeneralMaster, they keep the weather wetness.
TEXTURED_PARENT = _p("Facade/MI_Brick01")
TEXTURE_PARAMS = {"base_color": "BaseColor", "normal": "Normal", "orm": "AO / Roughness / Metallic / Emissive",
                  "windows": "Window Lights"}   # windows: the night mask, only on NIGHT_PARENT
TEXTURED_SCALARS = {"Scale X": 1.0, "Scale Y": 1.0}

# --------------------------------------------------------------------------- lawns
#
# A ground tile whose texture entry says ``material: lawn`` (tools/ground_photo.py, twinmodel.export.lawn) sits on
# the lawn master (ue/twin_lawn.py) instead of TEXTURED_PARENT: the tile's photo (BaseColor) where its lawn mask
# (A of "Lawn Mask Tint") is 0, a tiling CC0 grass in world space, tinted by the mask texture's RGB x 2, where it is
# 1. The master lives in a per-level folder under Carla/Static/*/Twins/<Name>, so every step that copies a level's
# content (Carla/Static/*/Twins/<Name>, e.g. bake42's backup and the package jobs' level copies) takes it along.
LAWN_DIR_FMT = "/Game/Carla/Static/Lawn/Twins/%s"
LAWN_MASTER = "M_TwinLawn"
LAWN_VERSION = "5"            # bump when the graph changes: the bake rebuilds a master with another version
                              # (2: paving detail in the photo part, PAVING_SHARED; 2026-12-07)
                              # (3: asphalt where the tile's Ground Surface says so, ASPHALT_SHARED; 2026-12-08)
                              # (4: the lawn look of round 77, LOOK_SHARED; 2026-12-12)
                              # (5: small holes deep in a lawn are grass whatever the photo's brightness; 2026-12-13)
LAWN_TEXTURE_PARAM = "Lawn Mask Tint"
LAWN_SHARED = {  # manifest lawn_material slot -> (texture object parameter, sRGB, compression, sampler type)
    "albedo": ("Grass Albedo", True, "TC_DEFAULT", "SAMPLERTYPE_COLOR"),
    "normal": ("Grass Normal", False, "TC_NORMALMAP", "SAMPLERTYPE_NORMAL"),
    "roughness": ("Grass Roughness", False, "TC_MASKS", "SAMPLERTYPE_MASKS"),
    "macro": ("Lawn Macro", False, "TC_MASKS", "SAMPLERTYPE_MASKS"),
}
LAWN_SCALARS = {"Grass Tile M": 1.6, "Macro A M": 23.0, "Macro B M": 71.0, "Lawn Specular": 0.3}
TEXTURE_PARAMS["lawn"] = LAWN_TEXTURE_PARAM
# Street-scale detail in the photo part of the ground (realism round 72, 2026-12-07): seen from the street a 8-25 cm
# aerial texel is a smear (sandy, blurred paving), so the master multiplies the photo's colour by the brightness of a
# generated paving (tools/paving_textures.py: red clinkers where the photo is red-brown, grey concrete pavers
# elsewhere) at its real size, and takes the paving's normal. Only the brightness pattern (mean 1: the texture's
# luma divided by its mean) is used, so the photo's colour stays and from above (mip-mapped) nothing changes.
# Optional: an export without these maps (before round 72) bakes its master without the detail.
PAVING_SHARED = {   # manifest lawn_material slot -> (texture object parameter, sRGB, compression, sampler type)
    "clinker_d": ("Clinker Albedo", True, "TC_DEFAULT", "SAMPLERTYPE_COLOR"),
    "clinker_n": ("Clinker Normal", False, "TC_NORMALMAP", "SAMPLERTYPE_NORMAL"),
    "pavers_d": ("Pavers Albedo", True, "TC_DEFAULT", "SAMPLERTYPE_COLOR"),
    "pavers_n": ("Pavers Normal", False, "TC_NORMALMAP", "SAMPLERTYPE_NORMAL"),
}
# Paving Tile M: the textures' size (paving_textures.TILE_M); Paving Detail: share of the brightness pattern and
# normal (0 = the photo as before); Clinker Redness: (R - B) / (R + G + B) of the photo above which it is clinker
# (red clinker 0.37, grey pavers 0.03); Clinker/Pavers Luma: the textures' mean linear luma (set from the export).
PAVING_SCALARS = {"Paving Tile M": 2.0, "Paving Detail": 0.85, "Clinker Redness": 0.12, "Clinker Luma": 0.07,
                  "Pavers Luma": 0.2, "Asphalt Tile M": 4.0, "Asphalt Luma": 0.08}
# A third surface (realism round 73, 2026-12-08): jointless asphalt grain (paving_textures "asphalt", 4 m tile, luma
# pattern of mean 1 and its normal like the pavers) where the ground is asphalt. The aerial photo cannot tell grey
# asphalt from grey pavers (round 73: the best photo rule held out reached a balanced accuracy of 0.62), so the
# choice comes from OSM surface tags (tools/ground_surface.py): a per-tile texture "Ground Surface" sampled with the
# photo's UVs, R = asphalt, G = surface known. Its default (T_Lawn_nosurface, black) is "unknown": the round-72 rule
# (clinker where red, pavers elsewhere). Optional like the paving maps: a master without them keeps round 72's graph.
ASPHALT_SHARED = {  # manifest lawn_material slot -> (texture object parameter, sRGB, compression, sampler type)
    "asphalt_d": ("Asphalt Albedo", True, "TC_DEFAULT", "SAMPLERTYPE_COLOR"),
    "asphalt_n": ("Asphalt Normal", False, "TC_NORMALMAP", "SAMPLERTYPE_NORMAL"),
}
SURFACE_PARAM = "Ground Surface"
TEXTURE_PARAMS["surface"] = SURFACE_PARAM
# The lawn look of realism round 77 (look77, 2026-12-12; Pavlo on twin_salamanca: "texture of grass on the left is of
# low quality"). Measured on r77l (coupled-carla tools/texture_audit.py): the twins' lawns rendered 1.2-2x brighter
# than the photos' grass (sRGB luma 118-125 vs 62-102), with a third of their fine detail (|Laplacian| / luma 0.035
# vs 0.11) and the tiling of one 1.6 m texture; the soft mask let the aerial photo's bluish shade through as cyan
# blotches inside the lawns, and the segmenter read the pale far lawn as road. The look adds (ue/twin_lawn.py):
#   * a second, darker and denser grass (ambientCG Grass001) mixed in by a 9 m macro noise, the turned, larger
#     sample taking over with distance (no visible repeat far away), and a value/saturation grade;
#   * dry patches whose amount follows the climate (lawn_dryness: dry-summer and arid places brown in patches);
#   * worn ground (ambientCG Ground003: soil with sparse grass) along the lawn's edges (kerbs, paths, paving) and
#     in shade holes inside a lawn, where the photo used to show through: the mask's own low mips say "lawn
#     around here", so no export or mask changes are needed;
#   * a sharper lawn edge (the mask's 0.35 m feather pushed towards 0/1).
# Optional like the paving: a master without these maps keeps the round-73 graph.
LOOK_SHARED = {     # manifest lawn_material slot -> (texture object parameter, sRGB, compression, sampler type)
    "albedo_b": ("Grass B Albedo", True, "TC_DEFAULT", "SAMPLERTYPE_COLOR"),
    "normal_b": ("Grass B Normal", False, "TC_NORMALMAP", "SAMPLERTYPE_NORMAL"),
    "wear_d": ("Wear Albedo", True, "TC_DEFAULT", "SAMPLERTYPE_COLOR"),
    "wear_n": ("Wear Normal", False, "TC_NORMALMAP", "SAMPLERTYPE_NORMAL"),
}
# Grass B Tile M / Wear Tile M: the maps' size (ambientCG 1.4 m and 2.1 m); Grass B Share: share of the second grass;
# Macro C M / Dry Patch M / Wear Noise M: sizes of the noise for the grass mix, the dry patches, the wear's breakup;
# Lawn Value / Lawn Saturation: grade of the grass (linear value multiplier; 1 = as the maps); Lawn Dryness: share
# of dry patches (lawn_dryness); Wear Amount: how much the edges wear; Far Start M / Far Range M: distance over which
# the larger sample takes over; Fill Max Luma: photo linear luma below which a non-lawn pixel inside a lawn (shade)
# is drawn as lawn or worn ground rather than the photo; Mask Sharpness: slope of the mask around 0.5.
LOOK_SCALARS = {"Grass B Tile M": 1.4, "Grass B Share": 0.45, "Macro C M": 9.0, "Dry Patch M": 6.0,
                "Wear Tile M": 2.1, "Wear Noise M": 3.0, "Lawn Value": 0.72, "Lawn Saturation": 1.1,
                "Lawn Dryness": 0.12, "Wear Amount": 0.55, "Far Start M": 10.0, "Far Range M": 30.0,
                "Fill Max Luma": 0.16, "Mask Sharpness": 2.0}
# Climate classes for the dry patches (coarse boxes of Koppen's dry-summer Cs and arid B climates in the populated
# areas; everything else temperate/humid): (south, west, north, east, dryness). A box list, not per place.
DRY_CLIMATES = (
    (30.0, -10.0, 45.5, 42.0, 0.45),       # Mediterranean basin (Iberia, southern France, Italy, Balkans' coast,
                                           # Greece, Turkey's coasts, Levant)
    (32.0, -124.5, 42.0, -117.0, 0.45),    # California
    (-38.0, -73.5, -30.0, -70.0, 0.45),    # central Chile
    (-35.0, 17.5, -31.0, 21.0, 0.45),      # Western Cape
    (-36.0, 114.0, -30.0, 119.0, 0.45),    # south-west Australia
    (-36.0, 136.0, -33.0, 140.0, 0.45),    # Adelaide
    (15.0, -17.0, 32.0, 60.0, 0.6),        # Sahara, Arabia, Persian Gulf
    (30.0, -117.0, 37.5, -103.0, 0.6),     # US south-west
    (-32.0, 118.0, -20.0, 145.0, 0.6),     # interior Australia
)
DRYNESS_DEFAULT = 0.12      # a temperate lawn has a few yellow patches too


def lawn_dryness(lat, lon):
    """Share of dry patches in a twin's lawns from its latitude and longitude (DRY_CLIMATES' first box that holds it,
    else DRYNESS_DEFAULT). Static: a level has no season (a lawn in a dry summer browns more than this)."""
    for s, w, n, e, dry in DRY_CLIMATES:
        if s <= lat <= n and w <= lon <= e:
            return dry
    return DRYNESS_DEFAULT


def proj_lat_lon(proj):
    """(lat, lon) of a PROJ string's +lat_0 / +lon_0 (a manifest's geo_reference, an OpenDRIVE geoReference), or
    None."""
    vals = {}
    for tok in (proj or "").split():
        if tok.startswith(("+lat_0=", "+lon_0=")):
            k, v = tok[1:].split("=", 1)
            try:
                vals[k] = float(v)
            except ValueError:
                return None
    return (vals["lat_0"], vals["lon_0"]) if len(vals) == 2 else None


def is_lawn(entry):
    """True for a manifest texture entry drawn with the lawn master."""
    return bool(entry) and entry.get("material") == "lawn" and bool(entry.get("lawn"))

# --------------------------------------------------------------------------- lit windows at night
#
# CARLA's weather pushes NightFactor (0 by day, 1 by night: a smoothstep of the sun altitude over
# +-carla.Weather.DayNightBlendDeg, 8 degrees by default) into the WeatherMaterialParameters collection
# on every weather change (Weather.cpp, AWeather::ApplyWeatherToSkyActor: "Materials gate night-only
# emissives on it"); CARLA's own M_FakeInterior windows and vehicle/traffic-light materials read it.
# The facade parent below is CARLA's M_GeneralMaster (copied, so MI_Brick01's look and the weather
# wetness stay) plus one emissive term added to its own:
#
#   lit      = saturate((Window Lit Share x NightFactor - mask.G) x 512)     a step on the window's rank
#   emissive += lit x mask.R x Window Light x lerp(Window Warm, Window Cool, mask.B)
#
# with the mask (facades.synth_window_lights) sampled at UV x WINDOW_UV_SCALE. At dusk the share
# grows with NightFactor, so windows come on one by one; by day nothing is lit.
NIGHT_DIR = "/Game/CoupledCarla/Materials"
NIGHT_MASTER = NIGHT_DIR + "/M_TwinFacadeNight.M_TwinFacadeNight"
NIGHT_PARENT = NIGHT_DIR + "/MI_TwinFacadeNight.MI_TwinFacadeNight"   # MI_Brick01's settings on it
NIGHT_NONE_TEXTURE = NIGHT_DIR + "/T_TwinWindowsNone.T_TwinWindowsNone"
NIGHT_SOURCE_MASTER = GM + "/000_Masters/M_GeneralMaster.M_GeneralMaster"
NIGHT_MPC = "/Game/Carla/Blueprints/Weather/Materials/WeatherMaterialParameters.WeatherMaterialParameters"
WINDOW_UV_SCALE = 0.25   # facades.MASK_UV_SCALE: the mask covers 4 x 4 facade texture tiles
WINDOW_TEXTURE_PARAM = "Window Lights"
WINDOW_SHARE_PARAM = "Window Lit Share"
WINDOW_NITS_PARAM = "Window Light"
WINDOW_COLOURS = {"Window Warm": (1.0, 0.70, 0.40), "Window Cool": (0.78, 0.86, 1.0)}

# Share of the windows lit while it is dark, by building use and local hour (0-23). Not measured: a
# plausible Dutch weekday, after household lighting-load and office-occupancy profiles -- homes peak in
# the evening, offices are lit in working hours and empty by 21:00 but for cleaners and stairwells,
# shop windows stay lit after closing (18:00, late opening to 21:00) into the night. coupled-sim (PR
# #142) lights a fixed 38 % of the windows; the evening values here average about that.
WINDOW_LIT_SHARE = {
    #            0     1     2     3     4     5     6     7     8     9    10    11
    "home":     [0.10, 0.06, 0.04, 0.04, 0.04, 0.06, 0.15, 0.30, 0.22, 0.12, 0.10, 0.10,
                 0.12, 0.10, 0.10, 0.12, 0.20, 0.35, 0.45, 0.50, 0.52, 0.50, 0.40, 0.25],
    "office":   [0.03, 0.03, 0.03, 0.03, 0.03, 0.04, 0.08, 0.30, 0.65, 0.75, 0.75, 0.75,
                 0.70, 0.75, 0.75, 0.70, 0.65, 0.50, 0.32, 0.20, 0.12, 0.08, 0.06, 0.04],
    "shop":     [0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.30, 0.40, 0.60, 0.90, 0.90, 0.90,
                 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.75, 0.65, 0.60, 0.50, 0.40, 0.30],
    "industry": [0.06, 0.06, 0.06, 0.06, 0.06, 0.08, 0.20, 0.45, 0.50, 0.50, 0.50, 0.50,
                 0.50, 0.50, 0.50, 0.45, 0.35, 0.25, 0.15, 0.10, 0.08, 0.08, 0.06, 0.06],
}
DEFAULT_WINDOW_HOUR = 20.0
# Luminance of a lit window in cd/m2 (UE emissive with the project's extended luminance range):
# a room seen through glass and curtains, brighter offices, shop windows lit for display.
WINDOW_NITS = {"home": 60.0, "office": 100.0, "shop": 250.0, "industry": 80.0}


def window_lit_share(use, hour=DEFAULT_WINDOW_HOUR):
    """Share of a use's windows lit at a local hour (fractional hours interpolate; unknown uses are
    homes)."""
    prof = WINDOW_LIT_SHARE.get(use, WINDOW_LIT_SHARE["home"])
    h = float(hour) % 24.0
    i = int(h)
    f = h - i
    return round((1.0 - f) * prof[i] + f * prof[(i + 1) % 24], 4)


def window_scalars(use, hour=DEFAULT_WINDOW_HOUR):
    """{scalar parameter: value} a textured facade MIC with a night mask gets."""
    return {WINDOW_SHARE_PARAM: window_lit_share(use, hour),
            WINDOW_NITS_PARAM: WINDOW_NITS.get(use, WINDOW_NITS["home"])}


# RoadPainter-bound instances: they must never appear in a pool (see the module docstring)
FORBIDDEN = ("MI_Road_Asphalt_A", "MI_Road_Asphalt_B", "MI_Road_Asphalt_B_Wet",
             "MI_sidewalk_01", "MI_sidewalk_04", "MI_sidewalk_04b")

# asset kind -> surface key, mirroring twinmodel.export.ue.KIND_MATERIAL. The repaint path
# reads it so a level baked before the riser split still gets the new riser pool.
KIND_KEY = {
    "drivable": "road", "parking": "road", "crossing": "road",
    "sidewalk": "sidewalk", "island": "sidewalk", "median": "sidewalk",
    "verge": "grass", "ground": "ground", "groundplane": "ground", "boundary": "ground",
    "curb": "curb", "riser": "riser",
    "marking_white": "marking_white", "marking_yellow": "marking_yellow",
    "building": "building",
    "water": "water", "water_still": "water_still", "waterbed": "waterbed", "quay": "quay",
}

# The bake writes metric planar UVs (1 uv unit = 1 m) while the CARLA masters are tuned for
# meshes whose UVs are roughly UE-cm sized, so the tiling parameters need ~100x the parent's
# value for the same texel density (MI_LargeLandscape_Grass ships Scale X/Y 0.005 -> 0.5,
# MI_RoadAsphalt_Town15 ships Base Scale 0.05/0.06 -> 5.0/6.0). The baker reads the parent's
# own value and multiplies, so a pool member that ships a different density keeps its own
# relative look; FALLBACK is used when the chain does not set the parameter at all.
METRIC_UV_FACTOR = 100.0
METRIC_UV_PARAMS = {
    "ground": ("Scale X", "Scale Y"),
    "grass": ("Scale X", "Scale Y"),
    "road": ("Base Scale", "Base Scale 2"),
}
METRIC_UV_FALLBACK = {"Scale X": 0.5, "Scale Y": 0.5, "Base Scale": 5.0, "Base Scale 2": 6.0}
# Sidewalks, kerbs, risers and facades deliberately keep their shipped tiling: with metric UVs
# those textures already repeat about every metre, and scaling them down made walls featureless
# (out/look_eixample/iter3). The kerb/riser UVs are hand-mapped onto a texture band anyway.

# Second variability axis: a pool member at index > 0 gets its tiling nudged, keyed by the
# master it ultimately sits on. Amplitudes are relative (0.15 = +-15 %).
#
# The jitter is applied ONLY to the parameters the baker already computes itself -- the
# metric-UV rescale above. Reading some other shipped parameter and writing it back scaled
# looked tempting but is not safe: what comes back is whichever value the override chain or
# the master default happens to hold, and writing that as an explicit override pins a value
# the material may have been getting from somewhere else. The first attempt did exactly that
# and moved the pavement's texel density on EixampleDemo. So: perturb what we own, leave
# everything else at the parent's shipped state, and let the pool carry the variety.
#
# NEVER jitter Puddles* / Raindrops* / Wetness either: those are the weather system's knobs
# (Weather.cpp pushes them through the WeatherMaterialParameters MPC).
JITTER_PARAMS = {
    "M_GeneralMaster": {"Scale X": 0.15, "Scale Y": 0.15},
    "M_RoadMaster": {"Base Scale": 0.10, "Base Scale 2": 0.10},
    "M_AutomaterialLandscape_2MatMaster": {"Scale X": 0.15, "Scale Y": 0.15},
    "M_AutomaterialLandscape_3MatMaster": {"Scale X": 0.15, "Scale Y": 0.15},
    "M_GenericMaterialMaster": {},
}


# --------------------------------------------------------------------------- selection

# Reviewed map-specific parents override a pool slot without changing tile selection.
MAP_PARENT_OVERRIDES = {
    ("EixampleDemo", "ground", index):
        "/Game/Carla/Maps/Twins/EixampleDemo/Materials/MI_TwinUrbanLawn_Dense"
    for index in range(4)
}


def parent_for(name, key, index, default):
    return MAP_PARENT_OVERRIDES.get((name, key, int(index)), default)


def pool(key):
    """The pool for a surface key (empty list for an unknown key)."""
    return list(MATERIAL_PARENTS.get(key, ()))


def mic_name(name, key, index):
    """Asset name of pool member ``index`` of ``key`` for map ``name``."""
    return "MI_%s_%s_%d" % (name, key, int(index))


def _crc(*parts):
    return zlib.crc32("|".join(str(p) for p in parts).encode("utf-8"))


def variant_index(name, key, tile, n):
    """Deterministic pool index for a tile: ``crc32(name|key|tile_x|tile_y) % n``.

    ``tile`` is the manifest's ``[i, j]`` World Partition cell (tile_m = 250 m by default), so
    the variation happens at district scale -- what "different neighbourhoods" means -- rather
    than breaking up a single street.
    """
    if n <= 1:
        return 0
    tx, ty = (int(tile[0]), int(tile[1])) if tile is not None else (0, 0)
    return _crc(name, key, tx, ty) % int(n)


def building_variant_index(name, key, building_id, n):
    """Deterministic pool index for a building: ``crc32(name|key|osm id) % n``."""
    if n <= 1:
        return 0
    return _crc(name, key, building_id) % int(n)


def real_size_scalars(key, parent_name):
    """{"Scale X": s, "Scale Y": s} that draw ``parent_name``'s texture at its real size on a ``key`` surface (s = 1 /
    REAL_SIZE_TILE_M), or {} when the key or the parent is not listed. Never jittered: a brick keeps its shape."""
    if key not in REAL_SIZE_KEYS:
        return {}
    tile = REAL_SIZE_TILE_M.get(str(parent_name).rsplit("/", 1)[-1].split(".")[0])
    if not tile:
        return {}
    s = round(1.0 / float(tile), 6)
    return {"Scale X": s, "Scale Y": s}


def jitter_factors(name, key, index, master):
    """{parameter: multiplier} for pool member ``index``, from the same deterministic hash.

    Index 0 is the canonical look and is never jittered, so a one-member pool (and the first
    member of every pool) renders exactly as it did before pools existed.
    """
    if int(index) <= 0:
        return {}
    params = JITTER_PARAMS.get(master, {})
    seed = "%s|%s|%d" % (name, key, int(index))
    out = {}
    for pname, amp in sorted(params.items()):
        u = (_crc(seed, pname) % 10000) / 10000.0   # [0, 1)
        out[pname] = 1.0 + float(amp) * (2.0 * u - 1.0)
    return out


def master_name(path):
    """Short master name from a ``/Game/.../M_Foo.M_Foo`` path (for JITTER_PARAMS lookup)."""
    return path.rsplit("/", 1)[-1].split(".")[0]
