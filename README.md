# CARLA Digital Twins

Build a drivable CARLA map from OpenStreetMap data.

The command line pipeline in `TwinModel/` is the supported way to make a twin: it runs headless, produces the OpenDRIVE, the meshes and the baked Unreal level, and needs no editor interaction.
An Unreal editor plugin is also included and is documented at the end of this file.

---

## Requirements

* Python 3.11 or newer, with the `twinmodel` package installed from `TwinModel/`
* A CARLA UE 5.8 checkout, built, for the baking stage
* The matching CARLA Python wheel, used to validate the generated OpenDRIVE

```sh
cd TwinModel
pip install -e .
```

---

## The pipeline

A twin is built in three stages. The first two are pure Python and need no Unreal; the third runs inside the editor as a commandlet.

```
OSM  ──1──>  <name>.twin + <name>.xodr  ──2──>  manifest.json + *.glb  ──3──>  Unreal level
      build                              bake-export                    bake_level.py
```

### 1. Build the model

Fetches the OpenStreetMap extract for a bounding box and turns it into the twin model and its OpenDRIVE.

```sh
python -m twinmodel build --bbox <south> <west> <north> <east> --name MyCity --out build/mycity
```

Useful options:

| option | effect |
| --- | --- |
| `--quick` | skip the OBJ mesh and preview PNGs; the twin and the OpenDRIVE only |
| `--no-imagery`, `--no-dem` | skip orthophoto and elevation acquisition |
| `--no-refine` | skip the imagery-driven refinement pass |
| `--fixture <file>` | use a cached Overpass JSON instead of fetching |
| `--profile <name>` | region profile: `nl_urban`, `eu_dense`, `us_urban`, `us_suburban`, `jp_urban`, `auto` (by country, with the country's open data: see [A twin of any place](#a-twin-of-any-place)) |

Kerb parking where OSM says nothing: in regions where parked cars line residential and minor streets
(`eu_dense`: Spain, France, Germany, Switzerland, Finland, ...), an untagged `residential`, `unclassified` or `tertiary` street
between building faces gets a parking lane from its leftover width, taking width from its sidewalks down to 1.5 m
when needed (one side of a two-way street, the kerb side of its traffic, or both with room); an explicit
`parking:*=no` (or `no_stopping`, `no_parking`) keeps the street without one. Also in `nl_urban`; not in `jp_urban`
(no kerb parking unless signed) or the US profiles, whose class defaults have parking lanes (TwinModel/DESIGN.md,
"Region profiles").

That leftover is not parking where a cycle path runs there: a cycle track OSM maps as a way of its own
(`highway=cycleway`), or, in the Netherlands, a BGT `wegdeel` with function `fietspad` as the strip next to the
pavement (fetched from PDOK and cached in the build's cache folder; `--no-street-areas` leaves it out). Such a side
gets a biking lane of the same width instead (a biking lane from the street's own tags is widened instead), and a
side whose own tags say `cycleway=track` gets its parking lane between the traffic and the track. The BGT and the
OSM street are often 2-3 m apart, so the match goes by the order of the strips across the street, not by their place
(`lanegraph._kerb_cycle_sides`, `twinmodel/ingest/street_areas.py`).

A cycle lane runs on to the next junction: OSM often tags `cycleway:<side>=lane` on one piece of a split way only, and
the lane stopped dead against the next piece's sidewalk (EhvCentre's Parklaan: the red lane ran into the paving, and
SUMO's cyclists rode the carriageway). A side with a biking lane hands a copy to the side it continues into across
every road-to-road link, up to the next junction, taking its width from that side's sidewalk down to the profile's
minimum (`lanegraph._continue_bike_lanes`), and the OpenDRIVE links biking lanes across such splits also when the
lanes inside them differ (parking on one piece). Biking lanes that stop at a road-to-road link: EhvCentre 13 -> 0,
TUeCampus 3 -> 0, AmsterdamDam 12 -> 0.

Outside the canyons the same map sets the carriageway's width (`lanegraph._street_area_carriageway`): where the BGT's
carriageway (rijbaan plus the parkeervlakken touching it, measured across the road every 3 m) is wider than the
twin's lanes, the extra width is parking bays along the kerbs, not raised pavement. Before, TUeCampus De Zaale (a
10 m brick rijbaan with cars along both kerbs) had 7 m of lanes and grey pavement where the cars stand; now it has
two 3.0 m lanes and two 2.0 m bays. Bays go along every kerb where the BGT draws parkeervlak; where it draws none,
only on two-way 30 km/h streets of the kerb-parking classes without cycle lanes on the carriageway (checked on the
aerial photos: elsewhere the extra was an advisory cycle lane, the buffer of a divided road's half, or a square). The
driving lanes narrow to 3.0 m at most to fit a bay (`LaneRules.area_lane_floor`), bays are 1.8-2.5 m, the pavement
keeps its width outside them, and the carriageway is moved onto the BGT's (up to 2.5 m). TUeCampus: 13 roads, EhvCentre
25, AmsterdamDam 1 (2026-12-12). Twins get it at their next build (a re-bake).

Road widths follow the real width (round 79): a narrow minor street (residential, living street, service,
unclassified, pedestrian) may have lanes down to 2.25 m (two cars pass at walking pace on 4.5 m, CROW) where its real
width says so; through roads and tapers keep the profile's 3.3 m floor, and the US profiles keep 10 ft everywhere.
The real width comes from, in this order: the official street-surface map measured kerb to kerb (NL: the BGT rijbaan,
with its parkeervlak and fietspad strips as parking and cycle lanes; in a street canyon the pavements are what is left
to the facades), the building faces (pavements narrow to 1.0 m first; narrower still, one shared surface without
raised pavements, as in Delft's historic alleys), and OSM `width`. Delft's narrow streets had 2 x 3.3 m lanes and two
1.5 m pavements (9.6 m) between facades 2.6-4.3 m apart; now canyon cross-sections wider than their facades fall from
22 % to 1 % of DelftCentre's canyon length, and the twins' carriageways match the BGT (median difference by length
+0.70 -> +0.01 m in Delft). Details: TwinModel/DESIGN.md, "Region profiles"; baked twins change at their next
re-export and rebake.

The stage ends by parsing the result with `carla.Map` and writing `report.json`; a non-zero exit means the OpenDRIVE did not validate.

### 2. Export the bake input

Turns the model into the per-tile geometry the baker imports.

```sh
python -m twinmodel bake-export build/mycity MyCity
```

Writes `build/mycity/ue/manifest.json` and one `.glb` per (layer, kind, tile) under `build/mycity/ue/meshes/`, plus the spawn points.

#### Water

Terrain models leave water empty (AHN has no data on it at all) and the elevation ingest fills those cells from their
neighbours (`ingest/elevation.py`, `_fill_nan`), which the road profiles keep (a bridge deck is profiled from its
banks). The export's water step (`twinmodel/water.py`, downloads in `twinmodel/ingest/water_data.py`, meshes in
`twinmodel/export/water_mesh.py`; on by default, `bake-export --water off` for the export as before) replaces that
fill under the water:

| | Where from |
|---|---|
| Water bodies | OSM everywhere: `natural=water`, `waterway=riverbank\|dock`, `water=*`, `landuse=reservoir\|basin` (with multipolygons), the sea from `natural=coastline`, waterway lines with a width (rivers 12 m, canals 8 m, streams 2 m when untagged). The Netherlands: the BGT's current `waterdeel` at ground level (PDOK, CC BY 4.0; dry ditches left out). A coupled-carla port tile (`--water-tile DIR`: `water.geojson`, `water_5m.npz`). Better sources win where they overlap (port tile, BGT, OSM areas, coastline, OSM lines); touching pieces merge into one body. Culverts and covered water (OSM `tunnel=*`, `covered=yes`, `layer<0`) and fountains (`amenity=fountain`, `water=fountain`: a basin on its square with a rim, which a bed burnt down a freeboard with walls around it would turn into a pit) stay dry, also where an area runs over them. |
| Level | The sea and a port tile's navigable water: 0 m (NAP / mean sea level). A terrain model that measured the water surface (Copernicus, GSI, ICGC, ...): its 20th percentile inside the body. Else (AHN): the 10th percentile of the banks 2 m outside the body less a freeboard by kind (river 0.8 m, canal 1.0, stream 0.4, ditch 0.3, harbour 1.5, lake 0.5, pond 0.4; `FREEBOARD_M`, an estimate). A river over 300 m long is sloped along its axis when its banks fall consistently the way it flows (at most 3 m/km), else flat. No estimated surface stands above its own banks, nor above the ground along a building on its edge (0.3 m under the ground at the bank points within 0.6 m of a footprint: a short stretch past a building, e.g. where a canal ends at a block, is not lost in the banks' percentile). Water is never inside a building footprint: the bodies are cut by the model's buildings. |
| Bed | Measured where surveyed: Rijkswaterstaat's bodemhoogte (1 m NAP grids, then 20 m; CC0) in the Netherlands, a port tile's beds. Else estimated: a depth by kind and local width (`estimated_depth`: a river 0.5 m + 6 % of its width, 1-10 m; a city canal 1.5-6 m; ponds 0.6-3 m; ...), reached from a natural bank at 1:1.5 down to the waterline (within 1 m of the outline: a higher bank is steeper) and 1:2.5 under it, rounded into the bottom, and straight down at a quay wall (the depth smoothed over each body, a Gaussian of half its width up to 15 m, so it changes gradually where a basin opens off a canal instead of in a step that the water shows as a lighter strip): the BGT's `kademuur`/`walbescherming`/`damwand`, OSM `man_made=quay`, an edge where an at-grade road, pavement or building meets the water, and an edge whose land stands 2 m or more over the water (a walled channel). Over a tunnel the bed stays 0.5 m above its ceiling. |

In the export the ground fill and the ground slab are cut out of the water (less what stands at grade on it: roads,
pavements, verges and buildings stay; bridge decks and tunnels do not count), the bed goes in as `waterbed` assets
(CARLA's dirt, Terrain; 1 m triangles within 4 m of the banks), walls from the land down to the bed as `quay` assets (brick, Wall: the baker sets the brick at its real size, 7.5 cm courses, on UVs in metres measured up from the water line, so courses stay level), and the surfaces at each
body's level as `water` (rivers, canals, harbours, the sea: `MI_Water_River`) and `water_still` (lakes, ponds,
basins: `MI_Water_Lake`), Water semantic. The baker gives the water surfaces no Nanite, no shadow and the
`OverlapAll` collision profile: vehicles and walkers fall through to the bed, `world.cast_ray` still reports the
surface as Water. The manifest gets a `water` section (bodies, levels and where they came from, bed sources, wall
lengths), `ue/water/` the bodies as GeoJSON (`water.json`) and the bed grid (`bed.npz`), and the OpenDRIVE a
`<userData code="twinWater">` element: one line per ring, "<body> <level> x,y x,y ..." in CARLA metres (coupled-carla's
`coupledcarla.water` format), roads and junctions untouched. `tools/surface_gaps.py` never fills water as a gap. A twin box larger than 150 km2
(`water_mesh.MAX_EXTENT_KM2`) gets no water step (logged; `--water on` fails instead).

Walkers stay out of the water: the bed meshes carry no navigation data (`bake_level.NAV_EXCLUDED_KINDS`, the static
mesh's `bHasNavigationData` off), so the pedestrian navigation mesh (built from blocking collision, which the
overlap-only surface is not) has a hole where the water is instead of lying on the bed under it. Before this
(2026-12-07) 7.05 % of AmsterdamDam's `get_random_location_from_navigation` points, 4.85 % of ZurichHB's and 0.25 % of
EhvCentre's lay under the water; after it none. A level baked before: `python ue/water_navmesh.py --editor ...
--uproject ... --name <Level>` turns the flag off on its bed meshes and runs `WorldPartitionNavigationDataBuilder`
again (the navigation data chunk actors are written under new names, the old ones deleted).

The ground slab (`groundplane`) and the quay walls follow the roads on the ground only (layer 0, no bridge:
`TwinModel.sample_z(..., ground=True)`); before 2026-12-09 they followed the nearest road of any level, so under an
elevated road (Shibuya's Route 3) the slab rose to the deck, 2-26 m over the street, and buried the street in its
shadow. A level baked before keeps the rest of its content when only those meshes are re-imported from a new export:
`ue/reimport_meshes.py --manifest <new>/ue/manifest.json --name <Level> --assets <names>` (editor Python; the assets
whose `.glb` differs from the old export's), then `ue/water_navmesh.py` for the walker navigation mesh.

#### The Netherlands: national open data

`--profile nl_urban` (also chosen by `auto` when the country lookup returns NL) uses the Dutch national datasets
instead of the global ones:

| Layer | Provider | Source |
| --- | --- | --- |
| elevation | `ahn_wcs` | [AHN](https://www.ahn.nl) DTM, 0.5 m, NAP heights, from the PDOK WCS in 1 km tiles (CC0) |
| orthophoto | `pdok_luchtfoto` | [PDOK Luchtfoto](https://www.pdok.nl) RGB, current year, 8 cm, from the WMS (CC BY 4.0) |

After the bake export, the extruded OSM buildings can be swapped for [3DBAG](https://3dbag.nl) LoD 2.2
buildings (BAG footprints with AHN lidar roof shapes, CC BY 4.0); the OSM meshes are kept in
`meshes/osm_buildings/`:

```sh
python TwinModel/tools/threedbag_buildings.py build/mycity
```

The ground (open lots, courtyards, gardens, block interiors and the apron: the `ground` and `groundplane`
assets) can then be textured with the 8 cm aerial photo, one 2048 px texture per 250 m tile (12 cm a pixel),
like the 3DBAG roofs; roads, sidewalks, kerbs and markings keep CARLA's materials. Trees, shelters and other
objects standing more than 2 m above the terrain (AHN 0.5 m surface minus terrain model, CC0) are replaced by
the visible ground around them, since the scenery places the trees in 3D, and cast shadows are brightened.
Outside the Netherlands the twin's cached ortho is used, without the object fill; an export without its build's
cache (copied to another machine) fetches it again from its country's providers (`twinmodel.regions`; the country
from the build's report, else OpenStreetMap) into `<build>/data` (e.g. NYS orthos, then NAIP in the US; Helsinki's
city photo, then MML's in Finland; never the rendered map tiles), and adds the provider to the level's
`ATTRIBUTION.md` (an export made before `twinmodel twin` wrote that file gets it whole, from its manifest; the bake
copies an `ATTRIBUTION.md` found beside the manifest and warns when there is none).

**Lawns (2026-11-28).** The photo says where a lawn is, not what grass looks like: at street level a 12 cm texel is
a smear, and an ortho's lawns are pale and bluish (haze; blue/green 0.8 in Salamanca's PNOA tiles against about 0.5
for a lawn seen from the street), so they rendered as a flat cyan-green sheet. Each ground tile now also gets a
small lawn texture (`twinmodel/export/lawn.py`; 1024 px, A = lawn mask, RGB = tint): grass where the photo is green
outside the roads, sidewalks and buildings, never blue-green water; tree crowns (no surface model outside the
Netherlands) count as lawn only in a park, not on a plaza; shadows and trunks inside a lawn stay lawn; verges are
lawn throughout. The tint keeps the photo's brightness and dryness (a straw-coloured summer lawn), never its hue.
The bake draws these tiles with a lawn master (`ue/twin_lawn.py`, one per level under
`/Game/Carla/Static/Lawn/Twins/<Name>`, so level copies take it along): a tiling CC0 grass (ambientCG Grass004,
1.6 m, colour + DirectX normal + roughness, fetched by `tools/fetch_lawn_textures.py` into
`~/.cache/twinmodel/lawn` and copied into the export's `textures/lawn/`; not in git) in world space, two samples
blended by a macro noise and a brightness swell at 23 and 71 m against the tiling, matte (specular 0.3: no sky
sheen), and the photo where the mask is 0. `--no-lawn` keeps the photo as the lawn. Not weather-aware: a wet lawn
looks dry. Ground textures are 4096 px per tile (6 cm) where the photo has 10 cm or finer (PDOK, Helsinki),
else 2048 (`--px auto`; a 25 cm ortho gains nothing from more texels).

**Paving detail (2026-12-07, realism round 72).** Outside the lawns the ground is the photo alone, and at eye
level a 6-25 cm texel is a smear: a pavement looked like grey felt. The lawn master now multiplies street-scale
paving into the photo's part: generated CC0 maps (`tools/paving_textures.py paving_detail`: Dutch clinker in
stretcher bond and grey concrete pavers, 2 m tiles in world space, colour + normal, written beside the grass maps in the export's
`textures/lawn/`), each divided by its own mean luma so that only the pattern is added and the photo's colour from
above stays; clinker where the photo is reddish ((r - b) / (r + g + b) above 0.12), pavers elsewhere; share 0.85
(`Paving Detail`), with the pavers' normal map. A baked level gets it without a rebake: `ue/twin_ground_detail.py`
(maps with `--maps DIR` outside the editor, then the same script in a commandlet rebuilds each level's
`M_TwinLawn` in place; `--off` sets the share to 0).

**Asphalt on the photo ground (2026-12-08, realism round 73).** Pavers everywhere also put joints on asphalt
car parks, service yards and paths. A third surface, a jointless grey asphalt (fine 2-8 mm aggregate, faint
mottling, a few hairline and sealed cracks; `paving_textures.py` style `asphalt`, a 4 m tile sampled twice, turned
and scaled, against tiling; luma only with mean 1 and its normal, like the pavers), is drawn where the ground is
asphalt. The aerial photo cannot tell grey asphalt from grey pavers: measured on the seven twins against OSM surface
tags, the best photo rule (linear luma and 2 m local contrast) had a balanced accuracy of 0.62 held out per twin
(0.48-0.71) and an asphalt precision of 0.63, and the classes' brightness even flips between cities. So the choice
comes from OSM: `tools/ground_surface.py` turns surface-tagged areas (car parks, `area:highway`, squares,
multipolygons) and highway lines (buffered to `width` or a default per type; smaller features painted over larger
ones; features without a known surface paint nothing) into one small texture per ground tile
(`T_<Name>_ground_<x>_<y>_s.png`, 512 px, R = asphalt, G = surface known), which the tile's lawn instance samples as
`Ground Surface` with the photo's UVs. Unknown ground (no tag, about 92 % of the photo ground on the European
twins) keeps round 72's rule: clinker where red, pavers elsewhere. `ground_photo.py` writes the textures into new
exports (`--no-surface`: without); baked levels get them in place:
`python tools/ground_surface.py EXPORT/ue --out SDIR`, then the commandlet
`ue/twin_ground_detail.py --maps DIR --surface SDIR [Name ...]` (rebuilds `M_TwinLawn`, imports the asphalt maps and
the tiles' surface textures, and sets them on `MI_<Name>_ground_<x>_<y>`). A level without the asphalt maps keeps
round 72's graph; `--off` still sets every surface's share to 0.

**Roofs, canopies and bridges out of the photo ground (2026-12-09, realism round 74).** An aerial photo sees the top
of whatever is highest, and two kinds of overhead structure were drawn flat on the ground as photos of their roofs:
structures that are not buildings of the twin (EhvCentre: the station's solar-panel platform roof and the bus
station's canopies lay on the platforms and bus bays under them) and, in the Netherlands, anything over a gap in
AHN's terrain (under a roof AHN has no ground points, so DSM minus DTM was unknown and the standing-object fill never
saw it). `tools/ground_covers.py` finds both, generically: OSM `building=*` (any value but no/proposed/demolished/
construction; plain buildings and parts only where wider than 3 m beside the twin's own footprints, so another
outline of the same building adds nothing), `man_made=canopy`, `amenity=shelter`, `covered=yes` areas (platforms,
car and bike parks), car parks with `parking=multi-storey|carports|rooftop`, bike sheds, and decks: `bridge=*` areas,
`man_made=bridge`, highway and railway lines on a bridge or `covered=yes` (buffered to their width); never anything
underground (`tunnel`, `layer` < 0, `location=underground`). A deck's top may be the twin's ground itself (Eindhoven's
tracks run over the Vestdijktunnel at the twin's ground level), so a deck counts only where it stands more than 2 m
above the twin's own ground mesh: by AHN's DSM in the Netherlands, elsewhere where the twin draws a deck (a road
mesh) over at least 20 % of it, or for railway bridges no road tunnel runs under. In the Netherlands AHN also adds
every surface over a terrain gap that stands 2 m above the twin's ground (AHN's DSM and DTM per tile, cached as
`ground_photo/ahn_<tag>.npz`). Only seen ground is changed (not the twin's buildings, roads, sidewalks, kerbs or
water). These areas are filled with plain ground (`groundphoto.fill_plain`): the colour of the ground within 4 m
around each area (without its darkest and brightest pixels, the larger of its red and grey groups, so a canopy
between a red cycle path and grey pavers takes one of them, not pink), blended into the photo over 2 m, with the
photo's own grain; the lawn master then draws the area's pavers, clinker or asphalt as everywhere else.
`ground_photo.py` does this in every export (`--no-covers`: as before). Baked levels without a rebake: extract the
level's own tiles from its `.uasset` files (a JPEG-imported texture keeps the JPEG), fix them offline, re-import the
changed ones in a commandlet:
`python tools/ground_covers.py EXPORT --extract CONTENT/Carla/Maps/Twins/<Name>/Textures --out BAKED/<Name>`,
`python tools/ground_covers.py EXPORT --baked BAKED/<Name> --out DIR/<Name>` (writes only the changed tiles and
`changes.json`; `--preview F.jpg --box x0,y0,x1,y1` a top-down image), then
`UnrealEditor-Cmd <uproject> -run=pythonscript -script="<abs>/ue/twin_ground_retile.py --tiles DIR Name ..."`
(same assets, same material instances; undo = the `.uasset` files from a backup). `--stats` counts the covered
ground per kind. Seen ground filled in the four pilot twins (their baked tiles, 2026-12-09):

| twin | tiles changed | m2 filled | from OSM | AHN gaps only | largest OSM kinds (m2) |
|---|---|---|---|---|---|
| EhvCentre | 61 / 64 | 83,500 | 23,500 | 59,900 | roof 10,500 (the station's solar roof), building:part 7,500, multi-storey parking 6,000, man_made=bridge 3,600, covered 2,300 |
| TUeCampus | 43 / 48 | 46,700 | 15,800 | 30,900 | building 3,800, building=parking 3,700, covered 2,800, building=bridge 1,600 |
| SalamancaPlaza | 18 / 36 | 8,500 | 8,500 | (no DSM) | buildings missing from the twin 7,300, shelters 230 |
| ShibuyaCrossing | 16 / 16 | 24,700 | 24,500 | (no DSM) | buildings 14,300, train_station 3,000, rail bridges 2,400, building:part 1,300, subway bridges 1,200 |

AHN gaps that are mostly green in the photo (a wood's crowns: AHN has no ground points under dense trees) are no
covers (`groundphoto.drop_vegetation`); along the twin's footprints only gaps wider than 3 m count (AHN's gap reaches
past the walls).
Not handled: a canopy built after AHN's survey and missing from OSM; outside the Netherlands a pedestrian deck the
twin does not draw (no surface model to tell).

**Measured green is lawn (2026-12-12, realism round 77).** The lawn mask finds grass by its colour, and under
tree crowns, in the shade of buildings and in leaf-off spring photos (PDOK flies February to April) a lawn is
grey-brown: in realism round r76b only 42 % (EhvCentre) and 45 % (TUeCampus) of the BGT's planted ground off the
twins' roads, pavements and buildings was lawn in the twin; the rest was drawn as pavers. (Round 77 found this
while chasing the realism sheets' "road too wide": that complaint is mostly ground beside the lanes read as road,
but a what-if with grass on that ground showed the score's segmenter calls most flat ground under a street camera
road even when it is grass, so the lawns alone do not move it.) `tools/ground_green.py` now gives the lawn mask
the ground a register maps as planted: in the Netherlands every current BGT `begroeidterreindeel` at ground level and
planted `ondersteunendwegdeel` (verges, islands; CC BY 4.0, credited as `bgt_begroeid`), elsewhere OSM green areas
(landuse grass/meadow/village_green/flowerbed/forest/orchard, natural grassland/heath/scrub/wood, grass pitches;
not with a paved `surface`) minus highway lines at their width and paved areas (squares, car parks, pedestrian
areas). It is lawn wherever free (never on buildings or the twin's own surfaces), whatever the photo shows there,
with the mask's usual soft edge; the tint is unchanged. `ground_photo.py` does it in every export (`--no-green`: the
photo's lawns only). Baked levels without a rebake: `python tools/ground_green.py EXPORT/ue --out DIR` writes the
export's lawn masks with the measured green added (only tiles that change, `changes.json` with `"suffix": "l"`;
`--measure` reports only), and `ue/twin_ground_retile.py --tiles DIR Name` imports them over the level's
`T_<Name>_ground_<x>_<y>_l` with the bake's lawn settings. Planted ground off the twins' surfaces and how much of it
is lawn (2026-12-12, before -> after):

| twin | source | planted ground (m2) | lawn there | lawn masks changed (export) |
|---|---|---|---|---|
| EhvCentre | BGT | 352 802 | 42 % -> 100 % | 60 of 64 |
| TUeCampus | BGT | 630 209 | 45 % -> 100 % | 46 of 48 |
| AmsterdamDam | BGT | 1 894 | 22 % -> 100 % | 8 of 36 |
| SalamancaPlaza | OSM | 6 547 | 39 % -> 100 % | 14 of 36 |
| ShibuyaCrossing | OSM | 566 | 7 % -> 100 % | 4 of 16 |
| ZurichHB | OSM | 25 515 | 22 % -> 100 % | 16 of 36 |
| NycMidtown | OSM | 165 | 0 % -> 100 % | 2 of 36 |

Planted ground matters in green towns and campuses; a dense centre's open ground is mostly paved (squares,
pedestrian areas), which this does not change.

**Lawn look (2026-12-12, realism round 77).** Seen in the twin_salamanca clip a lawn was one bright, smooth,
tiling grass with cyan-white blotches (r77l against the photos: lawn luma 118-125 vs 62-102, fine detail a third
of a real lawn's, TUeCampus saturation 0.27 vs 0.41; the far lawn so pale the segmenter called it road). The
blotches were the ortho's bluish shade showing through where the mask is partial or has holes (shade is excluded
from the mask). The lawn master (`ue/twin_lawn.py`, `LAWN_VERSION` 4) now has, when the export has the look maps
(`tools/fetch_lawn_textures.py`: ambientCG Grass001, a dark dense grass at 1.4 m, and Ground003, worn soil with
grass at 2.1 m, CC0; credited as `ambientcg_grass001` / `ambientcg_ground003`): a second grass mixed in by a
9 m noise (no repeat at any distance), turned 90 degrees; a camera-distance blend from 10 m over 30 m to the far
grass instead of the photo; dry patches (straw) by climate (`lawn_dryness` from the geo reference: 0.45 in
Mediterranean climates such as Salamanca, 0.6 in deserts, 0.12 elsewhere), lowered to what the place's own aerial
photo shows (round 78: Salamanca's lawns are watered, green in the PNOA ortho, 0.14; `lawn.measured_dryness` over
the lawn mask's green pixels, used once 20,000 pixels are measured, never raising the climate's value since the
orthos' white balance differs; `tools/ground_photo.py` writes it into the manifest, `tools/lawn_dryness.py
EXPORT/ue ... --look DIR` into a baked level's look.json for `twin_lawn_look.py`); one value and saturation (0.72, 1.1);
the mask's own low mips as "lawn around here", so a hole or a partial mask inside a lawn is filled with grass where
the photo is dark (shade) and worn ground where it is bright, and the lawn's edge is worn (bare soil, Ground003)
over about a metre towards kerbs and paving; and a sharper mask edge (`Mask Sharpness` 2). All are scalars on
`M_TwinLawn` (`look_scalars` in the manifest's `lawn_material`). Baked levels without a rebake:
`python ue/twin_lawn_look.py --maps DIR` fetches the maps outside the editor, then in the editor
`ue/twin_lawn_look.py --maps DIR [Name ...] [--set Lawn_Value=0.7] [--off]` rebuilds every level's `M_TwinLawn`
in place (the tiles' instances keep their parent; the old lawn and paving scalars are kept).

**Weathered walls (2026-12-12, realism round 77).** Against street photos the twins' facades had 40 % of the fine
detail (Salamanca and Shibuya: 0.050 vs 0.12 |Laplacian|/luma) and more saturation (0.24-0.25 vs 0.16-0.19): a flat
paint colour. `facades.synth_facade` now weathers the wall layer of plaster, concrete, brick and tile styles before
the windows, bands and ironwork are drawn on it (those stay exact): paint faded towards its own grey (12 %), a
grey-brown film of dirt uneven over metres (13 % on average), rain streaks that come in patches, and on plaster and
concrete a trowelled grain in the albedo and the normal map (`WEATHER_WALLS`, `_weather`, own random draws; the
other draws are unchanged). New bakes get it. Baked levels: `ue/twin_facade_detail.py --textures DIR --name Name
--region R --existing <Content>/Carla/Maps/Twins/Name/Textures` draws every facade texture the level has (each style
and variant, the region's look where bay and storey match), then in the editor `--textures DIR1,DIR2,...` imports
them over the level's own assets.

**Grass blades (2026-12-12/13, realism rounds 77-78).** A texture has no silhouette and up close reads as a flat
green carpet (Pavlo, twin_salamanca): `tools/grass_scatter.py EXPORT/ue --out FILE` puts points (0.5 m jittered
grid, seeded per tile) where the lawn mask is sure (>= 0.8), at least 0.4 m from its edge and within 14 m of it
(cameras stand on roads and paths; the inner part of a big park is never seen closer); over `--max-points` (400 k)
the band narrows to 4 m, then the spacing widens, so a campus of lawns stays bounded (TU/e: 336 k at a 4 m band).
`ue/twin_grass.py --points FILE Name` plants CARLA's own grass tufts (`/Game/Carla/Static/Vegetation/Grass`, Nanite)
there as foliage: `ue/grass_look.py` picks the squattest usable meshes and sizes each to a mown lawn (6-14 cm,
5-12 cm where the lawn is dry), several tufts per point when one is too small for its cell, random turn, no
collision or shadow, culled from 22 to 35 m; their colour follows the place (`lawn_dryness`: material instances of
the tufts' own material with straw and olive per-instance colour variation in a dry-summer lawn, green in a
temperate one; shared per dryness bucket, `MI_TwinGrass_D45_*`, `FT_TwinGrass_D45_*`). The tufts take the dryness of the level's `M_TwinLawn` (so plant after `twin_lawn_look.py`). Each tuft stands at the
height of the level's own ground tile under it (a line trace, else the plane of the tile triangle under it, as a
commandlet's traces miss a World Partition level's tiles: round 77 used the nearest vertices and left half of
Salamanca's points out; none where something else is above the ground); `--off` removes
them, `--info` lists the meshes and their colours. The instances live in the level (World Partition: one foliage
actor per grid cell), so a rebake drops them: run it again after one. The points must come from an export with the same
ground as the level: water bodies (the twin's water step) are cut out of the ground plates and the slab, and an older
export without them put 43 % of ZurichHB's points in the Limmat and Sihl, where the planting finds no ground
(green river water reads as lawn in the aerial photo; 2026-12-22). `twin_grass.py` warns when over 5 % of the
points miss the level's ground; then re-export the twin from its `.twin` model and scatter again.
What the blades take part in is `grass_look.LOD` (grassfps80, 2026-12-22): the main view only, up to the cull
distance, with no shadow, hardware ray tracing (Lumen, reflections), distance fields, Lumen surface cache, world
position offset or HLOD, and with the scalability knobs on (`foliage.DensityScale`, `foliage.CullDistanceScale` thin
or shorten them below Epic). A level planted before gets the same in place, without a replant (same instances):
`UnrealEditor-Cmd <uproject> -run=pythonscript -script="<abs>/ue/twin_grass_lod.py Name ..."` (`--info` reports the
grass components and their settings, `--lod FILE` a trial with other values).

**Holes in a lawn (2026-12-13, `LAWN_VERSION` 5).** Pale specks the lawn mask left out (sun flecks and inpainted
tree crowns in the aerial photo) showed as soft white blotches on TU/e's lawns: the round-77 fill took a hole as
grass only where the photo is dark. Now a small hole deep inside a lawn (the mask's 4 m mip above 0.88 and its
1 m mip above 0.7) is grass whatever the photo's brightness; a path keeps its photo, as its neighbourhood is not
all lawn. Baked levels: `ue/twin_lawn_look.py --maps DIR` again rebuilds the masters in place.

**Photo colour (2026-11-29).** An aerial photo is taken through a kilometre of air and lit by its own sun, and as
albedo that showed: GSI's hazy Shibuya photo (black level 54/72/84, blue the highest) rendered the plaza pale
blue, and the shadow lift, with a gain per channel up to 2.6, turned EhvCentre's rail yard and dark asphalt (never
shadows) into bleached sand with turquoise patches. Now the shadow lift uses one gain for all channels (the
sunlit/shadow brightness ratio, at most 1.9) and corrects only 35 % of their colour difference, and after all
tiles are cut one balance for the whole twin (`groundphoto.photo_balance`) takes the haze over a real ground's
darkest out in linear light and makes the near-neutral paving neutral, a little warm (gains within 15 %); tiles
stay seamless, the brightness stays (Spanish sandstone is bright). `--recolour` balances an export's existing
tiles, `--no-balance` skips it. The lawn mask and tint are measured on the photo before the balance.

**Chunked bake with the twin's own steps (2026-12-06).** `ue/bake_city.py` (from the citytwin branch) bakes a twin
into one World Partition level chunk by chunk (`ue/bake_level.py --level-mode new|append|finish`, `--xodr`), now
with this branch's `bake_level.py`: the water kinds, `--server-signs`, the place record and the far ring (the
manifest's, once, in the finish step; the chunks run with `--far-ring none`). Before, a chunked bake ran from a
citytwin copy that had none of these (a water export baked there got its water surfaces solid, Nanite and shadowed).

**Bake: the lawn master needs its grass maps (2026-11-29).** `ue/bake_city.py` (citytwin) writes chunk manifests into
its work folder; it made every path in them absolute except `lawn_material`'s, so the lawn master never found its
grass maps, logged a warning nobody read, and all eight v10 twins were baked with the photo as their lawns
(turquoise and blocky in twin_salamanca). The chunk manifests now carry those paths too, and a missing lawn master
is a report warning that `bake_city` prints per chunk.

```sh
python TwinModel/tools/ground_photo.py build/mycity            # --undo puts CARLA's ground back; --no-lawn: photo only
```

Central Eindhoven (1.6 x 1.6 km): 2,094 roads, 242 junctions, AHN terrain 12.1-23.9 m NAP, 3,654 3DBAG
buildings (274k triangles); its 64 ground tiles take 4 minutes and 64 MB of JPEG textures, with 9.8 % of the
ground replaced (standing objects) and 2.2 % brightened (shadows). Public Overpass servers often time out on an area this size; the OSM stage then
fetches it in four quarters and merges them.

#### A twin of any place

`python -m twinmodel twin` goes from a place to a baked level in one command, with the best keyless, openly
licensed data of the place's country (`twinmodel/regions.py`; every provider is skipped outside its coverage and
the next one takes over, so a failing or absent service never stops the twin):

```sh
python -m twinmodel twin "Plaza Mayor, Salamanca" --name SalamancaPlaza --size 1.0          # stages 1-2 and the extras
python -m twinmodel twin --bbox 35.6555 139.6955 35.6635 139.7055 --name ShibuyaCrossing \
    --bake --carla-root ~/carla58/carla --engine ~/carla58/UnrealEngine5_carla \
    --carla-python ~/carla58/venv/bin/python --no-nav-build                                # ... and stage 3
```

It finds the place with Nominatim (or takes `--bbox`), runs `build --profile auto`, `bake-export`,
`tools/real_buildings.py`, `tools/ground_photo.py` where the country has an open aerial photo,
`tools/road_clearance.py`, then three passes that every twin gets (each redone on every run, from the uncut
meshes):

- **detail** (`tools/landmarks.py`, `tools/osm_detail.py`): OSM's 3D tagging of the buildings: open ground floors
  and passages, doors at the OSM entrances (revolving doors where tagged), steps with handrails and landings. A
  landing runs on along its flight from the top step to just past the door, widened to reach a door beside the flight,
  and never lies over the steps (one turned towards a door 21 degrees off the axis laid a slab over half of Atlas's
  north stairs, 2026-11-29); a flight standing more than a quarter on a road surface (an OSM steps way drawn along a
  street the twin made wider) is left out, and so is a flight or landing lying more than 15 % on one made before (two
  OSM ways for one flight: 1.45 m slabs on ShibuyaCrossing's steps). **Footbridges**: an OSM footway, path or cycleway
  with `bridge=*` is no OpenDRIVE road, so over a canal the level had the bridge's steps on both quays and water
  between them (DelftCentre's Bagijnhofbrug, 2026-12-12). Where a quarter of such a way has no surface under it, it
  now gets a deck (0.45 m slab, its `width` tag or 2.5 m) running straight from the top of the steps at each end (else
  the quay), with 1.0 m railings; bridges on a road surface or over a street are left alone. DelftCentre gets 45
  decks (501 m), AmsterdamDam 13. `python tools/osm_detail.py <ue> --rebuild-steps` redoes an export's steps, footbridge
  decks and their railings in place. An
  arcade or passage under a raised building part gets a back wall wherever it meets the building's closed ground floor,
  so it never opens into an empty shell; a part raised more than 20 m (a high bridge or overhang) leaves the ground
  floor under it closed. A twin
  can also name hand-described landmarks (`SPECS` by twin name); the TU/e campus has Atlas's curtain wall, the
  TU/e letters on Vertigo, the De Zaale passage and Neuron (below).
- **gaps** (`tools/surface_gaps.py`): slots and holes between road and pavement meshes, where the ground plane
  (about 0.35 m lower) showed through as dark slits across the street, are closed with the surface around them
  (same kind, on the plane of the nearest triangle: kerbs stay kerbs); a wider strip between different surfaces
  gets the aerial-photo ground at their height, except a strip between the carriageway and a pavement (a pavement
  corner the export left out), which gets the surfaces around it (2026-11-29: a pale photo wedge on EhvCentre's
  paving). A neighbour steeper than 60 degrees (a kerb face, a step riser) gives
  its top edge instead of its plane, and no patch point lies more than 0.4 m above or below the triangle it extends,
  so a patch can never dive under the street. Past a triangle's edge its slope goes on at 12 % at most (a sloping
  sliver along a pavement's edge lifted a patch 0.25 m over the pavement beside it). A gap with the same surface at the
  same height on two opposite sides is that surface, whatever lies nearer: a footpath crossing a cycle path is
  pavement up to the cycle path's kerb, not a road-height notch cut into the pavement. A patch is a closed plate like the export's own: it stops at the edge
  of a lower surface instead of reaching over it, every step of more than 3 cm between a patch and its neighbour
  gets a kerb face (the riser material), an edge on nothing gets a skirt down under the ground plane, and two kinds
  of patch in one gap meet on a straightened line, not on the 0.2 m cell staircase (open 15 cm staircase risers
  showed black on the De Zaale kerbs where a footpath crosses the cycle path). Patches reach 15 cm under the
  surfaces they meet, so no crack is left where a surface's edge falls inside a cell. TUeCampus: 463 gaps
  (527 m2); EhvCentre: 2,429 (3,632 m2); the other twins 344 (Salamanca) to 2,338 (Shibuya).
  No patch lies on steps (their footprint and 0.3 m round them is never a gap). A kerb face standing between two
  surfaces at the same height and sticking out of both is the old end of a surface something later joined on, and is
  removed (with the 12 cm strip it may enclose): a 15 cm kerb across De Zaale where the Atlas passage was levelled,
  which cars drove over (twin_tue_campus, 2026-11-29). So is a face that sticks out of a level surface in part and
  runs on buried in one at its top (no kerb edge there either): one face of that old kerb ran 2.3 m across the lane
  and 2.2 m on under the pavement, a 15 cm fin left in the road (2026-12-12). With the level's OpenDRIVE (`--xodr`, as `twin` passes it), a
  thin kerb-high sliver of ground or pavement that a drivable lane's centre line crosses (up and back down within
  1.5 m: a wedge left between two road meshes at a joint) is taken out first, so the passes close it with the road.
  So is a strip thinner than that walk's 10 cm samples that a wheel track crosses (the lane's centre and 0.4 m and
  0.8 m to either side, swept every 1 cm): up more than 3 cm and back down within 0.5 m on thin triangles of ground,
  pavement or verge, grown only inside the lanes. Under Atlas the old end pavement of De Zaale stayed as 15 cm high,
  1-5 cm wide strips across the road, broken just where the lane centre lines run, and every car jumped 25-37 cm
  there (twin_tue_campus at 4 s, 2026-12-12; a 2 mm step at the passage's joint does nothing, measured on CARLA 1.0).
  The export's files are kept in `gaps_backup/` and put back on a re-run.
- **check** (`tools/surface_check.py <ue> --xodr <level>.xodr`, read-only): walks every drivable lane's centre line
  every 10 cm on the export's surfaces (what the bake turns into the road and its collision) and reports **bars**
  (up and back down within 1.5 m), **steps** (more than 3 cm beyond a 15 % grade), **walls** (a steep face the lane
  crosses standing more than 3 cm out of it), **ridges** (a kerb-high strip of ground or pavement a wheel track
  crosses within 0.5 m, swept every 1 cm), and on the steps **plates** (a landing or patch lying on a tread) and
  **buried** treads (the export's ground over a flight's lower steps); exit code 1 on a defect other than buried.
  Results of 2026-11-29 for every twin: below the TU/e landmarks.
- **paving** (`tools/road_paving.py`): brick and sett streets (OSM `surface`) paved in the road surface itself
  (herringbone clinkers in the Netherlands, grey pavers elsewhere, setts), no overlay slabs. The road meshes are cut
  along the streets' outlines (a higher-class road keeps the junction): whole triangles by their centre left a
  sawtooth of red clinkers reaching into EhvCentre's junctions that read as red spilled over the carriageway.
  A passage through a building (`tunnel=building_passage` or `covered=yes`, mapped on layer -1 only to pass under
  the building) is paved on the street's level: read as layer -1, De Zaale's clinkers stopped at Atlas in a round
  end cap and the passage stayed grey asphalt around a red half disc (twin_tue_campus, 2026-12-12).
- **cycle** (`tools/cycle_paths.py`): red cycle paths in the surface itself (the Netherlands: the BGT's asphalt
  `fietspad` polygons and the OpenDRIVE's `biking` lanes, never on its car lanes; on the carriageway's own meshes only
  the biking lanes, as a BGT polygon reaching over a junction spilled red across it, 2026-11-29): every surface mesh is cut along
  the paths' outlines (`twinmodel/xodrlanes.py` reads the lane outlines), the pieces inside become red asphalt
  (`paving_textures.py red_asphalt`), flush, with the mesh's own kind and semantic; the OpenDRIVE header gets
  `twinPaving ... red_asphalt` so coupled-carla lays no red strips on top (they lay as slabs at wrong angles on
  EhvCentre). EhvCentre: 118 BGT paths and 24 biking lanes, 38,500 m2; TUeCampus 49 + 8, 26,300 m2; AmsterdamDam
  11 + 14, 3,100 m2.
  A light concrete edge band (`concrete_band`, 0.12 m, an opsluitband) runs along every edge of the red that is not a
  car lane, cut into the surface meshes beside it the same way: the ground beyond a cycle path was plain grey with no
  edge, so walkers seemed to share the path and a sign on the real verge looked mid-walkway (Pavlo's review of
  twin_eindhoven, 2026-12-12). EhvCentre 145 pieces, 4,800 m2 of meshes; TUeCampus 80, 2,500 m2. In the
  Netherlands the BGT's tiled footways (`wegdeel` `voetpad` with `fysiek_voorkomen` = `open verharding`: tiles and
  bricks) are painted as 30 x 30 cm footway tiles (`tiles`) by default, also where no cycle path runs (Pavlo,
  2026-12-22, once their cut edges were closed); asphalt or concrete footways (`gesloten verharding`) and unpaved ones
  keep the pavement's own paving. The BGT's finer surface (`plus_fysiek_voorkomen`) picks the paving: `gebakken
  klinkers` get the brick streets' `clinker`, `betonstraatstenen` the grey `pavers`, `tegels`, `sierbestrating` and
  footways without a finer value the tiles (Eindhoven records none: all tiles; DelftCentre 57 % of its tiled footway
  area is brick, AmsterdamDam 1 %). EhvCentre: 1,895 BGT footways, 250 tile pieces, the cycle step about 4 -> 16 min.
  `--no-footway-tiles` (also on `twinmodel twin`, passed to the cycle step) leaves them out; other countries have no
  footway tiles. `--no-edge-band` leaves the band out.
  Each pass (red, band, tiles) cuts the meshes the pass before left, so the cuts keep every piece, however small:
  until 2026-12-22 a cut piece under 0.02 m2 was dropped from both sides, and the band's re-cut of the small
  triangles along the red's edge left rows of black slits along every edge band, sawtooth holes along the footway
  tiles and dark cracks across them (floor79's A/B; EhvCentre 498 m2 of holes in the surface, now none). A side of
  a cut below 0.02 m2 and 2 % of its triangle is not cut off: the triangle goes whole to the other side (no needle
  triangles). road_paving.py shares the cut (EhvCentre's clinker streets had 6 m2 of such holes).
- **far ring** (`tools/far_ring.py`): the real landscape around the twin out to the horizon (below).

**TU/e campus landmarks** (TUeCampus, `tools/landmarks.py`), each from measured data plus published descriptions;
what is assumed is said in the code. Atlas: the glass curtain wall with fins (Team V), revolving doors at the top of
its entrance stairs. Neuron (former Rekencentrum / Laplace, renovated by Team V 2021-23): the crown of white
precast concrete elements with pyramid-shaped faces (2.5 m each, a deeper one every 10.1 m module, from the 2024
PDOK aerial photo), glazed fronts below it, the south balcony with pairs of red tube railings per module, and the
raised atrium roof as twelve square pyramids on a diamond lattice with two glazed north faces each (Heinze: twelve
points, 24 triangular glazing units), heights from 3DBAG (AHN5, 2024). Vertigo: the red TU/e letters on its roof.
Eight more buildings have facades described from street photos (`facade_style`: bay, storey, wall material and
colour, windows, frames, optionally another facade for the ground block; Mapillary photos as reference only, not
shipped): Auditorium (board-marked concrete, glazed upper bays), Vertigo (pale green glass on the black Zwarte Doos),
Flux (glass and silver aluminium bands), Helix (sand concrete, narrow slots), Luna (white ribbon grid), Nexus
(silver bands), Gemini-Noord (dark cladding), MetaForum (glass box over a glazed base). The passage under Atlas is
4.20 m high, as its sign says. The rest of the campus keeps the generator's facades by BAG year and use.

**Surface check, 2026-11-29** (`tools/surface_check.py`, exports before -> after the surface-defect fixes; lane defects
within 2 m merged): TUeCampus bars 14 -> 0, walls 26 -> 7, plates 7 -> 0; EhvCentre bars 29 -> 2, walls 73 -> 32,
plates 6 -> 0; AmsterdamDam bars 7 -> 1, walls 71 -> 67, plates 2 -> 0; SalamancaPlaza bars 2 -> 1, walls 6 -> 1,
plates 9 -> 0; ShibuyaCrossing bars 21 -> 10, walls 48 -> 31, plates 3 -> 0; NycMidtown bars 13 -> 5, walls 23 -> 9,
plates 4 -> 0; HelsinkiSenate bars 14 -> 7, walls 26 -> 18, plates 61 -> 5; ZurichHB bars 10 -> 1, walls 31 -> 12,
plates 21 -> 2. What is left has other causes: bridge decks meeting the road with a step (AmsterdamDam), junction
surfaces steeper than 15 % on hills (HelsinkiSenate), grade-separation ramps, lanes whose centre line runs over a
kerb (the OpenDRIVE and the meshes disagree there).

**Ridges, 2026-12-12** (the wheel-track sweep; exports of 2026-12-05, before -> after the gaps step): TUeCampus 20 -> 0
(walls 7 -> 4), EhvCentre 33 -> 2, EhvCity 1,198 -> 0, AmsterdamDam 20 -> 2, SalamancaPlaza 4 -> 1, ShibuyaCrossing
13 -> 0, NycMidtown 7 -> 1, HelsinkiSenate 4 -> 0, ZurichHB 13 -> 0, DelftCentre 15 -> 0. Each was 1-13 cm wide and
14-17 cm high.

It then writes `ATTRIBUTION.md` (every source with its licence; the bake copies it next to the level's `OpenDrive/` and `TM/`
folders), and with `--bake` bakes the level with `ue/bake_city.py` as the city twins are baked: `bake_level.py` in
one CARLA 1.0 editor per block of `--bake-chunk-tiles` x `--bake-chunk-tiles` tiles of 250 m (default 3), each under the
memory watchdog (`--max-rss-gb`, `--min-avail-gb`, `--min-start-gb`; a block over it is split and baked again), then a
finish editor (OpenDRIVE, credits, Traffic Manager cache, the far ring) and the two navigation builders one at a time
(`--no-nav-build` leaves them to the twin's own `nav` step). One editor for a whole 1 km twin was killed at 26 GB on
Delft's historic centre (4,510 3DBAG buildings, 1,401 meshes; 2026-12-12), and the watchdog stops the bake before it
can crowd out other work on the machine. Each
step prints one plain line (`[twin] done buildings: 1,221 buildings from catastro, ...`); the logs go to
`<out>/twin.log` and the numbers to `<out>/twin.json`. Steps done before are skipped (`--force` redoes them). The
bake needs a CARLA 1.0 (ue58-dev) source build with the editor; without `--bake` the twin stops at the manifest,
which can be baked later on a machine that has one. Paths can also come from `TWINMODEL_CARLA_ROOT`,
`TWINMODEL_UE_ENGINE`, `TWINMODEL_CARLA_PYTHON` or `~/.config/twinmodel/toolchain.json`.

| Country | Aerial photo (ground, roofs) | Terrain | Buildings |
| --- | --- | --- | --- |
| NL | PDOK Luchtfoto 8 cm (CC BY 4.0) | AHN 0.5 m (CC0) | 3DBAG LoD 2.2 (CC BY 4.0) |
| ES | ICGC 25 cm in Catalonia, else IGN PNOA 25 cm (CC BY 4.0) | ICGC 2 m, IGN MDT05 (CC BY 4.0) | Catastro INSPIRE buildings: floors per part, year, use (CC BY 4.0; not the Basque Country, Navarre) |
| FR | IGN BD ORTHO 20 cm (Etalab 2.0) | IGN RGE ALTI 1 m (Etalab 2.0) | IGN BD TOPO: ground, eaves and ridge heights, floors, year, use (Etalab 2.0) |
| BE | Digitaal Vlaanderen orthophoto 25 cm, Flanders only (Modellicentie Gratis Hergebruik) | global | Overture |
| CH | swisstopo SWISSIMAGE 10 cm | swisstopo swissALTI3D 0.5 m | Overture |
| US | NYS orthos 15 cm in New York State, else USDA NAIP 60 cm (public domain) | USGS 3DEP 1 m (public domain) | NYC 3D model in NYC, else Overture |
| FI | City of Helsinki 5 cm in Helsinki, else the National Land Survey (MML) 0.5 m through the keyless kartat.kapsi.fi mirror (CC BY 4.0; MML's own service needs a key) | global; HelsinkiSenate: City of Helsinki 1 m terrain model (below) | Overture |
| JP | GSI seamless photo (GSI terms, CC BY 4.0 compatible) | GSI DEM 5 m | PLATEAU LoD 2 with its own photo textures (listed wards), else Overture |
| elsewhere | none: CARLA's ground materials, plain roofs | AWS Terrain Tiles, Copernicus GLO-30 | Overture Maps (ODbL / CDLA Permissive 2.0), else OSM |

A twin can bring its own terrain file: `--dem-geotiff FILE` (a GeoTIFF in any CRS) goes before the country's chain.
Where the file does not cover the grid, the chain fills in, shifted by its median difference to the file near the
file's edge and blended in over 200 m, so the two meet without a step. The credit line of `SOURCE.txt` beside the
file goes into the build report and the twin's ATTRIBUTION. HelsinkiSenate uses the City of Helsinki's terrain model
2021, 1 m (WCS coverage `avoindata:Korkeusmalli_2021_1m`, N2000 heights). Credit: (c) City of Helsinki, City Survey
Services, CC BY 4.0. The global tiles there stand about 24 m above it at the streets and still carry buildings and
trees.

There is no openly licensed global aerial photo at street scale (ESRI, Google and Bing imagery may not be used;
Sentinel-2's 10 m pixels are too coarse for a street), so outside these countries the ground keeps CARLA's
materials. Overture is read from its GeoParquet release on S3 with DuckDB (`pip install duckdb`, no key); where it
fails the twin's own OSM footprints are used. Footprint models (Catastro, BD TOPO, Overture, OSM) become prisms
with gabled, hipped, pyramidal or skillion roofs where the source gives a roof shape (or BD TOPO a ridge above the
eaves); small homes without one get a pitched roof by the region's habit. Facade styles follow the region:
Dutch and north European brick, southern sandstone (before 1940) and warm render, central and northern European
plaster (Switzerland, Austria, Finland, the Baltics, Czechia, Slovakia, Hungary, Slovenia, Poland), US pre-war stone,
Japanese tile, balcony, panel and concrete facades (below).

**Old towns.** In the southern and central regions a building in an old town gets a historic facade: in OSM a
historic area around it (a `heritage=*` area, `historic=district`, a cultural protected area with
`protect_class=22`), or the building itself tagged `heritage`, `historic`, a historic `building:architecture` or a
`start_date` before 1900, or a register year before 1900 (the Catastro's is often the last refit, so the area
decides). Where OSM maps no such area, the old buildings themselves mark it: six or more within 40 m of each other
make an old core. Southern old towns get ashlar in the local stone with moulded window surrounds, a cornice at
every floor and floor-length balcony doors with wrought-iron balconies (`stone_balcony`: Salamanca's golden
Villamayor stone; public buildings and offices plain ashlar); central ones pale stucco in ochre, yellow, white,
grey, salmon or green with white surrounds and cornices (`stucco_old`). Buildings over 30 m to the eaves keep their
own style; churches and cathedrals get the stone or stucco whatever their height. Arcades come from OSM's
`building:part` heights (`tools/osm_detail.py`). An export copied away from its build can be restyled with
`tools/real_buildings.py`: its country, aerial photo and terrain come again from the export itself (the buildings it
had keep their base heights), and the OSM-detail and paving steps are redone afterwards.

**Dutch facades by era and street.** In the Netherlands the BAG construction year picks the era's facade
(`twinmodel/export/facades.py`): pre-war orange-red or dark brown-grey brick with string courses (also for pre-war
shops, cafes and offices), wederopbouw 1940-64 (buff brick, wide white steel windows, concrete floor edges), 1965-79
dark brown brick or, for most flats of four storeys and more, concrete panels, 1980-94 red-brown brick, from 1995
light, anthracite, red or grey brick with tall windows or render; offices 1985-99 below 25 m in brick with ribbon
windows. `real_buildings.py` asks OSM (Overpass, cached in `<build>/osm_street/`, `--no-street-osm` to skip) for the
ground-floor shops, cafes, restaurants and banks at the facades (`twinmodel/ingest/street_osm.py`): a building gets a
shopfront ground floor when it has a shop unit or a mapped shop or cafe at its walls, and only on the walls nearest
them; assembly units alone (lecture halls) no longer make shopfronts. A mapped `building:material` picks the wall
and `building:colour` the nearest colour. Eindhoven centre: 605 of 707 OSM shops and cafes matched, shopfront walls
4,030 -> 1,113 (the shop streets instead of every street wall of a shop building), 423 shop buildings (was 474);
TU/e campus: 7 shop buildings (was 17: lecture halls and the auditorium). Roofs keep the aerial photo.

**Window geometry and interiors** (`--window-geometry`, `--interiors`; `twinmodel/export/windows.py`,
`ue/bake_windows.py`): the windows the facade textures paint become geometry on the same grid (`wall_uv`'s bays and
storeys, each style's window fractions, the shopfront door bay): rectangular holes cut in the walls, the walls drawn
without painted windows (`facadenw_*` textures), and one window module per style (reveal at the style's depth:
22 cm pre-war brick, 10-16 cm later; frame with mullions and transom; sill; glass) placed as instanced Nanite meshes
(one hierarchical instanced component per part and material on a host actor per tile, complex-as-simple collision
so lidar hits the glass). Provenance: windows `inferred` (style rules), interiors `generated`. With `--interiors`
the glass shows a room by the building's use on CARLA's fake-interior materials (`M_FakeInterior`: home, office,
shop); each glass instance carries custom data (night rank, warm/cool, brightness) for night lighting. `--dry-run`
counts without writing: TU/e campus 26,127 windows (64,067 module part instances placed), Eindhoven
centre 76,674 windows (239,325 instances). Without the flags nothing changes. The bake leaves them out with
`--no-windows`.

**Left-hand traffic.** The lane graph is right-hand by construction, so in a left-hand country (`jp_urban`, or any
profile in a country of `regions.LEFT_HAND`) it is built in the mirror image of the place (OSM mirrored about the
frame's central meridian, which the transverse Mercator frame keeps exact, with left and right swapped in side and
turn tags) and mirrored back with its lane ids negated (`twinmodel/lefthand.py`); every road carries
`rule="LHT"`, which CARLA 1.0 reads. On the Shibuya twin CARLA 1.0's map has oncoming traffic on the driver's
right at all 3,288 innermost lanes checked, none on the left. `jp_urban` also draws zebras along OSM's crossing
ways inside junctions (`CrossingRules.from_ways`): the scramble's legs and diagonal.

**Crossing paint as mapped.** A crossing is painted as its OSM node says (`export.ue.crossing_pattern`):
`crossing:markings` zebra or ladder gets zebra bars, `dots` two rows of 0.5 m blocks along its edges (a Dutch
"blokmarkering", as on many cycle and signalised crossings), `dashes` two rows of narrower dashes, `lines` two solid
lines, `no`/`surface` and `crossing=unmarked` no paint. Untagged crossings follow the profile
(`CrossingRules.signal_markings` / `untagged_markings`, zebra unless set): `nl_urban` paints a signalised crossing with
dashes, since a Dutch zebra gives pedestrians priority. The manifest's `stats.crossing_paint` counts each pattern.
Measured on the rb61 models (2026-12-12): EhvCentre 139 crossings, 38 zebra, 48 dashes, 27 dots, 26 none (white paint
1,834 -> 695 m2); TUeCampus 76: 18 / 31 / 24 / 3; AmsterdamDam 101: 78 zebra; Zurich 252: 149 zebra, 103 none.

**Crossings as wide as on the photo.** OSM rarely tags `crossing:width`, so a crossing used to be the profile's
`crossing.width` (4 m in Japan). `bake-export` now measures each one on the build's own aerial photo
(`twinmodel.crossingwidth`): the brightness of the walking line across offsets along the road, the band where it stays
above halfway between the asphalt and the paint. The crossing is re-cut to that width over its own length, clipped to
the road surface; crossings covered by another are dropped; unclear profiles keep their width (`--crossing-widths off`:
the profile's widths). Tags `width_m`, `width_source=ortho`. ShibuyaCrossing (2026-12-12): 196 of 355 crossings
measured, 26 duplicates dropped; the scramble's diagonal 4 -> 10 m, north leg 4 -> 9.75 m, west, east and south legs
4 -> 6-7 m (GSI seamless photo, 0.25 m resampled).

**PLATEAU's photo textures.** Where a PLATEAU city model has LoD 2 appearances (Shibuya 2023: 98 % of the
surfaces), the textures are taken from the CityGML (`citygml.textures`, the images fetched from the zip by range
requests) and packed into one 4096 px atlas per 250 m tile (`realbuildings.pack_atlas`), so the buildings carry
their own photographed facades instead of a synthetic style (opt-in, `real_buildings.py --source-textures`: see
below). They come from oblique aerial photos: right in colour and layout, soft at street level. Measured on the
Shibuya export (2026-11-28): the source photos have 15 cm per pixel on the walls (median; 12-19 cm), the atlases
keep 60-90 % of that, so a wall shows about 19 cm per texel, against 0.5-0.8 cm for the synthetic styles: a storey
is 15 texels high, with the street's shadows and the sky's reflection baked in. So since 2026-11-28 a wall keeps its
photo only above the storey line nearest 8 m over the building's ground (`--photo-walls-above`, 0 for the photo on
the whole wall); the storeys below get the building's facade style (with its shop floor), in the variant nearest
the median colour of the building's wall photos, and buildings less than 4 m taller than that line get the style
on every wall. The roofs keep the photos. Shibuya: 9,439 walls styled below their photo, 4,900 styled whole,
890 buildings with a shop floor (4,232 walls; OSM's 1,035 mapped shops and cafes). The photos still show the
real shop signs and billboards of 2023 above that line (adidas, Starbucks, TSUTAYA among them), and a public twin
and its videos must not carry real brands (no brand imagery, also not from openly licensed photos). So since
2026-11-28 (later the same day) the city model's photo textures are **off by default**: every wall gets its style
(the band logic above applies with `--source-textures`, for private use), the roofs the aerial photo like every
other twin.

**Facade detail and Japanese styles (2026-11-28).** Every style's windows got detail: a frame with a shadow line
and a bevel, the glass recessed behind it (the frame's shadow along its top and left edges, darker ambient
occlusion), a brightness, colour and roughness of its own per pane, and behind the glass blinds, curtains, a lit
ceiling or a dark room; sills cast a drip shadow, floor bands a shadow line. Glass is neutral grey-green (it was
blue-grey, (52, 62, 72); the Shibuya renders' B/G was 1.20 against 0.98 in the photos), curtain walls
(`office_glass`) have spandrel glass over each floor slab and transoms. Shop floors are drawn at 2048 px (twice
the other styles), since they are seen from a few metres. Japan (`region` "jp", the PLATEAU usage code and height)
has its own styles instead of the render it had:

| Style | Wall | Japanese buildings that get it |
|---|---|---|
| `jp_tile` | ceramic tile cladding (95 x 45 mm tiles, 5 mm joints) in beige, brown, off-white, grey; per cell one wide sliding window, two windows, or a window and a small grilled one; outdoor air-conditioner units under a third of the windows, drainpipes | 20-40 % of each kind (offices, apartment blocks, low homes) |
| `jp_house` | ceramic siding boards (455 mm panels, lap lines) in white, beige, grey, brown, slate; small aluminium windows, frosted and grilled ones, floor-length sliding doors, storm-shutter boxes, outdoor units, drainpipes | half the homes under 11 m (`render_modern` before round 73) |
| `jp_mansion` | tiles behind a balcony on every bay: solid or frosted parapet, or aluminium bar railings with outdoor units on the balcony floor behind them; aluminium rail, slab edge, the recess in the shade of the slab above, a partition board between balconies, floor-length sliding doors | 60 % of homes and mixed blocks of 11 m and more |
| `jp_office` | aluminium spandrel panels between ribbon windows, aluminium fins over every mullion | 30-40 % of offices, hotels and shops |
| `jp_concrete` | exposed concrete: formwork joints, form-tie holes; punched windows of three layouts, grilled ones, outdoor units | 10-20 % of each |
| `jp_curtain` | curtain wall on a 1.8 m module: a mullion per module, fins over the mullions, spandrel glass over each slab, a wide spread of pane brightness | half the offices over 31 m (Japan's old height limit; `office_glass` before round 73) |
| `shopfront_jp` | glazed shop fronts under a tall signboard band, one coloured panel per bay; lit shops with shelves of goods in plain colours, closed roll shutters, awnings, plain posters (no lettering); six wall colours | the shop floor of a building with shops |
| `blank_concrete` | party walls and sheds: ALC panel cladding (0.625 m panels, sealed joints, rain streaks below them), drainpipes, outdoor units on brackets | the side walls of every Japanese style |

The signboard panels carry no lettering, logos or brands: the shop signs and screens with text are props placed
by coupled-carla (`streetprops`), invented, never copied from photos.

**Street-scale detail for dense Japanese blocks (realism round 73, 2026-12-08).** In the round-72 renders
Shibuya's buildings had a quarter of the photos' edge detail (edge density on building pixels 0.039 against 0.170;
the Dutch twins about half). The Japanese styles above now carry what a Tokyo street shows at a few metres to a few
tens of metres: window layouts that change from cell to cell (stable per cell, so the night mask's lit windows
agree), frosted and grilled small windows, outdoor air-conditioner units, drainpipes, bar railings and balcony
recesses, fins, shop interiors, shutters and awnings, and ALC side walls. The detail is drawn by
`twinmodel/export/facades.py` with numpy like the rest (Style fields `layouts`, `ac`, `pipe`, `railings`, `fins`,
`alc`, `siding`, `shutter_box`, `shop_detail`; all off by default, so every other style's textures are byte for byte
as before: checked on all 80 style variants). The rules are by region and use, not by place: any building of
region "jp" gets them. `facades.REGION_STYLES` gives a region its own look of a generic style with the same bay and
storey: in Japan `office_glass` is drawn as `jp_curtain` and `render_modern` as `jp_house`. Neighbours vary: in the
regions of `NEIGHBOUR_VARIETY_REGIONS` (Japan, where blocks are rebuilt plot by plot) a building takes a colour
variant, and with it a window layout and shop front, that no neighbour within 2 m of the same style has
(`pick_variant`), unless a mapped or photographed wall colour decides; Dutch terraces built in one go keep their
shared look. Measured on the textures (the gap analysis's edge measure on a facade tiled and scaled to 64 px a bay,
before -> after): `jp_mansion` 0.12 -> 0.19, `jp_tile` 0.11 -> 0.14, `jp_office` 0.10 -> 0.14, `shopfront_jp`
0.10 -> 0.19, `jp_concrete` 0.11 -> 0.12, curtain walls 0.14 -> 0.27, side walls 0 -> 0.03. Window geometry (`--window-geometry`) still
cuts each style's main window only.

Baked levels get the detail without a rebake: `ue/twin_facade_detail.py` redraws a region's facade textures under
the level's own asset names (`T_<Name>_facade_<style>_<v>_{d,n,orm,w}`, office_glass and render_modern in the
region's look) and imports them over the level's textures in an editor commandlet; the material instances keep
pointing at them. Undo: the same step with the PNGs of the export the level was baked from (`--from-export`), or
the backup of the level's Textures folder. Only which building has which colour variant differs from a fresh bake.

**What is real and what is generated on a building.** Real (from the open data): the footprint, height, roof
shape and storeys (3DBAG, PLATEAU, NYC 3D, Catastro, BD TOPO, Overture, OSM), the use and construction year
(BAG, PLUTO, PLATEAU usage, Catastro), a mapped wall material or colour (OSM), the roof photo (the national aerial
photo) and, where a city model has them, the facade photos above the street storeys (PLATEAU). Inferred: the facade
style from those attributes (region, era, use, height) and the shop floor from OSM's mapped shops. Generated: every
synthetic facade texture (wall, windows, blinds, curtains, balconies, signboard colours), drawn by
`twinmodel/export/facades.py` with numpy; nothing is copied from street photos, which serve only as reference for
the styles' proportions and colours.

**Tested (2026-11-15, lin5080, the CARLA 1.0 editor headless with `-nullrhi`):**

| Twin | Data | Roads | Buildings | Python stages | Bake | Content |
| --- | --- | --- | --- | --- | --- | --- |
| `SalamancaPlaza`, 1 km around Plaza Mayor, Salamanca | PNOA 25 cm, MDT05 (781-815 m), Catastro | 568 | 1,221 (5,615 parts, 1,215 with a year), 36 photo ground tiles | 9 min | 4.8 min, peak 7.8 GB; navigation 50 s | 90 MB, 568 actors, 82 textured materials |
| `ShibuyaCrossing`, 0.9 km around the scramble, Tokyo (left-hand) | GSI photo, GSI DEM 5 m (9-36 m), PLATEAU LoD 2 with photo textures | 1,399 | 1,648 (54,501 photo-textured surfaces, 18 atlases), 16 photo ground tiles | 38 min, 5 with the downloads cached | 3.0 min, peak 7.5 GB; navigation 55 s | 117 MB, 354 actors, 54 textured materials |

Both levels load in a CARLA 1.0 server (371 and 400 spawn points, 20 of 20 navigation-mesh queries answered) and
drive with SUMO traffic through Coupled CARLA: 60 s headless trials at RTF 1.16 (Salamanca) and 1.18 (Shibuya), no
collisions. The Shibuya driver (the autopilot) drove the left-hand lanes with oncoming traffic on its right for the
first 34 s, then left the lanes on the multi-level roads by the station (ramps at 32-39 m) and circled on a paved
area outside the OpenDRIVE: Shibuya's stacked roads and plazas need a look. Their looks still need a rendering
server. Coupled CARLA's map maker ran the whole chain for a third place
(`--twin`, Grote Markt in Leuven, 0.5 km, without the bake): the Flemish photo and 849 Overture buildings.

#### Roads clear of buildings

Open building models are solids down to the ground, so where a street really runs under a building (a bus
terminal, a station hall, a viaduct) or a footprint overlaps the carriageway, the baked walls stand on the lanes
and traffic drives through them. `tools/real_buildings.py` therefore ends with the clearance cut
(`twinmodel/export/clearance.py`), and `twinmodel twin` checks it in its own step (`tools/road_clearance.py`):

* the corridor is the export's drivable, parking and crossing meshes plus the OpenDRIVE's driving, parking and
  bike lanes (read with CARLA's parser), and a band of 0.6 m either side of each sidewalk lane's centre line;
* inside it, building geometry from 0.3 m below the road to 4.6 m above it (the street's OSM `maxheight` + 0.2 m
  where tagged, at least 3 m; 2.5 m along the sidewalks) is removed and closed like a real passage: a ceiling at
  the clearance and walls where the corridor runs through the footprint, in the building's own wall material
  without windows (`plain_<style>_<variant>` textures); cut faces keep their texture coordinates, so PLATEAU photo
  atlases and facade bays stay in place;
* a footprint only grazing the carriageway (less than 1.8 m inside it, not split by it) and a building too low to
  pass under are trimmed back to the kerb over their whole height; overlaps under 0.3 m (a facade on the kerb
  line) are left alone; a cut around an elevated road keeps the structure under its deck;
* the uncut meshes stay in `ue/meshes/uncut/` and every run starts from them; `<Name>.buildings.json` holds the
  solid footprints minus the passages (CARLA x, y) for the simulation's own checks;
* the check counts CARLA's 1 m driving-lane and sidewalk-lane samples with a building wall across the lane or a
  building surface less than 4.0 m (2.2 m) above it, writes every one with lat/lon to `clearance.json` and
  `twin.json`, and stops the twin before the bake when any is left (`--clearance-max-road/-walk`); samples under a
  building roof without a wall are counted apart, for information.

Blocked lane samples before and after (driving / sidewalk; wall crossings as the earlier stand-alone checker
counted them):

| Twin | Before | After | Passages / trims |
| --- | --- | --- | --- |
| ShibuyaCrossing (PLATEAU) | 541 / 589 | 0 / 0 | 475 / 49 |
| EhvCentre (3DBAG) | 727 / 488 | 0 / 0 | 366 / 235 |
| SalamancaPlaza (Catastro) | 149 / 192 | 0 / 2 | 162 / 62 |
| TUeCampus (3DBAG) | 96 / 44 | 0 / 0 | 33 / 73 |
| NycMidtown (NYC 3D) | 93 / 16 | 0 / 0 | 23 / 27 |
| ZurichHB (Overture) | 67 / 67 | 0 / 0 | 90 / 53 |
| HelsinkiSenate (Overture) | 22 / 63 | 0 / 1 | 46 / 23 |
| AmsterdamDam (3DBAG) | 17 / 477 | 0 / 0 | 434 / 177 |

All eight levels were rebaked with the cut on lin5080 (2026-11-16; bakes 2-5 min, peak 9-21 GB with the navigation
builders), load in a CARLA 1.0 server (371-400 spawn points, 20 of 20 navigation queries answered) and ran a 60 s
co-simulated trial each (RTF 0.74-0.95, no collisions). Two sidewalk samples in Salamanca and one in Helsinki are
still blocked (a wall where a sidewalk lane leaves a trimmed building; at a steep stair).

#### The landscape to the horizon (far ring)

A twin is a kilometre or so of city; beyond its last tile an aerial or long view used to end in a black ground plane
(the cloud bases near the horizon then read as mountains). `tools/far_ring.py` builds the real landscape around it,
and `twinmodel twin` runs it for every new twin (step `farring`; `--skip farring` leaves it out). With `--bake` the
ring goes into the level in the finish editor of `ue/bake_city.py`, after the blocks of the twin itself:

```sh
python tools/far_ring.py build/ehv_centre/ue                           # -> ue/far_ring/, named in the manifest
python tools/far_ring.py ~/campus-work/v7/ehv_centre/ue --out ~/farring/ehv_centre --no-record   # export untouched
```

- **ground**: one watertight mesh from 5 m inside the twin's edge to 150 km:
  columns every 20 m along the twin's perimeter (at most 600), rows out along rays from its centre with a step that grows with the
  distance (cells stay about square; no T-junctions, no cracks; about 0.15 M triangles). Heights from the national
  terrain model where it can be asked for coarse (AHN through PDOK's WCS, GSI's DEM tiles), else the AWS Terrain
  Tiles; holes (buildings, water, the land past a border) filled from the next coarser layer; the Earth's curvature
  (with refraction) taken off, 27 m at 20 km. At the seam the ring lies 0.5 m under the twin's lowest ground vertex,
  the correction fading out over 300 m: no gap, no black band, no z-fighting.
- **aerial photo**: the twin's own national providers (`twinmodel/regions.py`) at about 1 m/px to 2.5 km beyond the
  twin (at most nine 4096 px tiles; a city-sized twin gets a coarser photo), 5 m/px to 20 km (one 8192 px texture)
  and 30 m/px to 60 km; pixel by pixel in plan order, then the **Sentinel-2 cloudless 2016** mosaic by EOX (CC BY 4.0;
  the later years are non-commercial and never used) for what is left, its colours matched to the national photo.
  Only large blank areas count as no data (a white roof stays). No Google, Bing or ESRI imagery.
- **buildings**: LoD1 prisms to 3 km beyond the twin, merged per photo tile: the Netherlands from the 3DBAG WFS
  (LoD 1.2 footprint, 70th-percentile roof height), elsewhere Overture Maps, else OSM through Overpass (height or
  levels, else a guess by area and region); small footprints become their rotated rectangle, the rest simplified to
  1 m. Roofs carry the aerial photo of their tile (the tile's own material), walls three window-grid facade
  textures in the twin's own facade colours. Nothing that touches the twin's ground is drawn twice.
- **water** (`--water`, on for a twin's export): surfaces with the twin's own water material from its edge to 20 km, at
  the twin's water level there; mapped water (BGT, OSM, or a coupled-carla port tile with `--water-tile`) to 2.5 km and
  ESA WorldCover's beyond, the ring's ground lowered to a bed under them. Before, a sea or river past the twin's edge
  was the flat photo, with a straight seam.
- **trees**: ESA WorldCover 2021 (10 m, CC BY 4.0) tree cover as a 2.5-D canopy to 3 km (as far as the buildings:
  beyond them nothing tells a wood from a leafy street of houses). Woods within 1.2 km of the twin are single trees (at
  most 30,000, the nearest; `--trees-near`, `--max-trees`): the bake places CARLA's own tree meshes as instances, green,
  autumn and bare in the same spots, of which only the green ones show. A client shows another season by switching the
  `FRTREES_<look>_<group>_*` environment objects (label Other), one per group of trees; coupled-carla does it by the
  trial's date. Farther out: a raised heightfield over the forest cells (10 m near,
  20 m beyond the near photo) with round crowns, whose edges drop within one node (2026-11-29: edges sloping
  over a whole cell read as hills from a drone) to just under the ground, about 15 m high
  with a smooth variation, textured from the aerial photo (crowns from above, tree lines on
  the horizon). Cells more than 12 % under building footprints get none (2026-11-29: land cover calls a leafy street
  of houses "tree cover", and the smooth canopy laid the photo's roofs over what read as low hills west of
  Eindhoven from a drone at 60 m).
- **haze and horizon**: the ground runs on to 150 km (past the horizon of a camera 1.5 km up; the apron photo ends at
  60 km, its edge colours beyond) and bends with Unreal's own planet (6,360 km), so it ends exactly where the sky
  meets the planet. `far_ring.json` sets the level sky's height fog to take the sky's full light (Town10's 0.14,
  copied into every twin, made distant fog near-black: a thick dark band along the horizon from 400 m), a thin
  second fog layer (0.002) for the haze over the land, and the aerial perspective at its physical scale (scaled up,
  its look-up table stops at 96 km / scale and the land beyond it showed darker). The runtime weather touches none
  of these. Checked from 400 m on win5090 (2026-11-28): the land fades into a soft grey-blue horizon. From a drone
  at 60 m a dark blue strip was still there (twin_drones, 2026-11-29): the height fog itself where it is opaque, lit
  by the sky's ambient light alone, was bluer and darker than the sky just above the horizon. The fog now takes
  `FOG_SKY_COLOUR` (1.43, 1.32, 1.24) of that light and the second layer is thinner (0.0012). The strip stayed:
  the height fog is a flat layer, and on the sky below the horizontal it never ends and turns opaque, so from 400 m
  the band between the horizontal and the planet's horizon (0.65 degrees) was the fog's own colour (a still with
  `r.Fog 0` showed the sky meeting the land). The bake now sets the fog's cutoff 10 km past the ring's ground: the
  ring keeps its fog, the sky gets none.
- **performance**: about 30 Nanite meshes and 9 materials, no collision, no distance fields, kept out of Lumen's
  dynamic lighting, shadows only from the buildings and canopy of the near tiles, always loaded (World Partition never streams the landscape out); about 100 MB of textures on the
  GPU (BC1 with mips). `ATTRIBUTION_far_ring.md` lists every source; the bake appends it to the level's
  `ATTRIBUTION.md`.

Rings built 2026-11-28 on mini (exports untouched; triangles in millions; seconds with the data downloads):

| Level | Terrain | Photo | Buildings | Buildings to 3 km | Canopy cells | Triangles | s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TUeCampus, TUeCampusWin | AHN, Terrarium | PDOK, Sentinel-2 | 3DBAG WFS | 117,176 | 110,753 | 1.71 | 620 |
| EhvCentre | AHN, Terrarium | PDOK, Sentinel-2 (Belgium) | 3DBAG WFS | 106,948 | 121,935 | 1.67 | 162 |
| EhvCity (9.1 x 7.9 km) | AHN, Terrarium | PDOK (1.3 m/px near), Sentinel-2 | 3DBAG WFS | 89,376 | 330,684 | 1.97 | 938 |
| AmsterdamDam | AHN, Terrarium | PDOK, Sentinel-2 | 3DBAG WFS | 80,416 | 56,308 | 1.22 | 239 |
| NycMidtown | Terrarium | NYS orthos, Sentinel-2 (New Jersey: NAIP timed out) | Overture | 39,644 | 27,063 | 0.82 | 887 |
| HelsinkiSenate | Terrarium | Helsinki, MML, Sentinel-2 | Overture | 8,617 | 59,779 | 0.42 | 343 |
| SalamancaPlaza | Terrarium | PNOA, Sentinel-2 | Overture | 17,333 | 20,050 | 0.43 | 460 |
| ShibuyaCrossing | GSI DEM, Terrarium | GSI photo, Sentinel-2 | Overture | 135,068 | 23,365 | 1.71 | 597 |
| ZurichHB | Terrarium | SWISSIMAGE, Sentinel-2 | Overture | 31,690 | 124,297 | 0.87 | 474 |
| coupled-carla `maps/lyon` | Terrarium | BD ORTHO, Sentinel-2 | Overture | 54,472 | 98,438 | 1.28 | 494 |

EhvCentre with its ring (lin5080, `-nullrhi` server, 2026-11-28): bake 138 s; 31 actors, 9 materials, about
100 MB of BC1 textures; `load_world` 17.8 s (19.7 s before) and 6.8 s warm (11.1 s); server memory after the load
+0.4 GB (13.0 -> 13.5 GB), warm +0.6 GB. Rendered on win5090 (RTX 5090, editor `-game`, 1920x1080, 14 drone views
from 40 to 400 m, ring shown / hidden in the same session): median frame time 75.9 / 74.1 ms (first ring), 82.3 /
81.6 ms (no far shadows, no fog layer) and 68.3 / 67.9 ms with the whole twin loaded: the ring costs about 1 %.
The README drone clip (`twin_drones`) rendered at the same speed as without the ring once the ring's materials
were compiled (simulated 20-30 s in 106 s against 93 s before; the first run, compiling them, hit its time limit).

**The black ground plane was mostly the twin itself.** World Partition streams a level's cells only a few hundred
metres around the vehicles, walkers and the spectator, so a drone above the twin saw it end there in a dark empty
plane, and the ring only beyond the twin's edge. `bake_far_ring.py` therefore keeps a twin of up to 3 km loaded
whole (`--whole-twin auto|on|off`; EhvCentre: 2,179 actors); a city-sized twin (EhvCity) keeps streaming with its
HLODs. With both, the views from 60 to 400 m show the city, then the ring's buildings, fields and woods, out to the
horizon, with no visible seam.

`ue/bake_far_ring.py` puts a ring into a level that is already baked (`--far-ring <dir>/far_ring.json --name
<Twin>`; a re-run replaces it), and `bake_level.py` places the one its manifest names (`--far-ring none`: no ring).
A generated OpenDRIVE map (coupled-carla's map maker) gets its ring with `--georef/--offset` (the map's frame),
`--inner`, `--seam-points` (its scenery ground tiles) and `--z-offset` (minus its terrain base); `bake_far_ring.py
--assets-only` imports it under `/Game/Carla/Static/<Semantic>/FarRing/<Map>/` for coupled-carla to spawn at run
time. `tools/far_ring_stills.py` renders drone-height stills of a level with and without its ring and records the
frame time and GPU memory.

### 3. Bake the Unreal level

Run inside the CARLA editor as a commandlet.

```sh
UnrealEditor-Cmd <CarlaUnreal.uproject> -run=pythonscript \
    -script="<repo>/TwinModel/ue/bake_level.py --manifest <abs>/build/mycity/ue/manifest.json --name MyCity" \
    -unattended -nosplash -nullrhi
```

This imports the meshes with Nanite and complex-as-simple collision, places one actor per asset in a World Partition level, copies the OpenDRIVE next to the map, cooks the Traffic Manager cache, builds the pedestrian navigation, and writes `bake_report.json`.

| option | effect |
| --- | --- |
| `--buildings procedural` | use the modular facade generator instead of the manifest's extruded slabs |
| `--map-root`, `--mesh-root` | destination package paths, for baking into a content pack mount |
| `--skip-import` | reuse meshes already imported |
| `--no-navmesh` | skip the nav bounds volume, the RecastNavMesh and both World Partition navigation builders |
| `--no-nav-build` | place the nav bounds volume and the RecastNavMesh but skip the two builders (each a second editor); run them afterwards with `-run=WorldPartitionBuilderCommandlet -Builder=CarlaCrosswalkNavBuilder` and `-Builder=WorldPartitionNavigationDataBuilder` on the level when memory is short |
| `--no-tm-cache` | skip the Traffic Manager cache |
| `--python-bin` | interpreter holding the CARLA wheel, when the editor's own Python does not |
| `--no-nanite` | import without Nanite |
| `--far-ring` | `far_ring.json` to place (default `auto`: the one the manifest names; `none`: no landscape ring) |

The level is then loadable in the editor and in a CARLA server.

---

## Shipping the map

Two routes, both verified.

**Cook it into a CARLA package.** Add the map to the cook scope and build the package:

```sh
cmake -S . -B Build/Release -DCARLA_MAPS_TO_COOK=/Game/Carla/Maps/Twins/MyCity/MyCity
cmake --build Build/Release --target package
```

**Ship it as a content pack**, with no repackaging of CARLA:

```sh
carla-pack init MyCityPack
carla-pack add MyCityPack --map /Game/Carla/Maps/Twins/MyCity/MyCity
carla-pack build MyCityPack --base <release-metadata.tar.gz>
carla-pack install MyCityPack-1.0.0-<release>.tar.gz --server /opt/carla/Linux
```

The pack carries the map's OpenDRIVE and Traffic Manager data as sidecar files, so a packaged server picks them up when it mounts the pack.

---

## Project CLI and web editor

For durable map projects with vegetation and street furniture authoring, and build/apply controls:

```sh
python -m twinmodel project --help
python -m twinmodel project edit projects/eixample --port 8791
```

See [project CLI usage](TwinModel/docs/PROJECT_CLI.md) and the [project workflow design](TwinModel/docs/PROJECT_CLI_DESIGN.md).
Unreal apply needs a compatible CARLA UE 5.8 checkout with the native vegetation and furniture tools.
Opening the web editor does not reload or replace the running CARLA map.

---

## Other commands

| command | purpose |
| --- | --- |
| `twinmodel validate <twin_dir> <xodr>` | re-run the OpenDRIVE validation on an existing build |
| `twinmodel compare` | OSM tiles, orthophoto, mesh top view and difference rasters |

---

# Unreal editor plugin

The repository also ships a Digital Twins editor plugin, which generates a map from inside Unreal rather than from the command line.
The rest of this file documents building and using it.

---

# Build Instructions for CARLA Digital Twins Plugin (UE 5)

## Prerequisites

- **Unreal Engine 5 installed**
- **Git installed**
- **Operating System**: Linux or Windows
- **Enable Python Editor Script Plugin**  
  To enable:
  1. Open **Unreal Engine 5**.
  2. Go to **Edit** > **Plugins**.
  3. In the **Scripting** section, find **"Python Editor Script Plugin"**.
  4. Check the box to **enable** it.
  5. Restart the editor when prompted.

---

## Common Setup Steps (Linux & Windows)

1. Create a new Unreal Engine 5 project. It **must** be a blank C++ project. We recommend removing starter content.
2. Close the Unreal Editor.
3. Open your project directory in your file explorer.
4. Inside the project root, create a folder named `Plugins` if it doesn't already exist.
5. Open a terminal (Linux) or CMD/PowerShell (Windows), navigate to the `Plugins` folder, and clone the Digital Twins plugin:

   ```bash
   git clone -b ue5-digitaltwins https://github.com/carla-simulator/carla-digitaltwins.git
   ```

6. Navigate into the cloned folder:

   ```bash
   cd carla-digitaltwins
   ```

7. Run the setup script:

   - **On Linux:**
     ```bash
     ./Setup.sh
     ```
   - **On Windows (on an X64 Native Tools Command Prompt for VS 2022):**
     ```cmd
     Setup.bat
     ```

---

## Linux Build Instructions

1. From the project root directory, run:

   ```bash
   make <ProjectName>Editor
   ```

   > Replace `<ProjectName>` with the actual name of your Unreal project.

2. Once compiled, double click on ProjectName.uproject

### Mitsuba support

We provide a road mesh optimization pipeline using [Mitsuba](https://mitsuba.readthedocs.io/en/stable/), an inverse rendering library integrated in DigitalTwins for road refinement. This option is currently only available for Ubuntu. It requires the use of aerial images, whose processing is provided through the library [GDAL](https://github.com/OSGeo/gdal). To install it, run the following commands:

```sh
sudo apt install libgdal-dev
pip3 install gdal[numpy]=="$(gdal-config --version).*"
```

To enable the Mitsuba road optimization option, enable it in the OpenDriveToMap blueprint:

<img width="311" height="67" alt="mitsuba_flag" src="https://github.com/user-attachments/assets/2de7166c-132d-42d2-a508-3c75ab1597a6" />

Alternatively, set the `bUseMitsuba` flag to true in [OpenDriveToMap.h](https://github.com/carla-simulator/carla-digitaltwins/blob/ue5-digitaltwins/Source/CarlaDigitalTwinsTool/Public/Generation/OpenDriveToMap.h) (line 187):

```cpp
bool bUseMitsuba = true;
```

and compile the project.

---

## Windows Build Instructions

1. Right-click the `.uproject` file and select **"Generate Visual Studio project files"**.
2. Open the generated `.sln` file with **Visual Studio 2022** or any compatible version for UE5.
3. Build the solution using **Development Editor** configuration and **Win64** platform.
4. Once compiled, run the project from Visual Studio (F5) or by double-clicking the `.uproject` file.

---

# How to Use the CARLA Digital Twins Tool in Unreal Engine

## Prerequisite

Make sure the **Digital Twins plugin** is correctly installed and built in your Unreal Engine 5 project, as described in the build instructions.

---

## Steps to Launch the Digital Twins Tool

1. **Open your Unreal Engine project** where the Digital Twins plugin is installed.

2. In the **Content Browser**, go to the bottom-right corner and click the **eye icon** to enable "Show Plugin Content".

   <img width="1022" alt="ContentBrowser" src="https://github.com/user-attachments/assets/acd1f2df-dac6-43ee-a1e4-904e26b9f4ee" />
   <img width="173" alt="ShowPluginContent" src="https://github.com/user-attachments/assets/0cdfd612-2e91-412f-abd6-5509ae2e8b8f" />

3. On the **left panel**, a new section will appear labeled `DigitalTwins Content`. Expand it.

   <img width="239" alt="CarlaDigitalTwinsContent" src="https://github.com/user-attachments/assets/c401ed92-fac0-4c31-94d0-9212ae742e27" />

4. Inside that folder, locate the file named:  
   **`UW_DigitalTwins`**

5. **Right-click** on `UW_DigitalTwins` and select:

   ```
   Run Editor Utility Widget
   ```

   <img width="290" alt="RunUtilityWidget" src="https://github.com/user-attachments/assets/1476d92e-0287-4ca7-b8b6-6bf817fef831" />

---

## Importing a Real Map from OpenStreetMap

6. Once the tool launches, a UI will appear with **three sections**:

   - **Filename** – your custom name for the map
   - **OSM URL** – the URL from OpenStreetMap
   - **LocalFilePath** – optional local saving path

7. Go to [https://www.openstreetmap.org](https://www.openstreetmap.org).

8. Search and zoom into the **area** you want to replicate.

9. Click the **Export** button on the top menu, the one in the upper part of the window which is between other buttons as shown in the following screenshot:
   ![image](https://github.com/user-attachments/assets/e6bbc00b-b30c-48f8-80ab-34a6419b3555)

10. On the left side of the window screen, find the text:
    **“Overpass API”**  
    Right-click the link and select **“Copy link address”**.

    ![image](https://github.com/user-attachments/assets/a51d849a-55e3-49ca-95c8-d96c75692e9d)

11. Go back to the Digital Twins tool in Unreal:

    - Paste the copied URL into the **OSMURL** field.
    - Enter a desired name into the **Filename** field.

12. Click the **Generate** button.

---

## Generation and Preview

13. Unreal Engine might seem frozen — **don't worry**, it's processing the data.

    - You can check the progress in the **Output Log**.

14. Once the generation is complete, click **Play** to explore your generated digital twin of the map inside the Unreal environment.

---

## Importing the Generated Map into Another Unreal Project

Once the map generation process is complete:

1. **Close the Unreal Editor**.

2. Open your **file explorer** and navigate to the `Plugins` folder of the project where you originally generated the map.

3. Inside the `Plugins` folder, you will see a plugin folder named after the **map name** you entered in the Digital Twins UI.

4. **Copy that folder**.

5. Go to the target Unreal project (the one where you want to use the map) and paste the copied folder into its own `Plugins` directory.

6. Launch the target project. Unreal Engine will detect the plugin automatically and compile it if necessary.

> Note: **Make sure the target project is also using the same Unreal Engine version and build to avoid compatibility issues.**
