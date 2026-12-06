"""ue/bake_city.py's chunk manifests name every file absolutely (they live in the work folder)."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bake_city", Path(__file__).resolve().parents[1] / "ue" / "bake_city.py")
bake_city = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bake_city)


def test_lawn_maps_and_textures_become_absolute():
    m = {"assets": [{"file": "meshes/a.glb"}],
         "textures": {"ground_0_0": {"base_color": "textures/T_g_d.jpg", "lawn": "textures/T_g_l.png",
                                     "material": "lawn"}},
         "lawn_material": {"tile_m": 1.6, "provider": "ambientcg_grass004",
                           "albedo": "textures/lawn/Grass004_2K_Color.jpg", "macro": "textures/lawn/T_Lawn_macro.png"},
         "attribution": "ATTRIBUTION.md", "place": "place.json", "far_ring": "far_ring.json"}
    bake_city.absolute_paths(m, "/x/ue")
    assert m["assets"][0]["file"] == "/x/ue/meshes/a.glb"
    assert m["textures"]["ground_0_0"]["lawn"] == "/x/ue/textures/T_g_l.png"
    assert m["textures"]["ground_0_0"]["material"] == "lawn"
    # the lawn master's grass maps (2026-11-29: left relative, every twin's lawns kept the photo)
    assert m["lawn_material"]["albedo"] == "/x/ue/textures/lawn/Grass004_2K_Color.jpg"
    assert m["lawn_material"]["macro"] == "/x/ue/textures/lawn/T_Lawn_macro.png"
    assert m["lawn_material"]["tile_m"] == 1.6 and m["lawn_material"]["provider"] == "ambientcg_grass004"
    assert m["attribution"] == "/x/ue/ATTRIBUTION.md"
    assert m["place"] == "/x/ue/place.json" and m["far_ring"] == "/x/ue/far_ring.json"
