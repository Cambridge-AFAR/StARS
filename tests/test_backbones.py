import importlib.util
from pathlib import Path


def load_smoke_module():
    root = Path(__file__).resolve().parents[1]
    script = root / "scripts" / "smoke_test_backbones.py"
    spec = importlib.util.spec_from_file_location("smoke_test_backbones", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_all_manners_backbones_forward():
    smoke = load_smoke_module()
    smoke.test_manners_backbones()


def test_all_socnav_backbones_forward():
    smoke = load_smoke_module()
    smoke.test_socnav_backbones()

