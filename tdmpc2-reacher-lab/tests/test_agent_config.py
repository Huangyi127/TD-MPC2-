"""Check upstream numeric defaults without needing CUDA or downloaded source."""

from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coffee_lab.config import agent_config, load_settings


class AgentConfigTests(unittest.TestCase):
    def test_scientific_defaults_stay_numeric_through_config_conversion(self):
        common = ModuleType("common")
        common.MODEL_SIZE = {5: {"latent_dim": 512}}
        parser = ModuleType("common.parser")
        parser.cfg_to_dataclass = lambda cfg: SimpleNamespace(**OmegaConf.to_container(cfg))
        env = SimpleNamespace(observation_space=SimpleNamespace(shape=(39,)),
                              action_space=SimpleNamespace(shape=(4,)))
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            (source / "tdmpc2").mkdir()
            (source / "tdmpc2/config.yaml").write_text(
                "defaults: []\nlr: 3e-4\nenc_lr_scale: 0.3\nentropy_coef: 1e-4\n"
                "vmax: 10\nvmin: -10\nnum_bins: 101\ncheckpoint: ???\n",
                encoding="utf-8")
            with patch("coffee_lab.config.activate_source", return_value=source), \
                 patch.dict(sys.modules, {"common": common, "common.parser": parser}):
                cfg = agent_config(load_settings(root / "configs/smoke.yaml"), env, source / "run")
        self.assertIsInstance(cfg.lr, float)
        self.assertIsInstance(cfg.entropy_coef, float)
        self.assertAlmostEqual(cfg.lr * cfg.enc_lr_scale, 9e-5)
        self.assertAlmostEqual(cfg.entropy_coef, 1e-4)
        self.assertEqual(cfg.obs_shape, {"state": [39]})
        self.assertEqual(cfg.action_dim, 4)
        self.assertIsNone(cfg.checkpoint)


if __name__ == "__main__":
    unittest.main()
