"""Run with python -m unittest discover -s tests. Weights are optional."""

import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.validate_xml import validate_xml_file
from src import inference
from src.inference import AudioCache, GenerationConfig, generate_chart


class InferenceTests(unittest.TestCase):
    def test_range_validation(self):
        for start, end in [(4, 4), (2, 1), (None, 0), (-1, 1), (0, float("nan"))]:
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                GenerationConfig(start_bar=start, end_bar=end)

    def test_grid_uses_absolute_zero_based_bars(self):
        from scripts.generate_v11 import decode_v11_front_skeleton

        n = 3 * 48
        probabilities = np.zeros((n, 4))
        probabilities[:, 0] = 1
        probabilities[[0, 48, 72, 96]] = [0, 1, 0, 0]
        skeleton = decode_v11_front_skeleton(
            probabilities, np.zeros(n), np.zeros(n), np.tile([1, 0, 0], (n, 1)),
            bpm=150, offset_sec=0.15, grid_div=48, start_bar_filter=1, end_bar_filter=2,
        )
        self.assertEqual([note["start_bar"] for note in skeleton], [1.0, 1.5])

    def test_feature_alignment_keeps_export_offset(self):
        with patch.object(inference, "estimate_inference_offset_sec", return_value=0.168):
            self.assertEqual(inference._align_offset({}, 150, None), (0.168, 0.168))
            offset, feature = inference._align_offset({}, 150, 0.150)
            self.assertEqual(offset, 0.150)
            self.assertAlmostEqual(feature, 0.168)
            self.assertEqual(inference._align_offset({}, 150, 0), (0, 0))

    def test_limits(self):
        low = GenerationConfig(difficulty=10.9, max_fingers=4, max_chord=3)
        self.assertEqual((low.finger_limit, low.chord_limit), (2, 2))
        self.assertEqual(GenerationConfig(difficulty=14, max_fingers=2, max_chord=3).finger_limit, 3)

    def test_cache_hit_does_not_recompute(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = AudioCache(Path(folder), Path(folder) / "features.npz")
            for stem in cache.stems.values():
                stem.touch()
            self.assertFalse(cache.ready)
            cache.mert_path.touch()
            self.assertTrue(cache.ready)
            with patch.object(inference, "_extract_mert") as extract:
                inference.prepare_audio(Path("unused.wav"), cache)
                extract.assert_not_called()

    @unittest.skipUnless(os.getenv("DYNARIA_TEST_AUDIO"), "set DYNARIA_TEST_AUDIO for model inference")
    def test_end_to_end(self):
        audio = Path(os.environ["DYNARIA_TEST_AUDIO"])
        progress = []
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cache = AudioCache(root / "stems", root / "mert.npz", root / "midi.npz")
            config = GenerationConfig(bpm=150, offset_sec=0.15, start_bar=2, end_bar=6, enable_midi=True)
            result = generate_chart(
                audio, config, cache=cache, progress=lambda value, message: progress.append(value),
            )
            self.assertTrue(cache.ready)
            self.assertTrue(cache.midi_path.is_file())
            self.assertEqual(progress, sorted(progress))
            self.assertEqual(progress[-1], 1.0)
            self.assertEqual(result.offset_sec, config.offset_sec)
            self.assertEqual(set(result.events), {"front", "left", "right"})
            self.assertFalse(list(root.glob("*.xml")))
            output = root / "chart.xml"
            count = result.write_xml(output, "test")
            chart = ET.parse(output)
            self.assertEqual(count, len(chart.findall(".//CMapNoteAsset")))
            self.assertAlmostEqual(float(chart.findtext("m_timeOffset")), -0.15 * 150 / 240)
            self.assertTrue(validate_xml_file(output)["ok"])


if __name__ == "__main__":
    unittest.main()
