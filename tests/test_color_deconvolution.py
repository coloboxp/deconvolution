"""Tests for the color deconvolution module."""
import unittest
import numpy as np

from color_deconvolution import ColorDeconvolution, deconvolve_colors


class TestColorDeconvolution(unittest.TestCase):
    def setUp(self):
        self.paper = (240, 240, 240)
        self.undesired = (50, 50, 200)
        self.desired = (30, 30, 30)
        self.cd = ColorDeconvolution()
        self.cd.set_colors(self.paper, self.undesired, self.desired)

    def test_colors_property(self):
        colors = self.cd.colors
        self.assertIsNotNone(colors)
        self.assertAlmostEqual(colors["paper"][0], self.paper[0], delta=1)
        self.assertAlmostEqual(colors["undesired"][2], self.undesired[2], delta=1)
        self.assertAlmostEqual(colors["desired"][1], self.desired[1], delta=1)

    def test_decompose_color(self):
        components = self.cd.decompose_color(self.undesired)
        self.assertGreater(abs(components["u"]), abs(components["d"]))

    def test_remove_undesired_preserves_desired(self):
        img = np.full((5, 5, 3), self.desired, dtype=np.uint8)
        result = self.cd.remove_undesired(img)
        diff = np.mean(np.abs(result.astype(float) - img.astype(float)))
        self.assertLess(diff, 5)

    def test_remove_desired_preserves_undesired(self):
        img = np.full((5, 5, 3), self.undesired, dtype=np.uint8)
        result = self.cd.remove_desired(img)
        diff = np.mean(np.abs(result.astype(float) - img.astype(float)))
        self.assertLess(diff, 5)

    def test_component_image_shapes(self):
        img = np.random.randint(0, 255, (10, 12, 3), dtype=np.uint8)
        u_img = self.cd.component_image(img, component="u")
        d_img = self.cd.component_image(img, component="d")
        both_img = self.cd.component_image(img, component="both")
        self.assertEqual(u_img.shape, (10, 12))
        self.assertEqual(d_img.shape, (10, 12))
        self.assertEqual(both_img.shape, (10, 12, 3))
        self.assertEqual(both_img.dtype, np.uint8)

    def test_set_colors_from_image(self):
        img = np.ones((20, 20, 3), dtype=np.uint8) * 200
        img[2, 2] = self.paper
        img[10, 10] = self.undesired
        img[15, 15] = self.desired
        cd = ColorDeconvolution()
        cd.set_colors_from_image(
            img,
            paper_pos=(2, 2),
            undesired_pos=(10, 10),
            desired_pos=(15, 15),
            sample_size=1,
        )
        self.assertIsNotNone(cd.colors)

    def test_sample_color_window(self):
        img = np.zeros((6, 6, 3), dtype=np.uint8)
        img[2:5, 2:5] = (60, 70, 80)
        color = ColorDeconvolution.sample_color(img, position=(3, 3), sample_size=3)
        self.assertAlmostEqual(color[0], 60, delta=1)
        self.assertAlmostEqual(color[1], 70, delta=1)
        self.assertAlmostEqual(color[2], 80, delta=1)

    def test_deconvolve_colors_function(self):
        img = np.random.randint(0, 255, (8, 8, 3), dtype=np.uint8)
        result = deconvolve_colors(
            img,
            paper_color=self.paper,
            undesired_color=self.undesired,
            desired_color=self.desired,
            remove="undesired",
        )
        self.assertEqual(result.shape, img.shape)

    def test_export_colors(self):
        export = self.cd.export_colors()
        self.assertIn("paper", export)
        self.assertEqual(len(export["paper"]), 3)

    def test_pseudocolor_dtype(self):
        img = np.random.randint(0, 255, (8, 8, 3), dtype=np.uint8)
        vis = self.cd.pseudocolor(img)
        self.assertEqual(vis.dtype, np.uint8)
        self.assertEqual(vis.shape, img.shape)


if __name__ == "__main__":
    unittest.main(verbosity=2)
