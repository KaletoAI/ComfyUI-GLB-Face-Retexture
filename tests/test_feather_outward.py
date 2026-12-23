"""Outward face-oval feather, silhouette guard and feature-zone exemption (no ML models)."""
import math
import unittest

from tests.test_face_core import WORKER_IMPORT_ERROR
import worker

if WORKER_IMPORT_ERROR is None:
    import numpy as np
    from PIL import Image, ImageDraw
    from scipy.ndimage import distance_transform_edt
    from tests.test_face_core import _FakeMp, core


def synthetic_face(size=200):
    """Circle face oval (r=65 px around centre, forehead landmark 10 on top) and compact eye+brow and lip clusters (span=60 px)."""
    landmarks = np.full((478, 3), .5)
    for i, index in enumerate(core.FACE_OVAL):
        angle = 2*math.pi*i/len(core.FACE_OVAL) - math.pi/2
        landmarks[index, :2] = ((100 + 65*math.cos(angle))/size, (100 + 65*math.sin(angle))/size)
    clusters = (('left_eye_brow', (78, 85), (6, 4)),
                ('right_eye_brow', (122, 85), (6, 4)),
                ('lips', (100, 115), (8, 4)))
    for key, (cx, cy), (rx, ry) in clusters:
        ids = core.FEATURES[key]
        for i, index in enumerate(ids):
            angle = 2*math.pi*i/len(ids)
            landmarks[index, :2] = ((cx + rx*math.cos(angle))/size, (cy + ry*math.sin(angle))/size)
    landmarks[33, :2], landmarks[263, :2] = (70/size, 85/size), (130/size, 85/size)
    oval = Image.new('L', (size, size))
    ImageDraw.Draw(oval).polygon([tuple(p) for p in landmarks[list(core.FACE_OVAL), :2]*size], fill=255)
    inside = np.asarray(oval) > 0
    span = float(np.linalg.norm((landmarks[263, :2]-landmarks[33, :2])*size))
    return inside, landmarks, span


def interior(inside, span):
    """Pixels at least CONTOUR_INSET eye spans inside the oval."""
    return distance_transform_edt(inside) >= core.CONTOUR_INSET*span + 1


class _Mask:
    def __init__(self, array):
        self._array = array

    def numpy_view(self):
        return self._array


class _SkinSegmenter:
    def segment(self, image):
        shape = image.data.shape[:2]
        zero = np.zeros(shape, dtype=np.float32)
        one = np.ones(shape, dtype=np.float32)
        return type('Result', (), {'confidence_masks': [_Mask(a) for a in (zero, zero, one, zero, zero, zero)]})()


@unittest.skipIf(WORKER_IMPORT_ERROR is not None, "Standalone worker dependencies unavailable")
class FeatherOutwardTests(unittest.TestCase):
    def test_inward_matches_legacy_formula_exactly(self):
        inside, landmarks, span = synthetic_face()
        semantic = np.ones_like(inside, dtype=np.float32)
        semantic[:50, :] = 0
        for feather in (0.0, .18, .5):
            with self.subTest(feather=feather):
                expected = np.clip(distance_transform_edt(inside)/max(1, feather*span), 0, 1)
                actual = core.face_oval_weight(inside, semantic, landmarks, span, feather, False)
                self.assertEqual(actual.dtype, expected.dtype)
                self.assertTrue(np.array_equal(actual, expected))

    def test_outward_ramps_beyond_the_forehead_only(self):
        inside, landmarks, span = synthetic_face()
        semantic = np.ones_like(inside, dtype=np.float32)
        feather = .25
        border = max(1, feather*span)
        weight = core.face_oval_weight(inside, semantic, landmarks, span, feather, True)
        deep = interior(inside, span)
        self.assertTrue(np.array_equal(weight[deep], np.ones(deep.sum())))
        distances = distance_transform_edt(~inside)
        top = int(np.flatnonzero(inside[:, 100]).min())
        self.assertEqual(weight[top, 100], 1)
        for step in (1, 5, 10, 14):
            d = distances[top - step, 100]
            self.assertGreater(d, 0)
            self.assertLess(d, border)
            self.assertAlmostEqual(weight[top - step, 100], 1 - d/border, places=12)
        beyond = distances >= border
        self.assertTrue(beyond.any())
        self.assertTrue(np.array_equal(weight[beyond], np.zeros(beyond.sum())))

    def test_ears_and_neck_beside_the_oval_get_no_weight(self):
        """Ears and neck are skin to the segmenter, but the photo must not carry them onto the mesh."""
        inside, landmarks, span = synthetic_face()
        semantic = np.ones_like(inside, dtype=np.float32)
        for feather in (.18, .5):
            weight = core.face_oval_weight(inside, semantic, landmarks, span, feather, True)
            for line, outside in ((weight[100], ~inside[100]), (weight[:, 100][100:], ~inside[:, 100][100:])):
                with self.subTest(feather=feather):
                    self.assertTrue(np.array_equal(line[outside], np.zeros(outside.sum())))
            edge = int(np.flatnonzero(inside[100]).max())
            ramp = weight[100, edge-6:edge+1]
            self.assertTrue(np.all(np.diff(ramp) < 0))
            self.assertLess(ramp[-1], .2)
            brow = landmarks[list(core.FEATURES['left_eye_brow']), :2]*200
            self.assertTrue(np.all(weight[brow[:, 1].astype(int), brow[:, 0].astype(int)] == 1))

    def test_photo_cropped_at_the_forehead_keeps_the_ear_rule(self):
        inside, landmarks, span = synthetic_face()
        cropped, moved = inside[90:], landmarks.copy()
        moved[:, 1] = (landmarks[:, 1]*200-90)/110
        weight = core.face_oval_weight(cropped, np.ones_like(cropped, dtype=np.float32), moved, span, .25, True)
        self.assertTrue(np.isfinite(weight).all())
        self.assertEqual(float(weight[~cropped].max()), 0)
        self.assertEqual(weight[10, 100], 1)

    def test_silhouette_guard_stops_short_of_non_skin_far_from_features(self):
        inside, landmarks, span = synthetic_face()
        semantic = np.ones_like(inside, dtype=np.float32)
        # Background strip inside the upper forehead of the oval, well above the feature reach.
        semantic[42:46, 80:120] = 0
        self.assertTrue(inside[42:46, 80:120].all())
        weight = core.face_oval_weight(inside, semantic, landmarks, span, .25, True)
        self.assertTrue(np.array_equal(weight[42:46, 80:120], np.zeros((4, 40))))
        self.assertAlmostEqual(weight[48, 100], 3/(core.SILHOUETTE_MARGIN*span), places=12)
        clear = interior(inside, span) & (distance_transform_edt(semantic >= .5) >= core.SILHOUETTE_MARGIN*span)
        self.assertTrue(clear.any())
        self.assertTrue(np.array_equal(weight[clear], np.ones(clear.sum())))

    def test_non_skin_inside_feature_hulls_does_not_lower_nearby_weight(self):
        inside, landmarks, span = synthetic_face()
        semantic = np.ones_like(inside, dtype=np.float32)
        eye_hull = Image.new('L', (200, 200))
        ImageDraw.Draw(eye_hull).polygon(core._hull(landmarks[list(core.FEATURES['left_eye_brow']), :2]*200), fill=255)
        eye_pixels = np.asarray(eye_hull) > 0
        self.assertTrue(eye_pixels.any())
        semantic[eye_pixels] = 0
        weight = core.face_oval_weight(inside, semantic, landmarks, span, .25, True)
        deep = interior(inside, span)
        self.assertTrue(np.array_equal(weight[deep], np.ones(deep.sum())))

    def test_zero_feather_outward_drops_in_one_pixel(self):
        inside, landmarks, span = synthetic_face()
        semantic = np.ones_like(inside, dtype=np.float32)
        weight = core.face_oval_weight(inside, semantic, landmarks, span, 0.0, True)
        self.assertTrue(np.array_equal(weight[~inside], np.zeros((~inside).sum())))
        self.assertEqual(weight[int(np.flatnonzero(inside[:, 100]).min()), 100], 1)
        deep = interior(inside, span)
        self.assertTrue(np.array_equal(weight[deep], np.ones(deep.sum())))

    def test_unrecognised_painted_skin_on_the_mesh_falls_back_to_the_oval(self):
        """A flat painted face is no skin to the segmenter; the projection must not end up in patches."""
        inside, landmarks, span = synthetic_face()
        rgb = np.zeros((200, 200, 3), dtype=np.uint8)
        def segmenter(skin_columns, hair_rows):
            class Segmenter:
                def segment(self, image):
                    height, width = image.data.shape[:2]
                    zero = np.zeros((height, width), dtype=np.float32)
                    skin, hair = zero.copy(), zero.copy()
                    skin[:, :round(width*skin_columns)] = 1
                    hair[:round(height*hair_rows)] = 1
                    return type('Result', (), {'confidence_masks': [_Mask(a) for a in (zero, hair, skin, zero, zero, zero)]})()
            return Segmenter()
        surface = np.ones((200, 200), dtype=bool)
        whole, deep = (0, 0, 200, 200), interior(inside, span)
        mask, _, report = core.semantic_face_mask(segmenter(.4, 0), _FakeMp, rgb, landmarks, whole, .18, outward=True, surface=surface)
        self.assertTrue(report['skin_not_recognised'])
        self.assertLess(report['skin_share_of_oval'], core.MIN_SOURCE_SKIN)
        self.assertTrue(np.all(mask[deep] == 1))
        mask, _, _ = core.semantic_face_mask(segmenter(.4, .4), _FakeMp, rgb, landmarks, whole, .18, outward=True, surface=surface)
        self.assertEqual(float(mask[:75].max()), 0)
        # Recognised skin, and the photo (no surface), keep the segmenter's verdict.
        for columns, given in ((.7, surface), (.4, None)):
            mask, _, report = core.semantic_face_mask(segmenter(columns, 0), _FakeMp, rgb, landmarks, whole, .18, outward=True, surface=given)
            self.assertFalse(report.get('skin_not_recognised', False))
            self.assertEqual(float(mask[:, 150:].max()), 0)

    def test_semantic_face_mask_report_and_bool_validation(self):
        _, landmarks, _ = synthetic_face()
        rgb = np.zeros((200, 200, 3), dtype=np.uint8)
        inward_mask, _, inward = core.semantic_face_mask(_SkinSegmenter(), _FakeMp, rgb, landmarks,
                                                         (20, 20, 180, 180), .25, outward=False)
        outward_mask, _, outward = core.semantic_face_mask(_SkinSegmenter(), _FakeMp, rgb, landmarks,
                                                           (20, 20, 180, 180), .25, outward=True)
        self.assertIs(inward['feather_outward'], False)
        self.assertNotIn('silhouette_margin_eye_fraction', inward)
        self.assertNotIn('feature_reach_eye_fraction', inward)
        self.assertIs(outward['feather_outward'], True)
        self.assertEqual(outward['silhouette_margin_eye_fraction'], core.SILHOUETTE_MARGIN)
        self.assertEqual(outward['feature_reach_eye_fraction'], core.FEATURE_REACH)
        self.assertGreater(float(outward_mask.sum()), float(inward_mask.sum()))
        with self.assertRaisesRegex(core.FaceTextureError, 'feather_outward'):
            core.run_retexture(None, None, None, None, None, None, feather_outward='true')

    def test_worker_argument_parser_feather_outward(self):
        base = ['--source-glb', 's.glb', '--output-glb', 'o.glb', '--proof-json', 'p.json', '--model-dir', 'm']
        parser = worker.argument_parser()
        self.assertEqual(parser.parse_args(base).feather_outward, 'true')
        self.assertEqual(parser.parse_args([*base, '--feather-outward', 'false']).feather_outward, 'false')

    def test_version_is_1_10_0(self):
        self.assertEqual(core.VERSION, '1.10.0')


if __name__ == '__main__':
    unittest.main()
