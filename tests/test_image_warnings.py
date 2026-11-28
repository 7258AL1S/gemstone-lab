import io
import math
import unittest
from unittest.mock import Mock, patch
from PIL import Image
from fastapi import HTTPException
from backend.inference import InferenceService


class WarningTests(unittest.TestCase):
    def setUp(self):
        self.service = InferenceService.__new__(InferenceService)
        self.service.device = 'gpu:0'
        self.top = [dict(class_id=i, class_name=f'Class {i}', score=.8-i*.12) for i in range(5)]
        self.service.classifier = Mock()
        self.service.classifier.predict.return_value = self.top
        self.service.checks = Mock()
        self.buf = io.BytesIO()
        Image.new('RGB', (20, 20)).save(self.buf, 'PNG')

    def test_checks_do_not_short_circuit_classifier_or_change_top5(self):
        for first, final in [('non_gem', 'non_gem'), ('uncertain', 'uncertain'), (None, None), ('clear', 'out_of_scope'), ('clear', None)]:
            with self.subTest(first=first, final=final):
                order = Mock()
                self.service.checks.inspect = order.inspect
                order.inspect.return_value = first
                self.service.classifier.predict = order.predict
                order.predict.return_value = self.top
                self.service.checks.scope = order.scope
                order.scope.return_value = final if first == 'clear' else None
                result = self.service.predict(self.buf.getvalue())
                self.assertEqual(result.get('warning'), final)
                self.assertEqual(result['confidence'], self.top[0]['score'])
                self.assertEqual(result['top5'], [dict(class_id=r['class_id'], class_name=r['class_name'], probability=r['score']) for r in self.top])
                order.predict.assert_called_once()
                self.assertEqual([c[0] for c in order.mock_calls], ['inspect', 'predict'] + (['scope'] if first == 'clear' else []))

    def test_auxiliary_failure_still_runs_classifier(self):
        self.service.checks.inspect.side_effect = RuntimeError('unavailable')
        with self.assertLogs('backend.inference', level='WARNING'):
            result = self.service.predict(self.buf.getvalue())
        self.assertEqual(result['warning'], 'check_unavailable')
        self.service.classifier.predict.assert_called_once()

    def test_scope_failure_still_keeps_classifier_result(self):
        self.service.checks.inspect.return_value = 'clear'
        self.service.checks.scope.side_effect = RuntimeError('unavailable')
        with self.assertLogs('backend.inference', level='WARNING'):
            result = self.service.predict(self.buf.getvalue())
        self.assertEqual(result['warning'], 'check_unavailable')
        self.service.classifier.predict.assert_called_once()

    def test_invalid_image_runs_neither(self):
        with self.assertRaises(HTTPException):
            self.service.predict(b'bad')
        self.service.classifier.predict.assert_not_called()
        self.service.checks.inspect.assert_not_called()


class LenientImageCheckTests(unittest.TestCase):
    def test_weak_evidence_neither_warns_nor_enables_scope_check(self):
        from backend.image_checks import FEATURE_COUNT, ImageChecks

        with patch('backend.image_checks.FrozenEncoder'):
            checks = ImageChecks(Mock())
        # Set the independent binary head's score directly, without relying on Softmax.
        checks.encoder.embed.return_value = [[0] * FEATURE_COUNT]
        for score, expected, needs_scope in [
            (math.nextafter(checks.non_gem_cutoff, -math.inf), 'uncertain', False),
            (checks.non_gem_cutoff, None, False),
            (math.nextafter(checks.non_gem_cutoff, math.inf), None, False),
            ((checks.non_gem_cutoff + checks.clear_cutoff) / 2, None, False),
            (checks.clear_cutoff, 'clear', True),
        ]:
            with self.subTest(score=score):
                checks.bias = score
                checks._need_feature = True
                self.assertEqual(checks.inspect(None), expected)
                self.assertEqual(checks._need_feature, needs_scope)
