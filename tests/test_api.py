import io
import json
import os
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from backend.main import app

ROOT = Path(__file__).resolve().parents[1]


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = TestClient(app)
        cls.client = cls.context.__enter__()
        cls.addClassCleanup(cls.context.__exit__, None, None, None)
        cls.examples = cls.client.get('/api/examples').json()['examples']

    def upload(self, data, name='gem.jpg', content_type='image/jpeg'):
        return self.client.post('/api/predict', files={'file': (name, data, content_type)})

    def test_health_and_authoritative_labels(self):
        health = self.client.get('/api/health')
        self.assertEqual(health.status_code, 200)
        self.assertTrue(health.json()['model_loaded'])
        self.assertEqual(health.json()['device'], os.getenv('GEMSTONE_DEVICE', 'gpu:0'))
        labels = json.loads((ROOT / 'CNN_Model/labels.json').read_text(encoding='utf-8'))
        classes = self.client.get('/api/classes').json()['classes']
        self.assertEqual([(i, name) for i, name in enumerate(labels)],
                         [(c['class_id'], c['class_name']) for c in classes])
        self.assertEqual(health.json()['class_count'], len(labels))

    def test_real_examples_and_top_five(self):
        self.assertEqual(len(self.examples), 20)
        self.assertEqual(len({entry['class_name'] for entry in self.examples}), 20)
        self.assertEqual(len({entry['url'] for entry in self.examples}), 20)
        for entry in self.examples:
            asset = self.client.get(entry['url'])
            self.assertEqual(asset.status_code, 200)
            with Image.open(io.BytesIO(asset.content)) as image:
                image.verify()
        self.assertEqual(self.client.get('/api/examples/images/unknown.jpg').status_code, 404)
        sample = self.client.get(self.examples[0]['url']).content
        response = self.upload(sample)
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertTrue(result['success'])
        top = result['top5']
        self.assertEqual(len({row['class_id'] for row in top}), 5)
        probabilities = [row['probability'] for row in top]
        self.assertTrue(all(0 <= score <= 1 for score in probabilities))
        self.assertEqual(probabilities, sorted(probabilities, reverse=True))
        self.assertEqual(result['confidence'], probabilities[0])
        self.assertEqual(result['predicted_class'], top[0]['class_name'])
        self.assertGreater(result['inference_time_ms'], 0)

    def test_png_and_webp(self):
        original = self.client.get(self.examples[0]['url']).content
        with Image.open(io.BytesIO(original)) as image:
            for fmt in ('PNG', 'WEBP'):
                buffer = io.BytesIO()
                image.save(buffer, fmt)
                response = self.upload(buffer.getvalue(), f'gem.{fmt.lower()}', f'image/{fmt.lower()}')
                self.assertEqual(response.status_code, 200, response.text)

    def test_validation(self):
        self.assertEqual(self.upload(b'', 'empty.jpg').status_code, 400)
        invalid = self.upload(b'not an image')
        self.assertEqual(invalid.status_code, 415)
        self.assertIn('图片', invalid.json()['detail'])
        self.assertEqual(self.upload(b'x' * (8 * 1024**2 + 1)).status_code, 413)
        self.assertEqual(self.upload(b'x' * (9 * 1024**2)).status_code, 413)
        self.assertEqual(self.client.post('/api/predict').status_code, 415)
        self.assertEqual(self.client.post('/api/predict', files=[('file', ('x.jpg', b'1')), ('file', ('y.jpg', b'2'))]).status_code, 400)
        buffer = io.BytesIO()
        Image.new('1', (6001, 8)).save(buffer, 'PNG')
        self.assertEqual(self.upload(buffer.getvalue(), 'big.png', 'image/png').status_code, 413)
        buffer = io.BytesIO()
        Image.new('RGB', (20, 20)).save(buffer, 'GIF')
        self.assertEqual(self.upload(buffer.getvalue()).status_code, 415)

    def test_rejects_chunked_body_beyond_limit(self):
        def chunks():
            yield b'--g\r\nContent-Disposition: form-data; name="file"; filename="x.jpg"\r\n\r\n'
            for _ in range(10):
                yield b'x' * (1024**2)
            yield b'\r\n--g--\r\n'
        response = self.client.post('/api/predict', content=chunks(), headers={'Content-Type': 'multipart/form-data; boundary=g'})
        self.assertEqual(response.status_code, 413)
