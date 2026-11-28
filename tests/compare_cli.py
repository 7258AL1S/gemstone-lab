"""Compare the live API to the model's original CLI path; run from the project root."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:8000')
    parser.add_argument('--cpu-python', type=Path)
    args = parser.parse_args()
    with httpx.Client(base_url=args.base_url, timeout=30) as http:
        device = http.get('/api/health').raise_for_status().json()['device']
        print('Device:', device)
        for example in http.get('/api/examples').raise_for_status().json()['examples']:
            sample = ROOT / 'examples' / example['name']
            cli_args = [str(ROOT / 'CNN_Model/predict_example.py'), str(sample), '--top-k', '5']
            baseline = json.loads(subprocess.check_output([sys.executable, *cli_args, '--device', device], text=True))
            with sample.open('rb') as image:
                response = http.post('/api/predict', files={'file': (sample.name, image, 'image/jpeg')})
            result = response.raise_for_status().json()
            pairs = list(zip(result['top5'], baseline, strict=True))
            assert all(a['class_id'] == b['class_id'] and a['class_name'] == b['class_name'] for a, b in pairs), sample
            delta = max(abs(a['probability'] - b['score']) for a, b in pairs)
            assert result['device'] == device and delta <= 1e-6, (sample, delta)
            cpu_delta = None
            if args.cpu_python:
                cpu = json.loads(subprocess.check_output([str(args.cpu_python.resolve()), *cli_args], text=True))
                cpu_pairs = list(zip(result['top5'], cpu, strict=True))
                assert all(a['class_id'] == b['class_id'] for a, b in cpu_pairs), sample
                cpu_delta = max(abs(a['probability'] - b['score']) for a, b in cpu_pairs)
                assert cpu_delta <= 1e-4, (sample, cpu_delta)
            print(f"{sample.name}: {result['predicted_class']}, {result['confidence']:.6%}, "
                  f"{result['inference_time_ms']:.2f} ms; API-CLI max delta={delta:.3g}; CPU max delta={cpu_delta}")


if __name__ == '__main__':
    main()
