"""Use unfiltered held-out samples to compare stored predictions with the web API."""
import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
from test_application import FunctionalTests
from tfc_model import CLASSES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=ROOT / 'datasets/Sensor_logger.zip')
    parser.add_argument('--all', action='store_true', help='Check every held-out CSV through local Flask')
    args = parser.parse_args()
    saved = np.load(ROOT / 'models/hybrid_predictions.npz')
    case = FunctionalTests()
    case.setUp()
    assert case.login().status_code == 200
    checks = []
    with zipfile.ZipFile(args.data) as archive:
        roots = [name[:-len('fine_tuning/index.csv')] for name in archive.namelist() if name.endswith('fine_tuning/index.csv')]
        assert len(roots) == 1
        prefix = roots[0]
        index = pd.read_csv(io.BytesIO(archive.read(prefix + 'fine_tuning/index.csv')))
        split = pd.read_csv(ROOT / 'models/evaluation_split.csv')
        assert index.sample_id.equals(split.sample_id)
        np.testing.assert_array_equal(saved['indices'], np.flatnonzero(split.split == 'test'))
        positions = range(len(saved['indices'])) if args.all else [
            int(np.flatnonzero(saved['labels'] == i)[0]) for i in range(len(CLASSES))
        ]
        for pos in positions:
            label = int(saved['labels'][pos])
            row = index.iloc[int(saved['indices'][pos])]
            data = archive.read(prefix + 'fine_tuning/' + row.file)
            assert CLASSES[label] == ('circle' if row.label == 'rotate' else row.label)
            channels = ['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z']
            sensors = pd.read_csv(io.BytesIO(data), dtype=str, usecols=channels)
            response = case.upload(sensors[channels].to_csv(index=False).encode(), 'heldout.csv')
            assert response.status_code == 200, response.get_json()
            result = response.get_json()
            expected = saved['probabilities'][pos]
            assert result['gesture_key'] == CLASSES[int(expected.argmax())]
            for item in result['probabilities']:
                value = round(float(expected[CLASSES.index(item['key'])]) * 100, 2)
                assert abs(item['probability'] - value) <= .011
            checks.append({'sample_id': str(row.sample_id), 'true_key': CLASSES[label],
                           'predicted_key': result['gesture_key'], 'http_status': 200,
                           'matches_saved_inference': True})
    if args.all:
        correct = sum(row['true_key'] == row['predicted_key'] for row in checks)
        print(json.dumps(dict(checked=len(checks), correct=correct,
                              accuracy=correct / len(checks), api_matches_saved=True)))
        return
    print(json.dumps({'checks': checks, 'note': 'First held-out sample per true class, without selecting correct predictions. This is an integration check, not an accuracy estimate.'}, indent=2))


if __name__ == '__main__':
    main()
