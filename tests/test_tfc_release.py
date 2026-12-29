"""Check the trained network, exported adapter, and authenticated API agree."""
import io
import json
import sys
import unittest
from pathlib import Path

import joblib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
from tfc_model import CLASSES, GestureTFC, TFCInference, prepare_window, test_metrics as release_metrics
import test_application as application_tests

csv_data = application_tests.csv_data
web = application_tests.web


class TrainedReleaseTests(unittest.TestCase):
    def test_network_export_and_api_agree(self):
        bundle = joblib.load(ROOT / 'models/gesture_real_v1.joblib')
        self.assertIsInstance(bundle['model'], TFCInference)
        self.assertEqual(bundle['info']['feature_version'], 'tfc6_v1')
        raw = np.loadtxt(io.BytesIO(csv_data()), delimiter=',', skiprows=1)
        model = bundle['model']
        window = getattr(model, 'prepare', prepare_window)(raw).reshape(1, -1)
        adapter_probs = bundle['model'].predict_proba(window)[0]
        checkpoint = torch.load(ROOT / 'models/tfc_finetuned.pt', weights_only=True, map_location='cpu')
        net = GestureTFC().eval()
        net.load_state_dict(checkpoint['model_state_dict'])
        with torch.inference_mode():
            signal = torch.from_numpy(window.reshape(1, 6, 178))
            if 'preprocessing' in checkpoint:
                config = checkpoint['preprocessing']
                values = raw.astype('float32')
                centers = {
                    'global': np.array(config['center'], dtype='float32'),
                    'mean': values.mean(axis=0, dtype=np.float64),
                    'median': np.median(values, axis=0),
                    'edges': np.vstack([values[:12], values[-12:]]).mean(axis=0, dtype=np.float64),
                }
                normalized = ((values - centers[config['baseline']]) / np.array(config['scale'], dtype='float32')).astype('float32')
                np.testing.assert_allclose(window.reshape(6, 178), normalized.clip(-12, 12).T)
                width = config['width']
                padded = torch.nn.functional.pad(signal, (width // 2, width // 2), mode='reflect')
                signal = torch.nn.functional.avg_pool1d(padded, width, stride=1)
                views = torch.cat([signal.roll(k, -1) for k in config['offsets']])
                logits = net(views).mean(0) / config['temperature']
                direct = logits.softmax(0).numpy()
            else:
                direct = net(signal).softmax(1).numpy()[0]
        np.testing.assert_allclose(adapter_probs, direct, atol=1e-7)
        # Independently reconstruct the deployed fusion on top of the checked TF-C output.
        from hybrid import temporal_net
        policy = json.loads((ROOT / 'models/hybrid_report.json').read_text())
        states = torch.load(ROOT / 'models/temporal.pt', weights_only=True, map_location='cpu')
        a = torch.from_numpy(window.reshape(1, 6, 178))
        a = torch.nn.functional.avg_pool1d(a - a.mean(2, keepdim=True), 6, 4, 2)
        with torch.no_grad():
            base_log = torch.from_numpy(direct).clamp_min(1e-12).log()
            temporal = []
            for weight, state in zip(policy['weights'][1:], states, strict=True):
                cnn = temporal_net().eval()
                cnn.load_state_dict(state)
                temporal.append(cnn(torch.cat([a.roll(i, -1) for i in range(-3,4)])).mean(0))
            from spectral import noise_input, noise_net, residual_input, residual_net, likelihood, spectral_input
            extra = torch.load(ROOT / 'models/experts.pt', weights_only=True, map_location='cpu')
            x = torch.from_numpy(window.reshape(1,6,178))
            columns = [base_log, torch.stack(temporal).mean(0)]
            for k, state in enumerate(extra['cnns']):
                model = noise_net().eval()
                model.load_state_dict(state)
                columns.append(model(noise_input(x,k))[0])
            columns.append(likelihood(spectral_input(x,extra['ratio']),extra['classes'])[0])
            residual = residual_net().eval()
            residual.load_state_dict(extra['residual'])
            columns.append(residual(residual_input(x,0))[0])
            direct = (torch.stack(columns,1).double() @ torch.tensor(policy['coefficients'],dtype=torch.double)
                      + torch.tensor(policy['bias'],dtype=torch.double)).softmax(0).numpy()
            from frequency_head import FrequencyHead
            freq = FrequencyHead(torch.load(ROOT / "models/frequency.pt", weights_only=True, map_location="cpu"))
            features = torch.cat([torch.from_numpy(direct).clamp_min(1e-30).log()[:,None], freq.scores(x)[0]], 1)
            direct = (features @ torch.tensor(policy["frequency_weights"], dtype=torch.double)).softmax(0).numpy()
        case = application_tests.FunctionalTests()
        case.setUp()
        self.assertEqual(case.login().status_code, 200)
        response = case.upload()
        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertEqual(result['gesture_key'], CLASSES[int(direct.argmax())])
        for item in result['probabilities']:
            self.assertAlmostEqual(item['probability'], round(float(direct[CLASSES.index(item['key'])]) * 100, 2))
        self.assertTrue(result['gyro_used_by_model'])
        self.assertIn('TF-C', result['model_name'])
        health = case.client.get('/api/health').get_json()
        self.assertEqual(health['model_version'], policy['model_version'])
        self.assertEqual(result['model_version'], health['model_version'])
        self.assertEqual(result['recommend_retry'], bool(direct.max() < .7))
        saved = np.load(ROOT / 'models/hybrid_predictions.npz')
        correct = int((saved['probabilities'].argmax(1) == saved['labels']).sum())
        total = len(saved['labels'])
        for payload in (health, result):
            self.assertEqual(payload['test_correct'], correct)
            self.assertEqual(payload['test_samples'], total)
            self.assertEqual(payload['accuracy'], round(100 * correct / total, 2))
        html = case.client.get('/').get_data(as_text=True)
        self.assertIn('id="confidence"', html)
        self.assertNotIn('id="accuracy"', html)
        self.assertEqual(result['confidence'], max(p['probability'] for p in result['probabilities']))

    def test_accuracy_is_not_a_prediction_score(self):
        report = {'test_confusion_matrix': np.eye(5, dtype=int).tolist(),
                  'heldout_test_accuracy': 1.0, 'test_samples': 5}
        self.assertEqual(release_metrics(report)['accuracy'], 100)
        for invalid in (None, {}, dict(report, test_samples=0),
                        dict(report, heldout_test_accuracy=0.6)):
            self.assertIsNone(release_metrics(invalid)['accuracy'])

    def test_report_matches_saved_test_predictions(self):
        report = json.loads((ROOT / 'models/training_report.json').read_text())
        saved = np.load(ROOT / 'models/test_predictions.npz')
        probs, labels = saved['probabilities'], saved['labels']
        self.assertEqual(probs.shape, (1040, 5))
        np.testing.assert_allclose(probs.sum(1), 1, atol=1e-6)
        self.assertAlmostEqual(float((probs.argmax(1) == labels).mean()), report['heldout_test_accuracy'])

    def test_noise_branches_are_batch_independent(self):
        rng = np.random.default_rng(21)
        x = rng.normal(size=(3,6,178)).astype('float32')
        x[1] = 0
        batch = web.MODEL.predict_proba(x)
        single = np.vstack([web.MODEL.predict_proba(a) for a in x])
        self.assertTrue(np.isfinite(batch).all())
        np.testing.assert_allclose(batch, single, atol=2e-5)
        np.testing.assert_allclose(batch.sum(1), 1, atol=1e-6)

    def test_cosine_coefficients_exclude_sensor_bias(self):
        from scipy.fft import dct
        from frequency_head import coefficients
        x = np.random.default_rng(8).normal(size=(4, 6, 178))
        expected = dct(x, axis=2, norm="ortho").transpose(0, 2, 1)
        scale = expected[:,80:].std(axis=(1,2)).clip(.01)
        expected = (expected[:,1:48] / scale[:,None,None]).reshape(4,-1)
        for delta in [0., 2.5]:
            actual = coefficients(torch.tensor(x+delta), torch.ones(6))
            np.testing.assert_allclose(actual.numpy(), expected, atol=2e-6)

    def test_hybrid_predictions(self):
        saved = np.load(ROOT / 'models/hybrid_predictions.npz')
        old = np.load(ROOT / 'models/test_predictions.npz')
        for key in ('indices', 'labels'):
            np.testing.assert_array_equal(saved[key], old[key])
        p = saved['probabilities']
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
        self.assertTrue((p >= 0).all())
        correct = p.argmax(1) == saved['labels']
        self.assertAlmostEqual(float(correct.mean()), web.INFO['heldout_test_accuracy'])
        self.assertEqual(int((correct & (p.max(1) >= .7)).sum()), web.INFO['test']['high_correct'])

    def test_baseline_cannot_be_serving_adapter(self):
        self.assertIsInstance(web.MODEL, TFCInference)
        self.assertEqual(web.INFO['feature_version'], 'tfc6_v1')


if __name__ == '__main__':
    unittest.main()
