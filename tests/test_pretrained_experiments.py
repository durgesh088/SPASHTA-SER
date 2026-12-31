"""CPU checks of temporal occlusion, fidelity masks and original reconstruction."""
import ast
from pathlib import Path
import unittest
import numpy as np
from pretrained_experiments.core import explain, retained_mask, reconstruct, spans


class ExperimentTests(unittest.TestCase):
    def test_reconstruction_matches_existing_spashta(self):
        source = Path('validate_spashta_models.py').read_text(encoding='utf-8-sig')
        functions = [node for node in ast.parse(source).body if isinstance(node,ast.FunctionDef)
                     and node.name in ['reconstruct_audio','reconstruct_audio_inverse']]
        namespace = {'np':np}
        exec(compile(ast.Module(body=functions,type_ignores=[]),'<original reconstruction>','exec'),namespace)
        y = np.random.default_rng(1).normal(size=48001).astype(np.float32)
        for scores in [np.linspace(-.5,1,31),-np.ones(31),np.zeros(31),np.array([])]:
            for threshold in [.2,.4,.5,.6,.8]:
                for inverse,name in [(False,'reconstruct_audio'),(True,'reconstruct_audio_inverse')]:
                    expected = namespace[name](y,scores,threshold_ratio=threshold)
                    np.testing.assert_allclose(reconstruct(y,scores,threshold,inverse),expected,atol=1e-7)

    def test_shared_retention_selects_same_top_bins(self):
        mask = retained_mask([0,1,5,2,3],8000)
        self.assertEqual(mask.sum(),1600)
        self.assertTrue(np.all(mask[3200:4800]==1))
        self.assertEqual(spans(3201),[(0,1600),(1600,3200),(3200,3201)])

    def test_occlusion_count_target_and_nonmutation(self):
        y = np.ones(16000,dtype=np.float32); original = y.copy(); calls = []
        def predict(audio):
            calls.append(1)
            p = float(np.mean(audio[3200:8000]))*.4+.3
            return np.array([p,1-p])
        base = predict(y); calls.clear()
        scores = explain('spashta',y,predict,0,base)
        self.assertEqual(len(calls),10)
        self.assertEqual(len(scores),10)
        np.testing.assert_array_equal(y,original)
        self.assertGreater(scores[0],scores[-1])
        reverse = explain('spashta',y,predict,1,base)
        np.testing.assert_allclose(scores,-reverse)


if __name__=='__main__': unittest.main()
