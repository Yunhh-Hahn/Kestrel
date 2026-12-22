"""Check the ranking contract and the selection boundaries that affect recovery."""
import copy
from pathlib import Path
import unittest
import numpy as np
from logo_score_ranker import (ENCODER,CROP_SETTINGS,additional_candidates,content_sha256,
                               load_model,make_features,pool_logo_scores,score)


class LogoScoreTests(unittest.TestCase):
    def setUp(self):
        self.model=load_model(Path(__file__).resolve().parents[1]/'Sponsors/models/logo-score-v1.json')

    def test_margin_uses_competitor_on_same_tile(self):
        raw,margin=pool_logo_scores(np.array([[.9,.8],[.1,.8]],dtype=np.float32))
        np.testing.assert_allclose(raw,[.9,.8],atol=1e-7)
        np.testing.assert_allclose(margin,[.1,.7],atol=1e-7)
        self.assertNotAlmostEqual(float(margin[1]),float(raw[1]-raw[0]))

    def test_source_contract_and_constant_bank_fail(self):
        features=make_features([[.5,.6]],[[.1,.2]],[[.1,.2],[.3,.5]])
        result=score(features,self.model,encoder=ENCODER,crop_settings=CROP_SETTINGS)
        self.assertEqual(result.shape,(1,2))
        wrong=dict(ENCODER,model_revision='other')
        with self.assertRaises(ValueError):score(features,self.model,encoder=wrong,crop_settings=CROP_SETTINGS)
        with self.assertRaises(ValueError):make_features([[.5,.6]],[[.1,.2]],[[.1,.2],[.1,.5]])
        with self.assertRaises(ValueError):pool_logo_scores(np.array([[.1,.2]],dtype=np.float64))

    def test_existing_names_do_not_consume_new_name_cap(self):
        baseline={'x':dict(names=['old1','old2','old3'],queued=True)};original=copy.deepcopy(baseline)
        result=additional_candidates(['x'],['new1','new2','new3','new4'],[[4,3,2,1]],baseline,set(),assignment_budget=4,new_photo_budget=0)
        self.assertEqual(len(result['added_pairs']),3)
        self.assertEqual(len(result['observations']['x']['names']),6)
        self.assertEqual(baseline,original)

    def test_skip_new_photo_cap_and_input_order(self):
        baseline={'a':dict(names=[],queued=False),'b':dict(names=['old'],queued=True)}
        first=additional_candidates(['a','b'],['one','two'],[[1,1],[1,1]],baseline,{'b'},assignment_budget=3,new_photo_budget=0)
        self.assertEqual(first['added_pairs'],[])
        first=additional_candidates(['a','b'],['one','two'],[[1,1],[1,1]],baseline,{'b'},assignment_budget=3,new_photo_budget=1)
        second=additional_candidates(['b','a'],['two','one'],[[1,1],[1,1]],baseline,{'b'},assignment_budget=3,new_photo_budget=1)
        self.assertEqual(first,second)
        self.assertEqual(first['new_photo_ids'],['a'])
        self.assertEqual(first['observations']['b'],baseline['b'])
        with self.assertRaises(ValueError):
            additional_candidates(['a','b'],['one'],[[1],[1]],baseline,{'outside'},assignment_budget=1,new_photo_budget=1)

    def test_nonfinite_scores_and_boolean_budget_fail(self):
        baseline={'a':dict(names=[],queued=True)}
        with self.assertRaises(ValueError):additional_candidates(['a'],['one'],[[float('nan')]],baseline,set(),assignment_budget=1,new_photo_budget=0)
        with self.assertRaises(ValueError):additional_candidates(['a'],['one'],[[1]],baseline,set(),assignment_budget=True,new_photo_budget=0)

    def test_binding_changes_with_owner_order_bank_model_or_policy(self):
        source=dict(owners=['one','two'],bank=['a','b'],model=self.model,budget=50)
        original=content_sha256(source)
        for field,value in [('owners',['two','one']),('bank',['a','c']),('budget',51)]:
            self.assertNotEqual(original,content_sha256(dict(source,**{field:value})))
        model=copy.deepcopy(self.model);model['coefficients'][0]+=.01
        self.assertNotEqual(original,content_sha256(dict(source,model=model)))


if __name__=='__main__':unittest.main()
