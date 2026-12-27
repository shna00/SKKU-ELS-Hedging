"""가격팀과 주고받는 단위, 별도 실험과 재실행에 대한 경계 조건."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from els import config,pricing,reference,experiment
from els.hedging import Hedger

ROOT=Path(__file__).resolve().parents[1]


class TestWorkflow(unittest.TestCase):
    def setUp(self):
        self.spec=ROOT/'examples'/'two_star.yaml'
        self.raw=yaml.safe_load(self.spec.read_text(encoding="utf-8-sig"))

    def test_exported_contracts(self):
        for issue in reference.ISSUES:
            m,c=config.load(ROOT/'config'/f'{issue}.yaml')
            market,contract=reference.engine.load(issue)
            self.assertEqual(m.dates,market.dates[:c.T+1])
            self.assertEqual(c.schedule,contract.schedule)
            self.assertEqual(c.hedge_days,contract.hedge_days)
            self.assertEqual(c.pay_df,contract.pay_df)
            self.assertTrue(torch.equal(m._drift,market._drift[:c.T]))
            self.assertTrue(torch.equal(m._diffusion,market._diffusion[:c.T]))
            self.assertTrue(torch.equal(m.factor,market.factor))
            self.assertTrue(torch.equal(m.fee,market.fee))

    def test_provider(self):
        m,c=config.load(self.raw)
        request=pricing.request(m,c)
        row=dict(request_id=request["request_id"],face=10000,price=9890,model_version="test",
                 terms_verified=True,payment_dates_verified=True)
        def test(**fields):
            return pricing.price(m,c,method="hanyang_deeponet",provider=lambda _:dict(row,**fields))
        self.assertEqual(test()['premium'],98.9)
        for diff in (dict(request_id='oops'),dict(terms_verified=False),
                     dict(payment_dates_verified=False),dict(price=float('inf')),dict(face=0)):
            with self.assertRaises(ValueError):
                test(**diff)
        with self.assertRaises(ValueError):
            pricing.price(m,c,method="manual")
        self.raw['product']['schedule'][0]['amount']+=.1
        self.assertNotEqual(pricing.request(*config.load(self.raw))['request_id'],row['request_id'])

    def test_physical_forecast_removed_for_price(self):
        m,c=config.load(self.raw)
        self.raw['market']['mu']=[.5,-.5]
        mp,cp=config.load(self.raw)
        self.assertFalse(torch.equal(m._drift,mp._drift))
        self.assertEqual(pricing.price(m,c,paths=256),pricing.price(mp,cp,paths=256))
        self.raw['training']['lamda']=2
        with self.assertRaises(ValueError):
            config.load(self.raw)

    def test_empty_strategy(self):
        desk=Hedger(*reference.load('11690',arm='none'),strategy="none")
        self.assertEqual(desk.recommend(desk.next_date,desk.m.issue_closes)['order'],[0.,0.,0.])

    def test_evaluation_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            bundle=experiment.train(self.spec,base/'train',price_options=dict(paths=128),
                fit_options=dict(batch_paths=16,max_updates=1,validation_paths=32,
                                 calibration_paths=32,seeds=(42,43),validate_every=1))
            opts=dict(paths=8,outer_batch=4,output=base/'report',inner_paths=16,scenario_chunk=16)
            a=experiment.simulate(bundle,**opts)
            b=experiment.simulate(experiment.trained(self.spec,base/'train'),**opts)
            for arm in a:
                for key in a[arm]:
                    np.testing.assert_array_equal(a[arm][key],b[arm][key])
            self.assertTrue((base/'report'/'index.html').is_file())
            with self.assertRaises(ValueError):
                experiment.simulate(bundle,seed=77,**opts)
            block=next((base/'report'/'blocks').glob("*.npz"))
            block.write_bytes(b"broken")
            with self.assertRaises(ValueError):
                experiment.simulate(bundle,**opts)


if __name__=='__main__':
    unittest.main()
