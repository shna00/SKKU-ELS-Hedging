"""가격팀과 주고받는 단위, 별도 실험과 재실행에 대한 경계 조건."""
from copy import deepcopy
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

    def test_quote_request_normalization(self):
        for change in (None, [.50, -.50]):
            for at_issue in (True, False):
                raw = deepcopy(self.raw)
                if at_issue:
                    raw['market']['mu'] = change
                else:
                    raw['forecast'] = [dict(as_of='2026-01-05', from_date='2026-01-08',
                                            mu=change, sigma=[.25, .32])]
                m, c = config.load(raw)
                saved = deepcopy(m.snapshot)
                req = pricing.request(m, c)
                self.assertTrue(all('mu' not in r for r in req['market']['forecast']))
                self.assertEqual(req, pricing.request(*config.risk_neutral(m, c)))
                if not at_issue:
                    self.assertEqual(req['market']['forecast'][0]['sigma'], [.25, .32])
                reply = dict(request_id=req['request_id'], model_version='sample-1',
                             price=991.2, face=1000, terms_verified=True, payment_dates_verified=True)
                result = pricing.price(m, c, method='hanyang_deeponet', provider=lambda _: reply)
                self.assertAlmostEqual(result['premium'], 99.12)
                self.assertEqual(m.snapshot, saved)

    def test_invalid_external_quote(self):
        m,c=config.load(self.raw)
        base = dict(request_id=pricing.request(m,c)['request_id'], model_version='sample-1',
                    price=991.2, face=1000, terms_verified=True, payment_dates_verified=True)
        def quote(**changes):
            return pricing.price(m,c,method='hanyang_deeponet',provider=lambda _: dict(base,**changes))
        for diff in (dict(face=True),dict(price=True),dict(price=None),dict(price=10**500),
                     dict(price=1e308,face=1e-200),dict(price=1e-280,face=1e308),
                     dict(model_version='   '),dict(model_version=True)):
            with self.assertRaises(ValueError):
                quote(**diff)
        self.assertEqual(quote(price=1e308,face=1e308)['premium'],100.)
        with self.assertRaises(ValueError):
            pricing.price(m,c,method='manual',initial_premium=True)

    def test_quote_provider_cannot_change_reference(self):
        m,c=config.load(self.raw)
        before=pricing.request(m,c)
        def bad_provider(req):
            req['terms'].clear()
            req['request_id']='edited'
            return dict(request_id=req['request_id'], price=991.2,face=1000,model_version='changed',
                        terms_verified=True,payment_dates_verified=True)
        with self.assertRaises(ValueError):
            pricing.price(m,c,method='hanyang_deeponet',provider=bad_provider)
        self.assertEqual(pricing.request(m,c),before)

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
