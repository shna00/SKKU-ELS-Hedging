"""대표 상품의 일정·최초 발행시장으로 신규 실험용 YAML을 만듭니다.

실제 계약에만 포함한 자료의 출처, 분석 메모 등은 원본 JSON에서 확인합니다.
날짜 수를 맞추기 위해 원래 후행에 붙였던 미거래일은 최종 평가일 뒤에서 자릅니다.
"""
from pathlib import Path
import argparse

import yaml
import torch
from els import config, engine
from els.metrics import read


def export(directory):
    raw=read(engine.SNAPSHOT)
    directory.mkdir(exist_ok=True,parents=True)
    for issue,terms in raw["issues"].items():
        inputs=raw["markets"][issue]
        m,c=engine.load(issue)
        n=c.T+1
        spec=dict(product={"name":issue,"currency":"KRW","notional":100,
                           **{k:terms[k] for k in ("isin","issue_date","reference_prices",
                                "reference_date","schedule","annual_coupon","ki_barrier")}},
                  market={**{k:inputs[k] for k in ("assets","issue_closes","sigma","corr","q")},
                          "zero_curve":{"tenors":inputs["curve_times"],
                                        "log_discounts":inputs["curve_log_discounts"]}},
                  trading=dict(execution="same_close",proportional_cost_bps=3.,position_limit=48),
                  training={"lambda":1.15},
                  calendar={k:inputs[k][:n] for k in ("dates","hedge_days","open_masks")})
        path=directory/f"{issue}.yaml"
        if path.exists():
            raise FileExistsError("기존 설정 보호를 위해 새 출력 폴더를 사용하세요.")
        path.write_text("# "+terms['issuer']+" "+issue+"회. 금액은 액면 100 기준입니다.\n"+
                        "# 지급액이 명시된 회차에는 연쿠폰을 다시 더하지 않습니다.\n"+
                        yaml.safe_dump(spec,sort_keys=False,allow_unicode=True),encoding="utf8")
        mm,cc=config.load(path)
        assert (cc.schedule,cc.initial_hit,cc.hedge_days,cc.pay_df,cc.monitor_assets)==(
            c.schedule,c.initial_hit,c.hedge_days,c.pay_df,c.monitor_assets)
        assert mm.dates==m.dates[:n] and torch.equal(mm.discount,m.discount[:n])
        assert torch.equal(mm._drift,m._drift[:n-1]) and torch.equal(mm.factor,m.factor)
        print(issue,c.T,"일 검증 완료")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    export(p.parse_args().output)
