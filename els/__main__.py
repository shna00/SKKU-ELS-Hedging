"""python -m els --help 로 시작합니다. 기본 장치는 CPU입니다."""
import argparse
from pathlib import Path
import json
import torch

from . import config, pricing, experiment, reference
from .metrics import read, save_json


def show(row):
    print(json.dumps(row, ensure_ascii=False, indent=2, allow_nan=False))


def main():
    ap=argparse.ArgumentParser(description="발행 계약별 ELS 헤지 학습·교정·모의평가")
    commands=ap.add_subparsers(dest="task",required=True)
    for name, desc in (("price","초기 자본 산출"),("request","가격팀 전달용 요청 JSON"),
                       ("train","앵커 및 잔차망 학습"),("evaluate","같은 경로에서 세 전략 평가"),
                       ("daily","일별 제안 및 체결 기록"),("demo","짧은 교육용 전 과정 실행")):
        p=commands.add_parser(name,help=desc)
        p.add_argument("spec",type=Path,help="계약·시장 YAML")
        p.add_argument("--device",default="cpu",help="cpu 또는 cuda:0")
        if name in ("train","evaluate","daily","demo"):
            p.add_argument("--model",type=Path,required=True,help="학습 결과 폴더")
        if name in ("evaluate","demo","request"):
            p.add_argument("--output",type=Path,required=True)
        if name in ("price","train"):
            g=p.add_mutually_exclusive_group()
            g.add_argument("--premium",type=float)
            g.add_argument("--quote",type=Path)
            p.add_argument("--price-paths",type=int,default=262144)
        if name=="train":
            p.add_argument("--batch",type=int,default=8192)
            p.add_argument("--updates",type=int,default=10000)
            p.add_argument("--validation",type=int,default=65536)
            p.add_argument("--calibration",type=int,default=65536)
        if name in ("evaluate","daily"):
            p.add_argument("--inner",type=int,default=8192)
            p.add_argument("--chunk",type=int,default=2048)
            p.add_argument("--q",type=int,default=2)
        if name=="evaluate":
            p.add_argument("--paths",type=int,default=1000)
            p.add_argument("--outer",type=int,default=16)
            p.add_argument("--stream",default="test")
            p.add_argument("--parents-only",action="store_true")
        if name=="daily":
            p.add_argument("--account",required=True,type=Path)
            p.add_argument("--observation",required=True,type=Path)
            p.add_argument("--strategy",choices=("none","ens","weighted"),default="weighted")
    args=ap.parse_args()
    torch.set_float32_matmul_precision("highest")
    if args.device=="cpu":
        torch.set_num_threads(min(torch.get_num_threads(),4))
    spec,device=args.spec,args.device
    if args.task=="request":
        m,c=config.load(spec,device)  # 발행 시 위험중립 변환은 pricing.request에서 공통 처리
        if args.output.exists():
            raise FileExistsError("기존 요청을 보존하도록 새 파일명을 지정하세요.")
        save_json(args.output,pricing.request(m,c))
        return
    if args.task in ("price","train"):
        opts=dict(paths=args.price_paths)
        if args.premium is not None:
            opts=dict(method="manual",initial_premium=args.premium)
        elif args.quote:
            opts=dict(method="hanyang_deeponet",provider=lambda request:read(args.quote))
        if args.task=="price":
            return show(pricing.price(*config.load(spec,device),**opts))
        def progress(phase,**info):
            print(phase, info["step"], "/", info["total"], flush=True)
        experiment.train(spec,args.model,device=device,price_options=opts,
                         fit_options=dict(batch_paths=args.batch,max_updates=args.updates,
                                          validation_paths=args.validation,calibration_paths=args.calibration),
                         callback=progress)
        return show(read(args.model/"issuance_price.json"))
    if args.task=="daily":
        from .hedging import Hedger
        desk=Hedger.trained(spec,args.model,device,strategy=args.strategy,inner_paths=args.inner,
                            query_batch=args.q,scenario_chunk=args.chunk)
        if args.account.exists():
            desk.restore(args.account)
        obs=read(args.observation)
        if "settle" in obs:
            if set(obs)!={"settle"}:
                raise ValueError("지급 확인 파일에는 settle만 입력하세요.")
            result=dict(payment_day_balance=desk.settle(obs["settle"]))
        else:
            if set(obs)-{"date","closes","update","execution","simulate_fill"}:
                raise ValueError("일별 입력 필드를 확인하세요.")
            row=desk.recommend(obs["date"],obs["closes"],update=obs.get("update"))
            if "execution" in obs:
                if "simulate_fill" in obs:
                    raise ValueError("모의 체결과 실제 체결 중 하나만 입력하세요.")
                result=desk.record_execution(**obs["execution"])
            elif obs.get("simulate_fill") is True:
                result=desk.accept_simulated()
            else:
                return show(row)  # 조회만 한 경우에는 장부를 갱신하지 않습니다.
        desk.save(args.account)
        return show(result)
    if args.task=="demo":
        print("교육 예제입니다. 두 번만 갱신하므로 성능 비교에 사용하지 마세요.")
        bundle=experiment.train(spec,args.model,device=device,price_options=dict(paths=2048),
             fit_options=dict(batch_paths=32,max_updates=2,validation_paths=64,
                              calibration_paths=64,validate_every=1))
        experiment.simulate(bundle,paths=16,outer_batch=16,inner_paths=64,query_batch=8,
                            scenario_chunk=64,output=args.output,stream="lesson")
    else:
        bundle=experiment.trained(spec,args.model,device)
        arms=("none","ens") if args.parents_only else ("none","ens","weighted")
        experiment.simulate(bundle,paths=args.paths,outer_batch=args.outer,inner_paths=args.inner,
                            query_batch=args.q,scenario_chunk=args.chunk,stream=args.stream,
                            output=args.output,strategies=arms,
                            progress=lambda n,total:print(n,"/",total,flush=True))
    print((args.output/"index.html").resolve())


if __name__=="__main__":
    main()
