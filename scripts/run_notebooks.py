"""교육 노트북을 독립된 현재 Python 커널에서 다시 실행하고 새 폴더에 사본을 저장합니다."""
from pathlib import Path
import argparse
import json
import os
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"results"/"notebooks")
    p.add_argument("--only",nargs="+",help="예시 --only 02 07")
    args=p.parse_args()
    out=args.output.resolve()
    out.mkdir(exist_ok=True,parents=True)
    summary={}
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        kernel=root/"kernels"/"els-transfer"
        kernel.mkdir(parents=True)
        spec=dict(argv=[sys.executable,"-B","-m","ipykernel_launcher","-f","{connection_file}"],
                  display_name="ELS transfer",language="python")
        (kernel/"kernel.json").write_text(json.dumps(spec),encoding="utf-8")
        os.environ.update(JUPYTER_PATH=str(root),MPLBACKEND="Agg",PYTHONDONTWRITEBYTECODE="1",
            JUPYTER_RUNTIME_DIR=str(root/"jupyter"),IPYTHONDIR=str(root/"ipython"),
            MPLCONFIGDIR=str(root/"mpl"),JUPYTER_CONFIG_DIR=str(root/"config"),
            PYTHONUTF8="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
        if sys.platform == "win32":
            import asyncio
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        import nbformat
        from nbclient import NotebookClient
        for f in sorted((ROOT/"notebooks").glob("*.ipynb")):
            if args.only and f.name[:2] not in args.only:
                continue
            book=nbformat.read(f,as_version=4)
            start=time.perf_counter()
            run=NotebookClient(book,timeout=180,kernel_name="els-transfer",
                        resources={"metadata":{"path":str(f.parent)}})
            run.execute()
            nbformat.validate(book)
            cells=[cell for cell in book.cells if cell.cell_type=="code"]
            assert all(cell.execution_count for cell in cells)
            nbformat.write(book,out/f.name)
            summary[f.name]=dict(seconds=round(time.perf_counter()-start,2),cells=len(cells),passed=True)
            print(f.name,summary[f.name],flush=True)
            (out/"executions.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    if not summary:
        raise ValueError("실행할 노트북이 없습니다.")


if __name__=="__main__":
    main()
