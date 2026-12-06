"""Run tools/bench_matmul.py on a Modal GPU.

python3 modal/bench_matmul.py -- --tokens 2208
"""

from __future__ import annotations

import sys

import modal

app = modal.App("sightline-bench")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.13.0", extra_index_url="https://download.pytorch.org/whl/cu130")
    .add_local_file("tools/bench_matmul.py", "/root/local_bench.py")
)


@app.function(image=image, gpu="A10G", timeout=600)
def run(args: list[str]) -> str:
    import io
    import sys
    from contextlib import redirect_stdout

    sys.path.insert(0, "/root")
    import local_bench

    buffer = io.StringIO()
    sys.argv = ["bench_matmul.py", *args]
    with redirect_stdout(buffer):
        local_bench.main()
    return buffer.getvalue()


def main() -> int:
    argv = sys.argv[1:]
    if argv and argv[0] == "--":
        argv = argv[1:]
    with app.run():
        print(run.remote(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
