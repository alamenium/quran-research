"""Execute a notebook top to bottom in the project's python3 kernel and save
the outputs in place (a minimal stand-in for `jupyter nbconvert --execute`,
using only nbformat + jupyter_client, which the venv already has).

    ./.venv/bin/python research/run_notebook.py reports/final_report/true_verse_analysis.ipynb
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from jupyter_client.manager import start_new_kernel


def run(path: Path, timeout: int = 3600):
    nb = nbformat.read(path, as_version=4)
    km, kc = start_new_kernel(kernel_name="python3", cwd=str(path.parent))
    try:
        for n, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            cell.outputs = []
            msg_id = kc.execute(cell.source)
            while True:
                msg = kc.get_iopub_msg(timeout=timeout)
                if msg["parent_header"].get("msg_id") != msg_id:
                    continue
                t, c = msg["msg_type"], msg["content"]
                if t == "status" and c["execution_state"] == "idle":
                    break
                if t == "stream":
                    cell.outputs.append(nbformat.v4.new_output("stream", name=c["name"], text=c["text"]))
                elif t in ("execute_result", "display_data"):
                    out = nbformat.v4.new_output(t, data=c["data"], metadata=c.get("metadata", {}))
                    if t == "execute_result":
                        out.execution_count = c.get("execution_count")
                    cell.outputs.append(out)
                elif t == "error":
                    cell.outputs.append(nbformat.v4.new_output("error", ename=c["ename"],
                                                               evalue=c["evalue"], traceback=c["traceback"]))
                    nbformat.write(nb, path)
                    raise RuntimeError(f"cell {n} failed: {c['ename']}: {c['evalue']}")
            reply = kc.get_shell_msg(timeout=timeout)
            cell.execution_count = reply["content"].get("execution_count")
            print(f"cell {n} ok", flush=True)
    finally:
        kc.stop_channels()
        km.shutdown_kernel(now=True)
    nbformat.write(nb, path)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
