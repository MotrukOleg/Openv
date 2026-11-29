"""Виконує lab4.ipynb на поді: зберігає ноутбук після кожної комірки, після збою пробує ще раз (кеші й чекпоінти продовжать роботу)."""
import os
import sys
import time
import traceback

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(CODE, "lab4.ipynb")
LOG = os.path.join(os.environ.get("LAB4_STORE", CODE), "run_log.txt")
ATTEMPTS = 3


def log(text):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    failed_cells = []
    for attempt in range(1, ATTEMPTS + 1):
        nb = nbformat.read(NB, as_version=4)
        code_cells = [i for i, c in enumerate(nb.cells) if c.cell_type == "code"]
        t_cell = [time.time()]

        def on_cell_start(cell, cell_index):
            if cell_index not in code_cells:  # nbclient викликає хуки і для markdown-клітинок
                return
            t_cell[0] = time.time()
            log(f"cell {code_cells.index(cell_index) + 1}/{len(code_cells)} started")

        def on_cell_executed(cell, cell_index, execute_reply):
            if cell_index not in code_cells:
                return
            nbformat.write(nb, NB)
            log(f"cell {code_cells.index(cell_index) + 1}/{len(code_cells)} done in {(time.time() - t_cell[0]) / 60:.1f} min, "
                f"status {execute_reply['content']['status']}")

        log(f"attempt {attempt} started")
        client = NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": CODE}},
                                on_cell_start=on_cell_start, on_cell_executed=on_cell_executed)
        try:
            client.execute()
            nbformat.write(nb, NB)
            log("notebook finished")
            return 0
        except CellExecutionError as e:
            nbformat.write(nb, NB)
            log("cell error: " + str(e).strip().splitlines()[-1][:300])
            failed_cells.append(str(e).splitlines()[0])
            if len(failed_cells) >= 2 and failed_cells[-1] == failed_cells[-2]:
                log("same failure twice, stopping")
                return 1
        except Exception:
            log("runner error: " + traceback.format_exc().strip().splitlines()[-1][:300])
    log("giving up")
    return 1


if __name__ == "__main__":
    sys.exit(main())
