"""Завантажує навчені ваги з GitHub Release.

python download_weights.py            # лише найкраща модель, GoogLeNet + def-pooling (33 МБ)
python download_weights.py --all      # усі 8 чекпоінтів (~1,2 ГБ)

Файли кладуться в checkpoints/ під тими назвами, які чекає lab4.ipynb (STORE = "." за замовчуванням),
тож ноутбук візьме їх замість навчання. В Release назви латинські: GitHub псує кирилицю в назвах файлів.
"""
import argparse
import os
import urllib.request

URL = "https://github.com/MotrukOleg/Openv/releases/download/lab4-weights/"
WEIGHTS = {   # назва в Release: назва, яку чекає ноутбук
    "googlenet_def.pt": "GoogLeNet_and_def-pooling.pt",
    "googlenet_def_p0.pt": "GoogLeNet_and_def-pooling_P__0.pt",
    "googlenet.pt": "GoogLeNet.pt",
    "alexnet_def.pt": "Def-pooling.pt",
    "alexnet_def_p0.pt": "Def-pooling_P__0.pt",
    "alexnet_def_hinge.pt": "Def-pooling_hinge.pt",
    "alexnet_no_def.pt": "Без_def-pooling.pt",
    "rejector.pt": "rejector.pt",
}
BEST = "googlenet_def.pt"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="завантажити всі 8 чекпоінтів, а не лише найкращий")
    parser.add_argument("--dest", default="checkpoints", help="куди класти файли (за замовчуванням checkpoints/)")
    args = parser.parse_args()
    os.makedirs(args.dest, exist_ok=True)
    for asset, name in WEIGHTS.items():
        if not args.all and asset != BEST:
            continue
        path = os.path.join(args.dest, name)
        if os.path.exists(path):
            print("вже є", path)
            continue
        print("завантажую", asset, "→", path)
        urllib.request.urlretrieve(URL + asset, path + ".part")
        os.replace(path + ".part", path)


if __name__ == "__main__":
    main()
