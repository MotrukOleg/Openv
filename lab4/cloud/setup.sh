#!/usr/bin/env bash
# Готує GPU-інстанс vast.ai: залежності, VOC 2007, модель EdgeBoxes, тести. Повторний запуск пропускає вже зроблене.
set -euo pipefail
touch ~/.no_auto_tmux  # vast.ai інакше загортає кожен SSH-вхід у власний tmux
[ -f /venv/main/bin/activate ] && source /venv/main/bin/activate  # у шаблоні PyTorch від vast.ai torch лежить тут
CODE=/workspace/lab4
DATA=$CODE/data
cd "$CODE"

echo "== GPU"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "vCPU: $(nproc), RAM: $(free -g | awk '/Mem/ {print $2}') ГБ, диск /workspace: $(df -h /workspace | awk 'NR==2 {print $4}') вільно"

echo "== Пакети"
if ! command -v tmux >/dev/null || ! command -v curl >/dev/null; then
    apt-get update -qq && apt-get install -y -qq tmux curl >/dev/null
fi
pip uninstall -y -q opencv-python opencv-python-headless opencv-contrib-python 2>/dev/null || true
pip install -q opencv-contrib-python-headless scikit-learn pandas matplotlib nbclient nbformat ipykernel joblib
python -m ipykernel install --user --name python3 >/dev/null
python -c "import torch, torchvision, cv2; cv2.ximgproc.createStructuredEdgeDetection; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'opencv', cv2.__version__)"

echo "== VOC 2007 + 2012"
mkdir -p "$DATA"
fetch() {  # основний сервер VOC, а якщо він лежить, відоме дзеркало
    local year=$1 name=$2
    [ -f "$DATA/$name" ] && return 0
    for url in "http://host.robots.ox.ac.uk/pascal/VOC/voc$year/$name" "https://pjreddie.com/media/files/$name"; do
        if curl -fL --retry 3 --connect-timeout 30 -C - -o "$DATA/$name.part" "$url"; then
            mv "$DATA/$name.part" "$DATA/$name"
            return 0
        fi
        rm -f "$DATA/$name.part"
    done
    echo "Не вдалося завантажити $name"
    exit 1
}
if [ ! -d "$DATA/VOCdevkit/VOC2007/JPEGImages" ]; then
    fetch 2007 VOCtrainval_06-Nov-2007.tar
    fetch 2007 VOCtest_06-Nov-2007.tar
    tar -xf "$DATA/VOCtrainval_06-Nov-2007.tar" -C "$DATA" && tar -xf "$DATA/VOCtest_06-Nov-2007.tar" -C "$DATA"
    rm -f "$DATA"/VOC*2007.tar
fi
if [ ! -d "$DATA/VOCdevkit/VOC2012/JPEGImages" ]; then
    fetch 2012 VOCtrainval_11-May-2012.tar
    tar -xf "$DATA/VOCtrainval_11-May-2012.tar" -C "$DATA"
    rm -f "$DATA/VOCtrainval_11-May-2012.tar"
fi
echo "VOC 2007: $(ls "$DATA/VOCdevkit/VOC2007/JPEGImages" | wc -l) зображень (має бути 9963)"
echo "VOC 2012 trainval: $(wc -l < "$DATA/VOCdevkit/VOC2012/ImageSets/Main/trainval.txt") (має бути 11540)"

echo "== EdgeBoxes"
mkdir -p "$DATA/edgebox"
[ -f "$DATA/edgebox/model.yml.gz" ] || curl -fL --retry 5 -o "$DATA/edgebox/model.yml.gz" \
    https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/cv/ximgproc/model.yml.gz

echo "== Автозупинка"
bash "$CODE/cloud/stop_self.sh" --check || true

echo "== Тести"
python test_deepid.py 2>&1 | tail -n 3
python test_pipeline.py 2>&1 | tail -n 3
echo "== Готово"
