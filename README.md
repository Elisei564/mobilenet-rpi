# MobileNet на Raspberry Pi

Классификация изображений с USB-камеры нейросетью **MobileNet V1** (квантованная, формат TFLite) на Raspberry Pi.

## Что делает программа
Берёт кадры с камеры, приводит их к размеру 224×224, прогоняет через MobileNet и показывает в окне три наиболее вероятных класса ImageNet и текущий FPS.

## Требования
- Raspberry Pi с Raspberry Pi OS, Python 3
- USB-камера (`/dev/video0`)
- Интернет и `sudo` для первой установки

## Установка
```bash
git clone <ссылка-на-репозиторий>
cd mobilenet-rpi
bash setup.sh
```
Скрипт ставит OpenCV и NumPy, создаёт виртуальное окружение `venv`, устанавливает `tflite-runtime` (или `ai-edge-litert`), скачивает модель и метки ImageNet в папку `models/`.

## Запуск
```bash
./venv/bin/python classify.py                 # камера и окно, выход - Esc
./venv/bin/python classify.py --headless      # без окна, вывод в консоль
./venv/bin/python classify.py --image foto.jpg
./venv/bin/python classify.py --camera 1      # другая камера
```

## Структура
- `classify.py` - основная программа
- `setup.sh` - установка зависимостей и загрузка модели
- `models/` - модель и метки (скачиваются скриптом, в git не хранятся)

## Как работает MobileNet
Сеть построена на раздельных свёртках (depthwise separable convolution): сначала одна свёртка 3×3 на каждый канал, затем свёртка 1×1 для объединения каналов. Это резко сокращает число вычислений по сравнению с обычной свёрткой, поэтому сеть подходит для маломощных устройств.

## Возможные проблемы
- `tflite-runtime` не ставится: нет сборки под вашу версию Python. Используйте `pip install ai-edge-litert`.
- `Камера не открылась`: проверьте индекс камеры (`--camera 1`) и подключение.
- Нет файла меток: выполните `wget -O models/labels.txt https://storage.googleapis.com/download.tensorflow.org/data/ImageNetLabels.txt`.

## Результаты
_Добавьте скриншоты и измеренный FPS._
