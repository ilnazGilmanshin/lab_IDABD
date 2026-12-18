import os
import sys
import warnings
import contextlib
import io
# глушим предупреждения, логи TensorFlow и лишний консольный вывод при импорте библиотек
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)
with contextlib.redirect_stdout(io.StringIO()):
    import tensorflow as tf
import cv2
import numpy as np
# подключаем локальную папку Mask_RCNN и импортируем модули нейросети
sys.path.append(os.path.join(os.getcwd(), "Mask_RCNN"))
with contextlib.redirect_stdout(io.StringIO()):
    from mrcnn.config import Config
    import mrcnn.model as modellib
    from mrcnn import visualize

# задаём конфигурацию нейросети: 81 класс (80 из датасета COCO + фон BG) и порог уверенности 0.5
class MaskRCNNConfig(Config):
    NAME = "coco_pretrained_model_config"
    GPU_COUNT = 1
    IMAGES_PER_GPU = 1
    DETECTION_MIN_CONFIDENCE = 0.5
    NUM_CLASSES = 81

CLASS_NAMES = ['BG', 'person', 'bicycle', 'car', 'motorcycle', 'airplane',
               'bus', 'train', 'truck', 'boat', 'traffic light',
               'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird',
               'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear',
               'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie',
               'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
               'kite', 'baseball bat', 'baseball glove', 'skateboard',
               'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
               'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
               'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
               'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed',
               'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote',
               'keyboard', 'cell phone', 'microwave', 'oven', 'toaster',
               'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors',
               'teddy bear', 'hair drier', 'toothbrush']

# создаём модель Mask R-CNN в режиме предсказания (inference) и загружаем готовые веса COCO
with contextlib.redirect_stdout(io.StringIO()):
    model = modellib.MaskRCNN(mode="inference", model_dir=os.getcwd(), config=MaskRCNNConfig())
    model.load_weights("mask_rcnn_coco.h5", by_name=True)

image_path = "image.jpg"
image = cv2.imread(image_path)
if image is None:
    exit()

# переводим изображение из формата BGR (OpenCV) в стандартный RGB и запускаем поиск объектов
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

with contextlib.redirect_stdout(io.StringIO()):
    r = model.detect([image], verbose=0)[0]

# считаем площадь (количество пикселей) маски каждого найденного объекта
areas = []
for i in range(r['masks'].shape[-1]):
    mask_area = np.sum(r['masks'][:, :, i])
    areas.append(mask_area)

if len(areas) == 0:
    exit()

# находим индекс самого крупного объекта по площади маски
max_idx = np.argmax(areas)

# достаём вероятность, название класса, долю от общей площади кадра и координаты рамки (bounding box)
score = r['scores'][max_idx]
class_id = r['class_ids'][max_idx]
class_name = CLASS_NAMES[class_id]

image_area = image.shape[0] * image.shape[1]
object_ratio = areas[max_idx] / image_area

y1, x1, y2, x2 = r['rois'][max_idx]
width = x2 - x1
height = y2 - y1

print(f"1. Вероятность класса: {score:.3f}")
print(f"2. Доля площади: {object_ratio:.3f}")
print(f"3. Метка класса: {class_name.lower().replace(' ', '')}")
print(f"4. Границы (x1, y1, ширина, высота): {x1}, {y1}, {width}, {height}")

# .\venv\Scripts\python.exe "23лб.py"