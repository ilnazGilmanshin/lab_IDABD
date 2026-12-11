# библиотеки для работы с изображениями (OpenCV), базовых моделей и ансамблей (бэггинг, случайный лес, стекинг)
import os
import cv2
import numpy as np
from imutils import paths
from IPython.display import Image
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# функция извлечения и нормировки цветовой гистограммы изображения
def extract_histogram(image, bins=(8, 8, 8)):
    hist = cv2.calcHist([image], [0, 1, 2], None, bins, [0, 256, 0, 256, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten()

# загружаем картинки из папки train19, извлекаем гистограммы и достаём метки классов из имён файлов
imagePaths = sorted(list(paths.list_images('train19')))
trainData = []
labels = []

for (i, imagePath) in enumerate(imagePaths):
    image = cv2.imread(imagePath, 1)
    label = imagePath.split(os.path.sep)[-1].split(".")[0]
    hist = extract_histogram(image)
    trainData.append(hist)
    labels.append(label)

# переводим признаки в массив numpy, а классы кодируем числами (1 — cat, 0 — dog)
trainData = np.array(trainData)
Y = np.array([1 if x == 'cat' else 0 for x in labels])

# обучаем первую базовую модель — метод опорных векторов (SVC)
svm = SVC(C=1.19, random_state=288)
svm.fit(trainData, Y)

# обучаем вторую модель — бэггинг на 21 дереве решений
tree = DecisionTreeClassifier(
    criterion='entropy', 
    min_samples_leaf=10, 
    max_leaf_nodes=20, 
    random_state=288
)
bagging = BaggingClassifier(
    estimator=tree, 
    n_estimators=21, 
    random_state=288
)
bagging.fit(trainData, Y)

# обучаем третью модель — случайный лес из 21 дерева
forest = RandomForestClassifier(
    n_estimators=21, 
    criterion='entropy', 
    min_samples_leaf=10, 
    max_leaf_nodes=20, 
    random_state=288
)
forest.fit(trainData, Y)

# объединяем три базовые модели в стекинг, где финальные решения принимает логистическая регрессия
lr = LogisticRegression(solver='lbfgs', random_state=288)

base_estimators = [
    ('SVM', svm), 
    ('Bagging DT', bagging), 
    ('RandomForest', forest)
]

sclf = StackingClassifier(
    estimators=base_estimators, 
    final_estimator=lr, 
    cv=2
)
sclf.fit(trainData, Y)

# оцениваем долю правильных ответов ансамбля на обучающей выборке
accuracy = sclf.score(trainData, Y)
print(f"Доля правильной классификации (Accuracy): {accuracy:.2f}")

test_images = [
    'dog.1025.jpg', 
    'cat.1027.jpg', 
    'cat.1006.jpg', 
    'cat.1002.jpg'
]

# загружаем тестовые картинки, считаем их гистограммы и выводим вероятность класса 1 (cat)
print("Результаты предсказания (вероятность класса 1 - cat):")
for img_name in test_images:
    img_path = os.path.join('test', img_name)
    try:
        singleImage = cv2.imread(img_path)
        if singleImage is None:
            print(f"Файл {img_name} не найден по пути {img_path}")
            continue
            
        histt = extract_histogram(singleImage)
        histt2 = histt.reshape(1, -1)
        
        proba = sclf.predict_proba(histt2)
        
        print(f"{img_name}: {proba[0][1]:.3f}")
        
    except Exception as e:
        print(f"Ошибка при обработке {img_name}: {e}")