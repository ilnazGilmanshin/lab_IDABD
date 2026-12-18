# библиотеки для таблиц, разделения выборки, нейросети (MLP), стандартизации и метрик качества
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score
# отключаем вывод предупреждений о сходимости алгоритма
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('360T-21.csv') 

# отделяем признаки (все столбцы кроме последнего) от целевого класса (последний столбец)
X = df.iloc[:, :-1]
y = df.iloc[:, -1] 

# делим данные на обучающую (65%) и тестовую (35%) выборки с сохранением баланса классов (stratify)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.35, 
    random_state=30, 
    stratify=y
)

# стандартизируем признаки (приводим к среднему 0 и дисперсии 1)
sc = StandardScaler()
X_train_scaled = sc.fit_transform(X_train)
X_test_scaled = sc.transform(X_test)

# создаём и обучаем нейросеть с одним скрытым слоем из 100 нейронов и начальной скоростью обучения 0.1
mlp = MLPClassifier(
    hidden_layer_sizes=(100,), 
    learning_rate_init=0.1,
    random_state=30,
    max_iter=1000 
)
mlp.fit(X_train_scaled, y_train)

# получаем предсказания на тестовой выборке и считаем средние метрики качества (Precision, Recall, F-score)
y_pred = mlp.predict(X_test_scaled)

print("Метрики")
print(f"Precision: {precision_score(y_test, y_pred, average='macro'):.3f}")
print(f"Recall:    {recall_score(y_test, y_pred, average='macro'):.3f}")
print(f"F-score:   {f1_score(y_test, y_pred, average='macro'):.3f}")
print("\nПредсказанные классы")
test_objects = ['Object_2_1.csv', 'Object_2_2.csv', 'Object_2_3.csv', 'Object_2_4.csv']

# загружаем новые объекты, масштабируем тем же скейлером и определяем их класс
for filename in test_objects:
    try:
        obj_df = pd.read_csv(filename)
        obj_scaled = sc.transform(obj_df)
        prediction = mlp.predict(obj_scaled)
        print(f"{filename}: {prediction[0]}")
    except FileNotFoundError:
        print(f"{filename}: Файл не найден")