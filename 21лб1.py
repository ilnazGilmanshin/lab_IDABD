# библиотеки для таблиц, графиков, разделения выборки, стандартизации, нейросети (MLP) и метрик качества
import pandas as pd
import matplotlib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score

df = pd.read_csv('360T-21.csv')

# строим гистограмму распределения классов в целевом столбце
plt.hist(df['class'],bins = 2)

# делим данные на обучающую (70%) и тестовую (30%) выборки с сохранением пропорций классов (stratify)
X_train, X_test, y_train, y_test = train_test_split(df.iloc[:,:-1], df.iloc[:,-1], 
                                                    test_size=0.3, random_state=65, stratify = df.iloc[:,-1])

# стандартизируем признаки (приводим к среднему 0 и дисперсии 1) для корректной работы нейросети
sc = StandardScaler()
X_train_scaled = sc.fit_transform(X_train)
X_test_scaled = sc.transform(X_test)

# создаём и обучаем многослойный перцептрон (нейросеть с двумя скрытыми слоями на 31 и 10 нейронов)
mlp = MLPClassifier(random_state=65, 
                    hidden_layer_sizes=(31,10), 
                    activation='logistic', 
                    max_iter=1000, 
                   )
mlp.fit(X_train_scaled, y_train)

# строим график кривой потерь (как уменьшалась ошибка модели в процессе обучения)
plt.plot(mlp.loss_curve_)

# делаем предсказания на тестовой выборке и выводим отчёт с метриками качества
y_mlp_pred = mlp.predict(X_test_scaled)
y_mlp_pred
print(classification_report(y_test, y_mlp_pred, digits=3))
X_test.head()

print("\nМетрики")
print(f"Precision (macro avg): {precision_score(y_test, y_mlp_pred, average='macro'):.3f}")
print(f"Recall (macro avg):    {recall_score(y_test, y_mlp_pred, average='macro'):.3f}")
print(f"F-score (macro avg):   {f1_score(y_test, y_mlp_pred, average='macro'):.3f}")
print("\nПредсказанные классы")
test_objects = ['Object_1_1.csv', 'Object_1_2.csv', 'Object_1_3.csv', 'Object_1_4.csv']

# загружаем новые объекты из отдельных файлов, масштабируем тем же скейлером и предсказываем класс
for filename in test_objects:
    try:
        obj_df = pd.read_csv(filename)
        
        obj_scaled = sc.transform(obj_df)
        
        prediction = mlp.predict(obj_scaled)
        
        print(f"{filename}: {prediction[0]}")
    except FileNotFoundError:
        print(f"{filename}: Файл не найден")