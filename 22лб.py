# библиотеки для таблиц, разделения выборки, метрики F1 и градиентного бустинга XGBoost
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('titanic.csv')

# достаём титул (Mr, Mrs, Miss и др.) из имени пассажира и объединяем редкие варианты
df['Title'] = df['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
df['Title'] = df['Title'].replace(['Mlle', 'Ms'], 'Miss')
df['Title'] = df['Title'].replace(['Mme'], 'Mrs')
df['Title'] = df['Title'].replace(['Dr', 'Major', 'Lady', 'Countess', 'Jonkheer', 'Col', 'Rev', 'Capt', 'Sir', 'Don'], 'Other')

# заполняем пропуски в возрасте средним значением для каждого титула
age_means = {'Master': 5, 'Miss': 22, 'Mr': 33, 'Mrs': 36, 'Other': 46}
for title, mean_age in age_means.items():
    df.loc[(df['Title'] == title) & (df['Age'].isnull()), 'Age'] = mean_age

# заполняем оставшиеся пропуски медианой или самым частым значением
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Fare'] = df['Fare'].fillna(df['Fare'].median())
df['Embarked'] = df['Embarked'].fillna('S')

# создаём новые признаки (размер семьи и флаг одинокого пассажира) и кодируем текст в числа
df['Family_Size'] = df['SibSp'] + df['Parch'] + 1
df['IsAlone'] = (df['Family_Size'] == 1).astype(int)
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})
df['Title'] = df['Title'].map({'Mr': 0, 'Mrs': 1, 'Miss': 2, 'Master': 3, 'Other': 4})

# отбираем нужные признаки и делим данные на обучающую (80%) и тестовую (20%) выборки
features = ['Title', 'Pclass', 'Sex', 'Age', 'Fare', 'Family_Size', 'IsAlone', 'Embarked']
X = df[features]
y = df['Survived']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# создаём и обучаем модель градиентного бустинга XGBoost на 1000 деревьях
model = xgb.XGBClassifier(
    n_estimators=1000,       
    max_depth=6,            
    learning_rate=0.01,     
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric='logloss'
)
model.fit(X_train, y_train)

# оцениваем качество модели на тесте по метрике F1-score
y_pred = model.predict(X_test)
f1 = f1_score(y_test, y_pred)
print(f"F1-score на тестовом наборе: {f1:.2f} ")

# загружаем отложенный набор данных и чистим байтовые префиксы b'...' в строках
df_res = pd.read_csv('DL_Task_3_Titain_reserved.csv')
for col in ['sex', 'embarked']:
    df_res[col] = df_res[col].astype(str).str.replace("b'", "").str.replace("'", "")

# повторяем всю ту же предобработку признаков и заполнение пропусков для новых пассажиров
df_res['Title'] = df_res['name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
df_res['Title'] = df_res['Title'].replace(['Mlle', 'Ms'], 'Miss')
df_res['Title'] = df_res['Title'].replace(['Mme'], 'Mrs')
df_res['Title'] = df_res['Title'].replace(['Dr', 'Major', 'Lady', 'Countess', 'Jonkheer', 'Col', 'Rev', 'Capt', 'Sir', 'Don'], 'Other')

df_res['Age'] = df_res['age']
for title, mean_age in age_means.items():
    df_res.loc[(df_res['Title'] == title) & (df_res['Age'].isnull()), 'Age'] = mean_age

df_res['Age'] = df_res['Age'].fillna(df['Age'].median())
df_res['Fare'] = df_res['fare'].fillna(df['Fare'].median())
df_res['Family_Size'] = df_res['sibsp'] + df_res['parch'] + 1
df_res['IsAlone'] = (df_res['Family_Size'] == 1).astype(int)
df_res['Sex'] = df_res['sex'].map({'male': 0, 'female': 1})
df_res['Embarked'] = df_res['embarked'].replace('Unknown', 'S').map({'S': 0, 'C': 1, 'Q': 2})
df_res['Title'] = df_res['Title'].map({'Mr': 0, 'Mrs': 1, 'Miss': 2, 'Master': 3, 'Other': 4})

# собираем итоговую таблицу признаков в том же порядке, что при обучении, и предсказываем выживание
df_res_features = pd.DataFrame({
    'Title': df_res['Title'],
    'Pclass': df_res['pclass'],
    'Sex': df_res['Sex'],
    'Age': df_res['Age'],
    'Fare': df_res['Fare'],
    'Family_Size': df_res['Family_Size'],
    'IsAlone': df_res['IsAlone'],
    'Embarked': df_res['Embarked']
})
df_res_features = df_res_features.fillna(0)
res_pred_labels = model.predict(df_res_features)
final_list = [int(x) for x in res_pred_labels]

print("Предсказанные метки")
print(final_list)