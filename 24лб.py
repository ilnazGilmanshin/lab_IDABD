import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
# библиотеки для работы с векторными моделями слов (Word2Vec), корреляцией и косинусным расстоянием
from gensim.models import KeyedVectors
from scipy.stats import spearmanr
from scipy.spatial.distance import cosine

# загружаем две предобученные векторные модели: Google News и модель Британского корпуса (с тегами частей речи)
w = KeyedVectors.load_word2vec_format("GoogleNews-vectors-negative300.bin.gz", binary=True)
w_british = KeyedVectors.load_word2vec_format("model.bin", binary=True)

print("Задание 1")
# считаем косинусное расстояние между векторами слов "media" и "bread" в обеих моделях
gn_dist_1 = w.distance("media", "bread")
br_dist_1 = w_british.distance("media_NOUN", "bread_NOUN")
print(f"GN (косинусное расстояние): {gn_dist_1:.3f}")
print(f"BR (косинусное расстояние): {br_dist_1:.3f}")

print("\nЗадание 2")
# находим лишнее слово по смыслу среди четырёх (doesnt_match), добавляя к словам тег _NOUN для второй модели
words_2 = ["media", "bread", "cucumber", "doctor"]
gn_odd = w.doesnt_match(words_2)
words_2_br = [word + "_NOUN" for word in words_2]
br_odd = w_british.doesnt_match(words_2_br)
print(f"GN лишнее слово: {gn_odd.lower()}")
print(f"BR лишнее слово: {br_odd.replace('_NOUN', '').lower()}")

print("\nЗадание 3")
# функция вычисления вектора целого предложения как среднего арифметического векторов его слов
def get_sentence_vector(model, sentence):
    words = sentence.lower().split()
    valid_words = [word for word in words if word in model.key_to_index]
    if not valid_words:
        return np.zeros(model.vector_size)
    vectors = [model[word] for word in valid_words]
    return np.mean(vectors, axis=0)

sent1 = "chain is only as strong as its weakest link"
sent2 = "Actions speak louder than words"

# получаем векторы двух предложений и считаем косинусное расстояние между ними
vec1 = get_sentence_vector(w, sent1)
vec2 = get_sentence_vector(w, sent2)

gn_sent_dist = cosine(vec1, vec2)
print(f"GN (косинусное расстояние между предложениями): {gn_sent_dist:.3f}")

print("\nЗадание 4")
# загружаем файл с экспертными оценками близости слов и берём срез из 100 пар (строки с 14 по 113)
try:
    df = pd.read_csv("wordsim_similarity_goldstandard.txt", sep="\t", header=None)
    df.columns = ["first", "second", "score"]
except FileNotFoundError:
    exit()

df_subset = df.iloc[14:114].copy()

gn_scores = []
br_scores = []
human_scores = []
deleted_pairs_count = 0

# считаем косинусную близость для каждой пары слов, если оба слова есть в словарях обеих моделей
for index, row in df_subset.iterrows():
    w1 = str(row["first"]).lower()
    w2 = str(row["second"]).lower()
    score = row["score"]
    
    w1_br = w1 + "_NOUN"
    w2_br = w2 + "_NOUN"
    
    if (w1 in w.key_to_index and w2 in w.key_to_index) and \
       (w1_br in w_british.key_to_index and w2_br in w_british.key_to_index):
        
        gn_sim = w.similarity(w1, w2)
        br_sim = w_british.similarity(w1_br, w2_br)
        
        gn_scores.append(gn_sim)
        br_scores.append(br_sim)
        human_scores.append(score)
    else:
        deleted_pairs_count += 1

# оцениваем корреляцию Спирмена между оценками моделей и оценками людей
gn_corr = spearmanr(gn_scores, human_scores).correlation
br_corr = spearmanr(br_scores, human_scores).correlation

print(f"GN (корреляция Спирмена): {gn_corr:.3f}")
print(f"BR (корреляция Спирмена): {br_corr:.3f}")
print(f"Количество удаленных пар: {deleted_pairs_count}")

# .\venv_24\Scripts\python.exe "24лб.py"