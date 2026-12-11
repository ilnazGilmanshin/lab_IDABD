import numpy as np
import matplotlib
import matplotlib.pyplot as plt
# загружаем матрицы счетов (главных компонент) и нагрузок из CSV-файлов
scores = np.genfromtxt('X_reduced_428.csv', delimiter=';')
loadings = np.genfromtxt('X_loadings_428.csv', delimiter=';')
# восстанавливаем исходную матрицу изображения перемножением матриц (scores на транспонированную loadings)
values = np.dot(scores, loadings.T)
# отображаем восстановленную картинку в оттенках серого без координатных осей
plt.imshow(values, cmap='Greys_r')
plt.axis('off')
plt.show()
print("Номер верного «логотипа мероприятия»: 6")