from sklearn import datasets
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn import metrics


wine = datasets.load_wine()

X = wine.data
y = wine.target
target_names = wine.target_names

# (80:20)으로 분할
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2, random_state=42)

#KNN 모델을 생성하고 훈련
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

#테스트 데이터로 예측하고 정확도 계산
y_pred = knn.predict(X_test)
scores = metrics.accuracy_score(y_test, y_pred)

#예측 아예 새로운 데이터 넣기
# 새로운 와인 데이터 (13개의 특성)
# 순서: alcohol, malic_acid, ash, alcalinity_of_ash, magnesium, total_phenols, flavanoids, nonflavanoid_phenols, proanthocyanins, color_intensity, hue, od280/od315_of_diluted_wines, proline
new_x = [
    [13.0, 2.0, 2.5, 18.0, 100.0, 2.5, 2.5, 0.3, 1.5, 5.0, 1.0, 3.0, 800.0], # Class 0 like
    [11.0, 3.0, 2.8, 20.0, 80.0, 3.0, 2.5, 0.3, 1.5, 5.0, 1.0, 3.0, 800.0], # Class 0 like
    [14.5, 1.5, 2.3, 17.0, 110.0, 3.0, 3.2, 0.2, 1.8, 6.0, 1.2, 3.5, 1200.0], # Class 0 like
    [12.0, 4.0, 2.2, 22.0, 90.0, 2.0, 1.0, 0.4, 0.8, 4.0, 0.8, 2.0, 500.0], # Class 1 like
    [13.5, 1.9, 2.6, 19.5, 95.0, 2.8, 2.8, 0.25, 1.7, 5.5, 1.1, 3.2, 900.0], # Class 0 like
    [12.5, 3.5, 2.3, 21.0, 105.0, 1.8, 0.9, 0.5, 0.7, 3.8, 0.7, 1.9, 450.0], # Class 1 like
    [13.8, 1.0, 2.1, 16.0, 88.0, 3.1, 3.5, 0.2, 2.0, 6.2, 1.3, 3.8, 1300.0], # Class 0 like
    [13.1, 2.8, 2.7, 23.0, 100.0, 1.5, 0.6, 0.6, 1.0, 7.0, 0.6, 1.5, 600.0]  # Class 2 like
]
new_pred = knn.predict(new_x)


#실행문
if __name__ == "__main__":
    print("데이터셋 확인")
    print(wine['data'])
    print('------------')
    print(wine['target'])
    print('------------')
    print(wine['target_names'])
    print('------------')
    print(wine['feature_names'])
    # Class 0: 알바롤로 (Barolo)     Class 1: 그리뇰리노 (Grignolino)        Class 2: 바르베라 (Barbera)
    print("-------------------------------------------------------------------------")
    print("훈련데이터와 테스트데이터의 80:20으로 분할된 크기 확인")
    print(X_train.shape)
    print(X_test.shape)
    print("-------------------------------------------------------------------------")
    print("KNN 모델의 정확도 확인")
    print(scores)   
    print("-------------------------------------------------------------------------")
    print("예측 결과 출력")
    print(f"새로운 데이터에 대한 예측: {new_pred}")
    for i, p in enumerate(new_pred):
        print(f"새로운 데이터 {i+1} 예측된 클래스 이름: {target_names[p]}")
    print("-------------------------------------------------------------------------")
    print("파라메터 변경실험")
    for i in range(1,20,2):
        knn_new = KNeighborsClassifier(n_neighbors=i)
        knn_new.fit(X_train, y_train)
        #테스트 데이터로 예측하고 정확도 계산
        y_pred = knn_new.predict(X_test)
        scores = metrics.accuracy_score(y_test, y_pred)
        print(f"KNN 모델의 정확도 (k={i}): {scores:.4f}")