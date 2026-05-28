from sklearn import datasets
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

wine = datasets.load_wine()

X = wine.data
y = wine.target
target_names = wine.target_names

# (80:20)으로 분할
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2, random_state=42)

#KNN 모델을 생성하고 훈련
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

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