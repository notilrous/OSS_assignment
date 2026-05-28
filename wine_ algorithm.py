from sklearn import datasets
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

wine = datasets.load_wine()

#실행문
if __name__ == "__main__":
    print(wine['data'])
    print('------------')
    print(wine['target'])
    print('------------')
    print(wine['target_names'])
    print('------------')
    print(wine['feature_names'])
    # Class 0: 알바롤로 (Barolo)     Class 1: 그리뇰리노 (Grignolino)        Class 2: 바르베라 (Barbera)