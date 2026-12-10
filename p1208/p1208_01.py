import sklearn
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import cross_validate
from sklearn.linear_model import SGDClassifier


(train_data,train_label),(test_data,test_label) = \
keras.datasets.fashion_mnist.load_data()  # tensorflow 설치하면 mnist가 설치됨.

print(train_data)
print(test_data)

# 로지스틱 회귀모델과 유사 - 머신러닝
# 딥러닝 - 사진, 음성, 영상 등 비정형화된 데이터를 데이터 분석하는 용도로 사용

print(train_data.shape)
print(test_data.shape)


# 이미지 출력
fig, axs = plt.subplots(1, 10, figsize=(10, 20))  # 1행 10열의 자료를 불러옴 # 1행 10열의 자료를 불러옴
for i in range(10):
    axs[i].imshow(train_data[i],cmap='gray_r') # r은 반전으로 보여줄 것(검은색,흰색)
    axs[i].axis('off')
plt.show()

# 결과값
print(train_label[i] for i in range(10))
print(train_label,end='')


# 로지스틱 회귀 - 정규화 작업
# 0-255 색상으로 되어 있음


# 정규화작업
train_scaled = train_data/255

# 48000장 28픽셀X28픽셀 : 2차원 형태
# 48000장 784픽셀 : 1차원 형태로 변경

# 1차원 배열을 2차원 배열로 변환
train_scaled = train_scaled.reshape(-1,784)

train_scaled,val_scaled,train_label,val_label = \
train_test_split(train_scaled,train_label,test_size=0.2,random_state=42)

print(train_scaled.shape)


# ----------------------------------------------------------------------------
# 5.딥러닝 dense층 구성
# 0~9까지 총 10개
# keras 기본층 : Dense

dense = keras.layers.Dense(10,activation='softmax', input_shape=(784,))

# 6.모델생성
model = keras.Sequential([dense])
# model = keras.Sequential

# 원래는 원핫인코딩형태가 되어야 하나, .. 규제를 해주겠다?
model.compile(loss='sparse_categorical_crossentropy', metrics=['accuracy'])  # loss는 규제임
print(train_label[:10])

# 7.모델 훈련
model.fit(train_scaled,train_label,epochs=5) # epochs : 반복의 의미 -> 가장 좋은 점수대를 기록해 놨다가 알려줌 -> 자동 조기 종료함


# 검증
loss,accuracy = model.evaluate(val_scaled,val_label)
print('정확도: ',accuracy)
print('손실률: ',loss)