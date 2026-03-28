import numpy as np
from tensorflow.keras.datasets import mnist

(img_train, lable_train), (img_test, lable_test) = mnist.load_data()

def load_data():
    train_img = img_train.reshape(-1, (28*28)).astype(np.float32)/255.0
    test_img = img_test.reshape(-1, (28*28)).astype(np.float32)/255.0

    train_lable_hotencode = []
    for i in lable_train:
        temp = np.array([0,0,0,0,0,0,0,0,0,0]).astype(np.int8)
        temp[i] = 1
        train_lable_hotencode.append(temp)
    train_lable_encoded = np.array(train_lable_hotencode)

    test_lable_hotencode = []
    for i in lable_test:
        temp = np.array([0,0,0,0,0,0,0,0,0,0]).astype(np.int8)
        temp[i] = 1
        test_lable_hotencode.append(temp)
    test_lable_encoded = np.array(test_lable_hotencode)
    
    return (train_img, train_lable_encoded), (test_img, test_lable_encoded)