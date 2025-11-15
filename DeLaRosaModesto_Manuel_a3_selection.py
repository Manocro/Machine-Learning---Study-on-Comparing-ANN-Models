#Manuel Edwardo De La Rosa Modesto
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

def plot_data(A, y, title=None):
    '''
    You can use this function to plot the data in the original attribute space or in the latent
    space given by the outputs of the last hidden layer. If you want to plot the output of a 
    hidden layer that has >2 dimensions, you need to first run the output through the PCA function.    
    
    arguments:
    ----------
    A: 2-dimensional attributes of the dataset; could be original X or latent attributes given by a hidden layer. 
    y: class labels for A.
    '''

    # Create a list of color names depending on class label.
    colors = ['blue' if label==0 else 'orange' for label in y]
    
    A_class_0 = A[y==0]
    A_class_1 = A[y==1]
    
    # Plot the observations of each class with distinct colors.
    plt.figure(figsize=(6,6))
    plt.scatter(A_class_0[:, 0], A_class_0[:, 1], c='orange', s=10, label='class 0')
    plt.scatter(A_class_1[:, 0], A_class_1[:, 1], c='blue', s=10, label='class 1')
    plt.legend()
    
    if title is not None:
        plt.title(title)
    
    plt.show()
    plt.close()
    
    
def load_dataset(fname):
    data = np.load(fname)
    X = data[:, :2]
    y = data[:, -1]
    return X, y
    
    
def PCA_2d(A):
    '''
    arguments:
    ----------
    A: a matrix with any number of columns (i.e., attributes).
    
    This function will return a dimensionally reduced version of A with 2 dimensions. 
    '''
    pca = PCA(n_components=2)
    A_2d = pca.fit_transform(A)
    
    return A_2d
    
    
if __name__ == '__main__':
    X, y = load_dataset('spiral_data_train.npy')
    plot_data(X, y, 'original training data')
    
    # Use validation... by randomly selecting some percentage
    # I'll use an 80/20 split for training and validation.
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    print(f"Total samples: {len(X)}")
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print("-" * 30)

    # 2. Try out various neural network configurations
    
    # --- Model Configuration 1: Shallow Network ---
    print("Testing Model 1: Shallow Network (8 nodes)")
    model_1 = Sequential([
        Dense(8, activation='relu', input_shape=(2,)),
        Dense(1, activation='sigmoid')  # Sigmoid for binary classification
    ])
    model_1.compile(optimizer='adam',
                    loss='binary_crossentropy',
                    metrics=['accuracy'])
    model_1.fit(X_train, y_train, epochs=100, validation_data=(X_val, y_val), verbose=0)
    val_loss, val_acc = model_1.evaluate(X_val, y_val)
    print(f"Model 1 Validation Accuracy: {val_acc:.4f}\n")


    # --- Model Configuration 2: Deeper Network ---
    print("Testing Model 2: Deeper Network (16, 8 nodes)")
    model_2 = Sequential([
        Dense(16, activation='relu', input_shape=(2,)),
        Dense(8, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model_2.compile(optimizer='adam',
                    loss='binary_crossentropy',
                    metrics=['accuracy'])
    model_2.fit(X_train, y_train, epochs=100, validation_data=(X_val, y_val), verbose=0)
    val_loss, val_acc = model_2.evaluate(X_val, y_val)
    print(f"Model 2 Validation Accuracy: {val_acc:.4f}\n")


    # --- Model Configuration 3: Wider & Deeper Network ---
    print("Testing Model 3: Wider & Deeper (32, 16 nodes)")
    model_3 = Sequential([
        Dense(32, activation='relu', input_shape=(2,)),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model_3.compile(optimizer='adam',
                    loss='binary_crossentropy',
                    metrics=['accuracy'])
    model_3.fit(X_train, y_train, epochs=100, validation_data=(X_val, y_val), verbose=0)
    val_loss, val_acc = model_3.evaluate(X_val, y_val)
    print(f"Model 3 Validation Accuracy: {val_acc:.4f}\n")


    # --- Model Configuration 4: Deeper Network with Dropout ---
    print("Testing Model 4: Deeper with Dropout (32, 16 nodes)")
    model_4 = Sequential([
        Dense(32, activation='relu', input_shape=(2,)),
        Dropout(0.2),  # Dropout layer
        Dense(16, activation='relu'),
        Dropout(0.2),
        Dense(1, activation='sigmoid')
    ])
    model_4.compile(optimizer='adam',
                    loss='binary_crossentropy',
                    metrics=['accuracy'])
    model_4.fit(X_train, y_train, epochs=100, validation_data=(X_val, y_val), verbose=0)
    val_loss, val_acc = model_4.evaluate(X_val, y_val)
    print(f"Model 4 Validation Accuracy: {val_acc:.4f}\n")
    