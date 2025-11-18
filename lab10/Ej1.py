import numpy as np
import tensorflow as tf
from tensorflow import keras

# training DATAAAAAAAAAAA
X_train = np.array([-1.0, 0.0, 1.0, 2.0, 3.0, 4.0], dtype=float)
Y_train = 3 * X_train + 2  # y = 3x + 2

# definingmodel and chosing layers (maybe 1)
model = keras.Sequential([
    keras.layers.Dense(units=1, input_shape=[1])
])

# compiling modelll
model.compile(
    optimizer='sgd',  #gradient desendent
    loss='mean_squared_error'
)

# training model
history = model.fit(X_train, Y_train, epochs=200, verbose=0)

# showing the predictions from modell
print("Predicción para X = 5:", model.predict(np.array([5.0])))
print("Predicción para X = 3.3:", model.predict(np.array([3.3])))

# So, the values for the given ecuation and the model trying to
#predict, must be teoricly: if Y(5)   = 3*5   + 2 = 17 and
# if Y(3.3) = 3*3.3 + 2 = 11.9
