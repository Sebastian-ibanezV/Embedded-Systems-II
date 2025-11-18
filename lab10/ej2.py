import numpy as np
import tensorflow as tf
from tensorflow import keras

# training DATAAAAAAAAAAA
X_train = np.array([-1.0, 0.0, 1.0, 2.0, 3.0, 4.0], dtype=float)
Y_train = 3 * X_train + 2  # y = 3x + 2

# Now we use a way more complex model, than we had before in Ej1: 
model = keras.Sequential([
    keras.layers.Dense(8, activation='relu', input_shape=[1]),  # hiden layer whit 8 neurons and RelU
    keras.layers.Dense(1)                                       # output Layer
])

# compiling modelll
model.compile(
    optimizer='adam',              # trying another OPTIMIZER
    loss='mean_squared_error'      # loss function regretion
)

# training model
history = model.fit(X_train, Y_train, epochs=200, verbose=0)

# showing the predictions from modell
print("Predicción para X = 5:", model.predict(np.array([5.0])))
print("Predicción para X = 3.3:", model.predict(np.array([3.3])))

# So, the values for the given ecuation and the model trying to
#predict, must be teoricly: if Y(5)   = 3*5   + 2 = 17 and
# if Y(3.3) = 3*3.3 + 2 = 11.9
