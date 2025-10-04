import tensorflow as tf
print("TensorFlow version:", tf.__version__)
print("GPU available:", len(tf.config.list_physical_devices('GPU')))

# Test DeepFace
from deepface import DeepFace
print("DeepFace ready!")
