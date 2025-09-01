from tensorflow.keras.models import load_model
from preprocess import load_data

# Load the dataset
data_dir = "data/test"
img_size = 128
X_test, y_test = load_data(data_dir, img_size)

# Load the model
model = load_model("models/brain_mri_model.h5")

# Evaluate the model
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Loss: {loss}")
print(f"Test Accuracy: {accuracy}")
