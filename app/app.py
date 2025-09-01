import os
from flask import Flask, request, render_template
from tensorflow.keras.models import load_model
import cv2
import numpy as np
import concurrent.futures

app = Flask(__name__)
model = load_model("models/brain_mri_model.h5")

# Ensure the uploads folder exists
UPLOAD_FOLDER = 'app/static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

def process_image_for_tumor_detection(image):
    # Convert image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian blur to smooth the image
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Use Otsu's thresholding for better tumor segmentation
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Find contours in the thresholded image
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    return contours, thresh

def highlight_tumor_edges(image, contours):
    # Create a mask to highlight only the tumor area
    mask = np.zeros_like(image)

    for contour in contours:
        if cv2.contourArea(contour) > 500:  # Filter out small contours
            # Draw the contour on the mask in white
            cv2.drawContours(mask, [contour], -1, (255, 255, 255), thickness=cv2.FILLED)
    
    # Bitwise AND to keep only the tumor area in the mask
    highlighted_image = cv2.bitwise_and(image, mask)
    
    # Convert the highlighted image to grayscale to detect edges
    gray_highlighted = cv2.cvtColor(highlighted_image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray_highlighted, 100, 200)
    
    # Convert edges to 3 channels (RGB) to overlay on the original image
    edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    
    # Loop over each pixel in the edges image to assign red color
    for i in range(edges_colored.shape[0]):
        for j in range(edges_colored.shape[1]):
            if edges[i, j] > 0:  # If edge detected
                edges_colored[i, j] = [0, 0, 255]  # Set to red

    # Blend the edges with the original image (we will highlight the edges in red)
    highlighted_image = cv2.addWeighted(image, 0.8, edges_colored, 0.7, 0)
    
    return highlighted_image

# Parallelized processing
def parallel_processing(image):
    with concurrent.futures.ThreadPoolExecutor() as executor:
        # Step 1: Process the image for tumor detection (gray conversion, blurring, etc.)
        contours_future = executor.submit(process_image_for_tumor_detection, image)
        
        # Step 2: Predict tumor type (use model prediction in parallel)
        img_resized = cv2.resize(image, (128, 128)) / 255.0
        img_resized = np.expand_dims(img_resized, axis=0)
        prediction_future = executor.submit(model.predict, img_resized)

        # Step 3: Highlight tumor edges in parallel
        highlighted_image_future = executor.submit(highlight_tumor_edges, image, contours_future.result()[0])

        # Wait for the results to be available
        contours, thresh = contours_future.result()
        highlighted_image = highlighted_image_future.result()
        prediction = prediction_future.result()
        
    return contours, highlighted_image, prediction

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return "No file uploaded", 400
    file = request.files["file"]
    if file.filename == "":
        return "No selected file", 400
    if file:
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(file_path)

        # Read the image
        img = cv2.imread(file_path, cv2.IMREAD_COLOR)

        # Perform parallel image processing
        contours, highlighted_img, prediction = parallel_processing(img)

        # Save the highlighted tumor image
        highlighted_img_path = os.path.join(app.config['UPLOAD_FOLDER'], f"highlighted_{file.filename}")
        cv2.imwrite(highlighted_img_path, highlighted_img)

        # Prepare the result
        label = np.argmax(prediction)
        categories = os.listdir("data/training")
        result = categories[label]
        
        # Return the result and pass the correct file paths for the images
        return render_template("result.html", result=result, 
                               image_path=file.filename, 
                               highlighted_image_path=f"highlighted_{file.filename}")

if __name__ == "__main__":
    app.run(debug=True)
