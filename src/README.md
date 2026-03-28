# Digit Scanner

This project is a real-time digit recognition application that uses a device's camera and a machine learning model to identify handwritten digits. The user can point their camera at a number, and the application will display the predicted digit along with the model's confidence levels for all possible digits (0-9).

## Features

- **Live Camera Scanning**: Accesses the device's camera to provide a live video feed.
- **Real-time Prediction**: Periodically captures and processes the video feed to predict digits in real-time.
- **Client-Side Preprocessing**: The image is automatically cropped, resized to 28x28 pixels, and converted to a high-contrast black-and-white format directly in the browser to match the MNIST data format.
- **Dynamic Probability Chart**: Displays the model's prediction probabilities in a bar chart.
- **Sorted Results**: The chart is dynamically sorted after each prediction to show the most likely digit at the top.
- **Responsive UI**: The web interface is designed to be fully responsive, providing a seamless experience on both desktop and mobile devices.

## How It Works

The application consists of a web frontend for the user interface and a Python backend for the machine learning inference.

1.  **Camera Access**: The frontend (`public/script.js`) requests permission to access the device's camera and displays the video feed. A square viewfinder helps the user position the digit.
2.  **Image Capture & Preprocessing**: Every second, a square frame is captured from the center of the video. This frame is processed client-side:
    -   It is resized to a 28x28 pixel image.
    -   It is converted to grayscale.
    -   An adaptive threshold is applied to create a clean, binary black-and-white image, making it suitable for the ML model.
3.  **API Request**: The resulting 784-pixel array is sent as a JSON payload to the `/infer` endpoint of the backend server.
4.  **Backend Inference**: The Python server (`main.py`) receives the pixel data. It runs a pre-trained **Artificial Neural Network (ANN)** model (defined in `model_definition.py`) to generate prediction probabilities for each digit (0-9).
5.  **API Response**: The backend returns the array of 10 probabilities to the frontend.
6.  **Display Results**: The frontend's `updateChart` function receives the probabilities and dynamically re-renders the bar chart, sorting the results to display the highest-confidence prediction first.

## Technology Stack

-   **Frontend**:
    -   HTML5
    -   CSS3 (with responsive media queries)
    -   Vanilla JavaScript (for DOM manipulation, camera access, and API calls)
-   **Backend**:
    -   Python
    -   **FastAPI**: For serving the API and frontend.
    -   **Uvicorn**: As the web server.
    -   **NumPy**: The entire neural network is built from scratch using NumPy.
-   **Machine Learning**:
    -   An **Artificial Neural Network (ANN)** trained on the MNIST dataset.
    -   Note: `tensorflow` is used only in `preprocessing.py` to load the MNIST training data, not for model inference.

## File Structure

```
src/
├── public/
│   ├── index.html       # Main application page (HTML structure)
│   ├── style.css        # All styles and responsive design
│   └── script.js        # Core frontend logic
├── main.py              # Backend entry point (API server)
├── model_definition.py  # Defines the NumPy-based Artificial Neural Network architecture
└── preprocessing.py     # Utility script to load and preprocess MNIST data for training
```

-   `public/index.html`: Defines the HTML structure of the web application, including the video element and containers for the scanner and chart.
-   `public/style.css`: Contains the styling for all UI components, including the layout, scanner box, probability bars, and responsive rules for mobile devices.
-   `public/script.js`: The heart of the frontend. It handles camera initialization, image capture, all client-side preprocessing, communication with the backend, and dynamic updates to the chart.
-   `main.py`: The entry point for the Python backend. It is responsible for launching the web server, defining the `/infer` API endpoint, and running model predictions.
-   `model_definition.py`: Contains the code that defines the structure of the custom, NumPy-based neural network.
-   `preprocessing.py`: Contains utility functions to load and prepare the MNIST dataset for model training.

## Setup and Usage

To run this project, you need to start the backend server, which will also serve the frontend files.

1.  **Backend Setup**:
    -   Ensure you have Python and `pip` installed.
    -   Navigate to the `src` directory.
    -   Install the required Python packages:
        ```sh
        pip install fastapi uvicorn numpy tensorflow
        ```
    -   Run the server:
        ```sh
        python main.py
        ```

2.  **Access the Application**:
    -   Once the server is running, open your web browser and navigate to `http://127.0.0.1:8888`.
    -   **Important**: You must grant the browser permission to access your camera. For security reasons, camera access only works over a secure context, so you must run the application on `localhost` or a domain with `https`.
