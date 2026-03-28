const video = document.getElementById('video');
const canvas = document.getElementById('processCanvas');
const ctx = canvas.getContext('2d');
const statusText = document.getElementById('statusText');
const barChart = document.getElementById('barChart');
const scannerBox = document.querySelector('.scanner-box');
const stableDigit = document.getElementById('stableDigit');

const PREDICTION_WINDOW = 7;
const predictionHistory = [];

// 1. Initialize the Bar Chart UI
function initChart() {
    barChart.innerHTML = '';
    for (let i = 0; i <= 9; i++) {
        const row = document.createElement('div');
        row.className = 'bar-container';
        // Use placeholders that will be updated. IDs are removed.
        row.innerHTML = `
            <span class="digit-label">-</span>
            <div class="bar-track">
                <div class="bar-fill"></div>
            </div>
            <span class="percentage-label">- %</span>
        `;
        barChart.appendChild(row);
    }
}

// 2. Start Camera
async function startCamera() {
    try {
        // Step 1: Ask for permission first to see available devices
        // We start with a generic request to unlock the permission prompt
        const initialStream = await navigator.mediaDevices.getUserMedia({ video: true });
        
        // Stop this initial stream immediately; we just wanted the permissions
        initialStream.getTracks().forEach(track => track.stop());

        // Step 2: List all devices to find the back camera
        const devices = await navigator.mediaDevices.enumerateDevices();
        
        // Find the video device that says "back" or "environment"
        const backCamera = devices.find(device => 
            device.kind === 'videoinput' && 
            (device.label.toLowerCase().includes('back') || device.label.toLowerCase().includes('environment'))
        );

        // Step 3: Set constraints based on what we found
        const constraints = {
            video: {
                // If we found a specific back camera ID, use it. 
                // Otherwise fall back to the generic "environment" mode.
                deviceId: backCamera ? { exact: backCamera.deviceId } : undefined,
                facingMode: backCamera ? undefined : "environment",
                width: { ideal: 640 }, // Lower resolution helps performance
                height: { ideal: 480 }
            }
        };

        // Step 4: Start the actual stream
        const stream = await navigator.mediaDevices.getUserMedia(constraints);
        video.srcObject = stream;
        video.play(); // Explicitly call play() for some mobile browsers
        
        // Wait for video to load metadata to get its dimensions
        video.onloadedmetadata = () => {
            const scanSize = Math.min(video.videoWidth, video.videoHeight) * 0.6;
            scannerBox.style.width = `${scanSize}px`;
            scannerBox.style.height = `${scanSize}px`;
        };
        
        statusText.innerText = "Scanning active";
        
        // Start scanning every 1 second (1000ms)
        setInterval(scanAndPredict, 140); 

    } catch (err) {
        console.error("Camera Error:", err);
        statusText.innerHTML = `Error: ${err.name}<br>Make sure you are using <b>HTTPS</b>`;
    }
}

// 3. Image Processing Logic
function scanAndPredict() {
    // Security check: ensure video is actually playing and has size
    if (video.videoWidth === 0 || video.videoHeight === 0) return;

    // --- CROP LOGIC ---
    const size = Math.min(video.videoWidth, video.videoHeight) * 0.6; // Crop 60% of center
    const startX = (video.videoWidth - size) / 2;
    const startY = (video.videoHeight - size) / 2;

    // Draw ONLY the cropped center square onto the 28x28 canvas
    ctx.drawImage(video, startX, startY, size, size, 0, 0, 28, 28);

    // --- ADVANCED IMAGE PROCESSING ---
    const imageData = ctx.getImageData(0, 0, 28, 28);
    const data = imageData.data;
    const grayscaled = [];
    let totalGray = 0;

    // Step 1: Convert to grayscale and calculate the average gray value
    for (let i = 0; i < data.length; i += 4) {
        const gray = (data[i] + data[i + 1] + data[i + 2]) / 3;
        grayscaled.push(gray);
        totalGray += gray;
    }
    const avgGray = totalGray / grayscaled.length;

    // Step 2: Apply adaptive threshold to create a binary black & white image
    // This makes it much cleaner for the ML model, similar to the MNIST dataset.
    const inputVector = [];
    for (const grayValue of grayscaled) {
        // If a pixel is darker than the average, it's considered part of the digit.
        // The model expects a white digit (1.0) on a black background (0.0).
        if (grayValue < avgGray) {
            inputVector.push(1.0); // Digit pixel (white)
        } else {
            inputVector.push(0.0); // Background pixel (black)
        }
    }

    if (inputVector.length === 784) {
        sendToBackend(inputVector);
    }
}

// 4. Backend Communication
async function sendToBackend(pixelArray) {
    statusText.innerText = "Sending...";
    
    // REPLACE THIS URL with your actual backend endpoint
    const API_URL = "/infer"; 

    try {

        const response = await fetch(API_URL, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ pixels: pixelArray })
        });
        const result = await response.json(); // Expecting { predictions: [prob0, prob1, ..., prob9] }

        updateChart(result.predictions);
        statusText.innerText = "Scanning active";

    } catch (error) {
        console.error("API Error:", error);
        statusText.innerText = "Network Error";
    }
}

// 5. Update Stable Prediction
function updateStablePrediction(mostLikelyDigit) {
    // Add the latest prediction to our history
    predictionHistory.push(mostLikelyDigit);

    // Keep the history at a fixed size (sliding window)
    if (predictionHistory.length > PREDICTION_WINDOW) {
        predictionHistory.shift(); // Remove the oldest prediction
    }

    // Find the most frequent digit in the current window
    const counts = {};
    let maxCount = 0;
    let mostFrequentDigit = '-';

    for (const digit of predictionHistory) {
        counts[digit] = (counts[digit] || 0) + 1;
        if (counts[digit] > maxCount) {
            maxCount = counts[digit];
            mostFrequentDigit = digit;
        }
    }

    // Update the display
    stableDigit.innerText = mostFrequentDigit;
}


// 6. Helper: updates the CSS widths of the bars
function updateChart(probabilities) {
    // 1. Combine digit with probability
    const predictions = probabilities.map((prob, index) => ({
        digit: index,
        probability: prob
    }));

    // 2. Sort by probability in descending order
    predictions.sort((a, b) => b.probability - a.probability);

    // 3. Update the stable prediction display with the top result
    if (predictions.length > 0) {
        updateStablePrediction(predictions[0].digit);
    }

    // 4. Get all the bar container elements
    const barContainers = barChart.querySelectorAll('.bar-container');

    // 5. Update the existing DOM elements in their new order
    if (barContainers.length === 10) { // Ensure chart is initialized
        predictions.forEach((prediction, index) => {
            const container = barContainers[index];
            const digitLabel = container.querySelector('.digit-label');
            const barFill = container.querySelector('.bar-fill');
            const pctLabel = container.querySelector('.percentage-label');

            const percentage = (prediction.probability * 100).toFixed(1);

            digitLabel.innerText = prediction.digit;
            barFill.style.width = `${percentage}%`;
            pctLabel.innerText = `${percentage}%`;
        });
    }
}


// Start
initChart();
startCamera();