let model;
let webcam;
let isRunning = false;
let animationId;
let handLandmarker;
let overlay;
let ctx;


const startButton = document.getElementById("start-button");
const webcamContainer = document.getElementById("webcam-container");
const predictionContainer = document.getElementById("prediction-container");

startButton.addEventListener("click", function() {
    if (isRunning) {
        stop();
    } else {
        init();
    }
});

async function init() {
    startButton.disabled = true;
    startButton.textContent = "Starting Camera...";

    try {
        if (!model) {
            model = await tmImage.load(
                "./model/model.json",
                "./model/metadata.json"
            );
        }

        if(!handLandmarker) {
            await initMediaPipe();
        }

        webcam = new tmImage.Webcam(400, 400, true);

        await webcam.setup();
        await webcam.play();

        webcamContainer.appendChild(webcam.canvas);

        overlay = document.createElement("canvas");

        overlay.id = "overlay";
        overlay.width = webcam.canvas.width;
        overlay.height = webcam.canvas.height;

        webcamContainer.appendChild(overlay);

        ctx = overlay.getContext("2d");

        isRunning = true;

        startButton.textContent = "Stop Camera";
        startButton.classList.add("active");

        animationId = window.requestAnimationFrame(loop);

    } catch (error) {
        console.error(error);
        webcam?.stop();
        startButton.textContent = "Start Camera";
        predictionContainer.textContent = "Unable to start camera";
    } finally {
        startButton.disabled = false;
    }
}

function stop() {
    isRunning = false;

    window.cancelAnimationFrame(animationId);

    webcam.stop();

    webcamContainer.innerHTML = "";
    predictionContainer.textContent = "Waiting for camera...";

    startButton.textContent = "Start Camera";
    startButton.classList.remove("active");
}

async function loop() {
    if (!isRunning) {
        return;
    }

    const currentWebcam = webcam;

    webcam.update();

    await predict();

    if (isRunning && webcam === currentWebcam) {
        detectHand();

        animationId = window.requestAnimationFrame(loop);
    }
}

async function predict() {
    const currentWebcam = webcam;
    const predictions = await model.predict(currentWebcam.canvas);

    if (!isRunning || webcam !== currentWebcam) {
        return;
    }

    const threshold = 0.70;
    let bestPrediction = predictions[0];
    let result = "";

    for (let i = 0; i < predictions.length; i++) {
        const confidence =
            (predictions[i].probability * 100).toFixed(2);

        if (predictions[i].probability > bestPrediction.probability) {
            bestPrediction = predictions[i];
        }

        result += `
            <div class="prediction">
                <div class="prediction-label">
                    <span>${predictions[i].className}</span>
                    <span>${confidence}%</span>
                </div>

                <div class="progress-bar">
                    <div class="progress-fill"
                         style="width: ${confidence}%">
                    </div>
                </div>
            </div>
        `;
    }

    let gesture;

    if (bestPrediction.probability >= threshold) {
        gesture = bestPrediction.className;
    } else {
        gesture = "Unknown";
    }

    predictionContainer.innerHTML = `
        <div class="gesture">${gesture}</div>
        ${result}
    `;
}

async function initMediaPipe() {
    
    const { HandLandmarker, FilesetResolver } =
        await import (
            "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs"
        );

    const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );

    handLandmarker = await HandLandmarker.createFromOptions(
        vision,
        {
            baseOptions: {
                modelAssetPath:
                    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
            },

            runningMode: "VIDEO",
            numHands: 1
        }
    );

    console.log("MediaPipe loaded successfully");
}

function detectHand() {
    const results = handLandmarker.detectForVideo(
        webcam.canvas,
        performance.now()
    );

    ctx.clearRect(0, 0, overlay.width, overlay.height);

    if (results.landmarks.length > 0) {
        const landmarks = results.landmarks[0];

        drawLandmarks(landmarks);
    }
}

function drawLandmarks(landmarks) {
    ctx.fillStyle = "#00ff88";

    for (let i = 0; i < landmarks.length; i++) {
        const x = landmarks[i].x * overlay.width;
        const y = landmarks[i].y * overlay.height;

        ctx.beginPath();
        ctx.arc(x, y, 7, 0, 2 * Math.PI);
        ctx.fill();
    }

}
