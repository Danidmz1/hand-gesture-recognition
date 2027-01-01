let tmModel;
let landmarkModel;
let webcam;
let isRunning = false;
let animationId;
let handLandmarker;
let overlay;
let ctx;


const startButton = document.getElementById("start-button");
const webcamContainer = document.getElementById("webcam-container");
const tmPredictionContainer = document.getElementById("tm-prediction-container");
const landmarkPredictionContainer = document.getElementById("landmark-prediction-container");

const dataset = [];
const sampleCounts = [0, 0, 0, 0];

const classNames = ["Open", "Fist", "Victory", "ThumbsUp"];
let currentLabel = null;
let lastSampleTime = 0;

const predictionHistory = [];
const windowSize = 7;

const connections = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20],
    [0, 17]
];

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
        if (!tmModel) {
           tmModel = await tmImage.load(
                "./model/model.json",
                "./model/metadata.json"
           );
        }

        if (!landmarkModel) {
           landmarkModel = await tf.loadLayersModel(
                "./rotated-model/gesture-model.json"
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
        tmPredictionContainer.textContent = "Unable to start camera";
        landmarkPredictionContainer.textContent = "Unable to start camera";
    } finally {
        startButton.disabled = false;
    }
}

function stop() {
    isRunning = false;

    window.cancelAnimationFrame(animationId);

    webcam.stop();

    webcamContainer.innerHTML = "";
    tmPredictionContainer.textContent = "Waiting for camera...";
    landmarkPredictionContainer.textContent = "Waiting for camera...";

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
    await detectHand();
    if (isRunning && webcam === currentWebcam) {
        animationId = window.requestAnimationFrame(loop);
    }

}

async function predict() {
    const currentWebcam = webcam;
    const predictions = await tmModel.predict(currentWebcam.canvas);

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

    tmPredictionContainer.innerHTML = `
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

async function detectHand() {
    const results = handLandmarker.detectForVideo(
        webcam.canvas,
        performance.now()
    );

    ctx.clearRect(0, 0, overlay.width, overlay.height);

    if (results.landmarks.length > 0) {
        const landmarks = results.landmarks[0];

        drawConnections(landmarks);
        drawLandmarks(landmarks);

        const normalized = normalizeLandmarks(landmarks);

        if(normalized != null){
            collectSample(normalized);
            await predictLandmarks(normalized);
        }
    } else {
        predictionHistory.length = 0;
        landmarkPredictionContainer.innerHTML = `
        <div class="gesture">None</div>
        `;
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

function drawConnections(landmarks) {
    ctx.strokeStyle = "3b82f6";
    ctx.lineWidth = 3;

    for(let i = 0; i < connections.length; i++) {
        const start = landmarks[connections[i][0]];
        const end = landmarks[connections[i][1]];

        ctx.beginPath();
        ctx.moveTo(start.x * overlay.width, start.y * overlay.height);
        ctx.lineTo(end.x *overlay.width, end.y * overlay.height);
        ctx.stroke();
    }
}

function normalizeLandmarks(landmarks) {
    const wrist = landmarks[0];
    const middleBase = landmarks[9];

    const distance = Math.sqrt(
        (middleBase.x - wrist.x) ** 2 +
        (middleBase.y - wrist.y) ** 2 +
        (middleBase.z - wrist.z) ** 2
    );

    if (distance < 0.000001) {
        return null;
    }

    const normalized = [];

    for(let i = 0; i < landmarks.length; i++) {
        const x = (landmarks[i].x - wrist.x) / distance;
        const y = (landmarks[i].y -wrist.y) / distance;
        const z = (landmarks[i].z -wrist.z) / distance;

        normalized.push(x, y, z);
    }
    
    return normalized;
}

document.addEventListener("keydown", function(event) {
    if (event.key >= "1" && event.key <= "4" && event.key.length === 1) {
        currentLabel = Number(event.key) -1;
    }
});

document.addEventListener("keyup", function(event) {
    if(Number(event.key) -1 === currentLabel) {
        currentLabel = null;
    }
});

window.addEventListener("blur", function() {
    currentLabel = null;
})

function collectSample(normalized) {
    if(currentLabel === null){
        return;
    }

    const now = performance.now();

    if(now - lastSampleTime < 100) {
        return;
    }

    dataset.push({
        features: normalized,
        label: currentLabel
    });
    sampleCounts[currentLabel]++;

    lastSampleTime = now;

    console.log("Muestras:", [...sampleCounts]);
}

function exportDataset() {
    if(dataset.length === 0) {
        console.log("No samples collected");
        return;
    }

    const json = JSON.stringify(dataset);

    const blob = new Blob([json], {
        type: "apllication/json"
    });

    const url = URL.createObjectURL(blob);

    const link = document.createElement("a");

    link.href = url;
    link.download = "dataset.json";
    
    link.click();

    setTimeout(() => URL.revokeObjectURL(url), 1000);
}

document.addEventListener("keydown", function(event) {
    if(event.key.toLowerCase() === "s" && !event.repeat
        && !event.ctrlKey && !event.metaKey) {
            exportDataset();
        }
});

async function predictLandmarks(normalized) {
    const input = tf.tensor2d([normalized]);

    const output = landmarkModel.predict(input);

    const probabilities = await output.data();

    input.dispose();
    output.dispose();

    displayPredictions(probabilities);
}

function displayPredictions(probabilities) {
    const threshold = 0.70;
    let bestIndex = 0;
    let result = "";

    for(let i = 1; i < probabilities.length; i++){
        if(probabilities[i]> probabilities[bestIndex]){
            bestIndex = i;
        }
    }

    let gesture;

    if(probabilities[bestIndex]>=threshold) {
        gesture = classNames[bestIndex]; 
    } else{
        gesture = "Unknown";
    }

    const stableGesture = stabilizePrediction(gesture);

    for (let i = 0; i < probabilities.length; i++) {
    const confidence = (probabilities[i] * 100).toFixed(2);

        result += `
            <div class="prediction">
                <div class="prediction-label">
                    <span>${classNames[i]}</span>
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

    landmarkPredictionContainer.innerHTML = `
    <div class="gesture">${stableGesture}</div>
    ${result}
    `;
}

function stabilizePrediction(gesture) {
    predictionHistory.push(gesture);

    if(predictionHistory.length > windowSize){
        predictionHistory.shift();
    }

    const counts = {};

    for (let i = 0; i < predictionHistory.length; i++) {
        const current = predictionHistory[i];
        
        if (counts[current] === undefined){
            counts[current] = 1;
        } else {
            counts[current]++;
        }
    }

    let bestGesture = null;
    let maxCount = 0;

    for(const key in counts) {
        if(counts[key]>maxCount){
            maxCount=counts[key];
            bestGesture = key;
        }
    }

    return bestGesture;
}