let model;
let webcam;
let isRunning = false;
let animationId;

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

        webcam = new tmImage.Webcam(400, 400, true);

        await webcam.setup();
        await webcam.play();

        webcamContainer.appendChild(webcam.canvas);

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
