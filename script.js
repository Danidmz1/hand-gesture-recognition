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
    startButton.textContent = "Iniciando cámara...";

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

        startButton.textContent = "Detener cámara";

        animationId = window.requestAnimationFrame(loop);

    } catch (error) {
        console.error(error);
        webcam?.stop();
        startButton.textContent = "Iniciar cámara";
        predictionContainer.textContent = "Error al iniciar la cámara";
    } finally {
        startButton.disabled = false;
    }
}

function stop(){
    isRunning = false;

    window.cancelAnimationFrame(animationId);
    
    webcam.stop();

    webcamContainer.innerHTML = "";
    predicitionContainer.innerHTML = "";

    startButton.textContent = "Iniciar cámara";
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

        result += predictions[i].className + ": " +
                  confidence + "%<br>";

        if (predictions[i].probability > bestPrediction.probability) {
            bestPrediction = predictions[i];
        }
    }

    if (bestPrediction.probability >= threshold) {
        predictionContainer.innerHTML =
            "Gesto detectado: " + bestPrediction.className +
            "<br><br>" + result;
    } else {
        predictionContainer.innerHTML =
            "Gesto desconocido<br><br>" + result;
    }
}
