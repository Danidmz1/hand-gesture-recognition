let model;
let webcam;

const startButton = document.getElementById("start-button");
const webcamContainer = document.getElementById("webcam-container");
const predictionContainer = document.getElementById("prediction-container");

startButton.addEventListener("click", init);

async function init() {
    startButton.disabled = true;
    startButton.textContent = "Cargando modelo...";

    model = await tmImage.load(
        "./model/model.json",
        "./model/metadata.json"
    );

    webcam = new tmImage.Webcam(400, 400, true);

    await webcam.setup();
    await webcam.play();

    webcamContainer.appendChild(webcam.canvas);

    startButton.textContent = "Cámara activa";
    
    window.requestAnimationFrame(loop);
}

async function loop(){
    webcam.update();

    await predict();

    window.requestAnimationFrame(loop);
}

async function predict() {
    const predictions = await model.predict(webcam.canvas);

    let bestPrediction = predictions[0];

    for (let i = 1; i < predictions.length; i++) {
        if (predictions[i].probability > bestPrediction.probability) {
            bestPrediction = predictions[i];
        }
    }

    const confidence = (bestPrediction.probability * 100).toFixed(2);

    predictionContainer.textContent =
        bestPrediction.className + " - " + confidence + "%";
}
