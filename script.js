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
