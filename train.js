function createModel() {
    const model = tf.sequential();

    model.add(tf.layers.dense({
        inputShape: [63],
        units: 16,
        activation: "relu"
    }));

    model.add(tf.layers.dense({
        units: 4,
        activation: "softmax"
    }));
    
    model.compile({
        optimizer: "adam",
        loss: "categoricalCrossentropy",
        metrics: ["accuracy"]
    });
    return model;
}

async function loadDataset() {
    const response = await fetch("./dataset/dataset.json");

    if(!response.ok) {
        throw new Error("Error loading dataset");
    }

    const data = await response.json();

    return data;
}

async function main() {
    const data = await loadDataset();

    const { train, validation, test } = splitDataset(data);

    const trainData = createTensors(train);

    const validationData = createTensors(validation);

    const testData = createTensors(test);

    console.log("Training:", trainData.xs.shape);
    console.log("Validation:", validationData.xs.shape);
    console.log("Test:", testData.xs.shape);

    const model = createModel();

    model.summary();
    
    const history = await trainModel(model, trainData, validationData);
    
    await evaluateModel(model, testData);

    await confusionMatrix(model, testData);

    await model.save("downloads://gesture-model");
}

const trainButton = document.getElementById("train-button");

trainButton.addEventListener("click", main);

function prepareData(data) {
    const features = [];
    const labels = [];

    for(let i = 0; i < data.length; i++ ){
        features.push(data[i].features);
        labels.push(data[i].label);
    }
    return { features, labels};
}

function splitDataset(data) {
    const train = [];
    const validation = [];
    const test = [];

    for(let i = 0; i < 4; i++) {
        const group = data.filter(sample => sample.label === i);

        const trainEnd = Math.floor(group.length *0.70);
        const validationEnd = Math.floor(group.length * 0.85);

        train.push(...group.slice(0, trainEnd));
        validation.push(...group.slice(trainEnd, validationEnd));
        test.push(...group.slice(validationEnd));
    }
    
    return { train, validation, test };
}

function createTensors(data) {
    const { features, labels } = prepareData(data);

    const xs = tf.tensor2d(features);

    const labelTensor = tf.tensor1d(labels, "int32");

    const ys = tf.oneHot(labelTensor, 4);

    labelTensor.dispose();

    return { xs, ys };
}

async function trainModel(model, trainData, validationData) {
    const history = await model.fit(
        trainData.xs,
        trainData.ys,
        {
            epochs: 30,
            batchSize: 16,
            shuffle: true,

            validationData: [
                validationData.xs,
                validationData.ys
            ],

            callbacks: {
                onEpochEnd: function(epoch, logs) {
                    console.log(
                        "Epoch:", epoch + 1,
                        "Loss:", logs.loss,
                        "Accuracy:", logs.acc,
                        "Validation Loss:", logs.val_loss,
                        "Validation Accuracy:", logs.val_acc
                    );
                }
            }
        }
    )
    
    return history;
}

async function evaluateModel(model, testData) {
    const results = model.evaluate(
        testData.xs,
        testData.ys
    );

    const loss = await results[0].data();
    const accuracy = await results[1].data();

    console.log("Test Loss:", loss[0]);
    console.log("Test Accuracy:", accuracy[0] * 100 + "%");

    results[0].dispose();
    results[1].dispose();
}

async function confusionMatrix(model, testData) {
    const matrix = [
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0]
    ];

    const predictions = model.predict(testData.xs);

    const predictedLabels = predictions.argMax(1);
    const realLabels = testData.ys.argMax(1);

    const predicted = await predictedLabels.data();
    const real = await realLabels.data();

    for(let i = 0; i < real.length; i++) {
        matrix[real[i]][predicted[i]]++;
    }

    console.table(matrix);

    predictions.dispose();
    predictedLabels.dispose();
    realLabels.dispose();
}