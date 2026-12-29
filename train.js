function createModel() {
    const model = tf.sequential();

    model.add(tf.layers.dense({
        inputShape: [63],
        units: 64,
        activation: "relu"
    }));

    model.add(tf.layers.dense({
        units: 32,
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

const testModel = createModel();
testModel.summary();

async function loadDataset() {
    const response = await fetch("./dataset/dataset.json");

    if(!response.ok) {
        throw new Error("Error loading dataset");
    }

    const data = await response.json();

    return data;
}

async function main(){
    const data = await loadDataset();

    const { features, labels} = prepareData(data);

    console.log("Muestras:", features.length);
    console.log("Características:", features[0].length);
    console.log("Etiquetas:", labels.length);
}

main();

function prepareData(data) {
    const features = [];
    const labels = [];

    for(let i = 0; i < data.length; i++ ){
        features.push(data[i].features);
        labels.push(data[i].label);
    }
    return { features, labels};
}