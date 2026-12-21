const API_BASE = "http://127.0.0.1:5000";
const statusLabel = document.getElementById("serverStatus");
const statusDot = document.getElementById("statusDot");
const inputContainer = document.getElementById("inputFields");
const predictButton = document.getElementById("predictBtn");
const predictionForm = document.getElementById("predictionForm");
const predictionValue = document.getElementById("predictionValue");
const resultNote = document.getElementById("resultNote");

function setConnection(connected, message) {
    statusLabel.textContent = message;
    statusDot.classList.toggle("connected", connected);
}

function renderFields(features) {
    inputContainer.replaceChildren();

    features.forEach(feature => {
        const group = document.createElement("div");
        group.className = "input-group";

        const label = document.createElement("label");
        label.htmlFor = feature.name;
        label.textContent = feature.label;

        const input = document.createElement("input");
        input.type = "number";
        input.id = feature.name;
        input.name = feature.name;
        input.min = feature.min;
        input.max = feature.max;
        input.step = feature.step;
        input.required = true;
        input.inputMode = "decimal";
        input.setAttribute("aria-describedby", `${feature.name}-range`);

        const range = document.createElement("span");
        range.className = "input-range";
        range.id = `${feature.name}-range`;
        range.textContent = `${feature.min}–${feature.max} ${feature.unit}`;

        group.append(label, input, range);
        inputContainer.append(group);
    });
    document.querySelector(".intro-copy").textContent =
        `Estimate appliance energy for a 10-minute reading using ${features.length} ` +
        "key household and environmental measurements.";
    document.querySelector(".model-note > div > p").textContent =
        `EnerNova uses a Random Forest model with the ${features.length} most ` +
        "influential features from its training data.";
}

async function loadModelInfo() {
    try {
        const response = await fetch(`${API_BASE}/`);
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.error || "Backend is unavailable.");
        }

        renderFields(data.features);
        document.getElementById("fieldCount").textContent =
            `${data.features.length} inputs`;
        document.getElementById("modelMeta").textContent =
            `${data.model} · Output in ${data.target_unit}`;
        setConnection(true, "Model connected");
        predictButton.disabled = false;
    } catch (error) {
        setConnection(false, "Model offline");
        predictionValue.textContent = "Connect the backend to begin";
        resultNote.textContent = error.message;
    }
}

predictionForm.addEventListener("submit", async event => {
    event.preventDefault();
    if (!predictionForm.reportValidity()) {
        return;
    }

    const inputData = Object.fromEntries(
        [...new FormData(predictionForm)].map(([name, value]) => [name, Number(value)])
    );

    predictButton.disabled = true;
    predictButton.innerHTML = "<span>Estimating...</span><span aria-hidden=\"true\">…</span>";
    predictionValue.textContent = "Calculating";
    resultNote.textContent = "The model is processing your measurements.";

    try {
        const response = await fetch(`${API_BASE}/predict`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(inputData)
        });
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.error || "Prediction request failed.");
        }

        predictionValue.textContent = `${data.predicted_energy} Wh`;
        resultNote.textContent = data.unit;
    } catch (error) {
        predictionValue.textContent = "Estimate unavailable";
        resultNote.textContent = error.message;
    } finally {
        predictButton.disabled = false;
        predictButton.innerHTML = "<span>Estimate energy</span><span aria-hidden=\"true\">→</span>";
    }
});

loadModelInfo();
