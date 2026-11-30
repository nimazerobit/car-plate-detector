"use strict";

const INPUT_SIZE = 800;
const MODEL_ROOT = document.currentScript.dataset.modelRoot;
const CLASSES = [
  "0",
  "1",
  "2",
  "3",
  "4",
  "5",
  "6",
  "7",
  "8",
  "9",
  "AA",
  "AW",
  "BB",
  "DD",
  "DP",
  "FF",
  "GG",
  "GH",
  "HH",
  "JJ",
  "KK",
  "LL",
  "ML",
  "MM",
  "NN",
  "PP",
  "SD",
  "SE",
  "SH",
  "SI",
  "SS",
  "TA",
  "TS",
  "TT",
  "VV",
  "YY",
  "ZZ",
];
const PERSIAN_LETTERS = {
  AA: "الف",
  AW: "ع",
  BB: "ب",
  DD: "د",
  GG: "گ",
  GH: "ق",
  HH: "ه",
  JJ: "ج",
  LL: "ل",
  MM: "م",
  NN: "ن",
  PP: "پ",
  SD: "ص",
  SH: "ش",
  SS: "س",
  TA: "ط",
  TT: "ت",
  VV: "و",
  YY: "ی",
  ZZ: "ژ",
};

const byId = (id) => document.getElementById(id);
const controls = byId("controls");
const statusMessage = byId("status");
const mode = byId("mode");
const sample = byId("sample");
const fileInput = byId("image-file");
const preview = byId("camera-preview");
const confidence = byId("confidence");
const overlap = byId("overlap");
const canvas = byId("result-image");
const context = canvas.getContext("2d");
const modelCanvas = document.createElement("canvas");
modelCanvas.width = modelCanvas.height = INPUT_SIZE;
const modelContext = modelCanvas.getContext("2d", { willReadFrequently: true });

let plateModel;
let characterModel;
let currentImage;

function showStatus(message, error = false) {
  statusMessage.textContent = message;
  statusMessage.classList.toggle("error", error);
}

async function loadModel(runName) {
  const response = await fetch(
    MODEL_ROOT + "/" + runName + "/weights/best.onnx",
  );
  if (!response.ok)
    throw new Error(
      "Could not load " + runName + " weights (HTTP " + response.status + ").",
    );
  return response.arrayBuffer();
}

async function openModels(plateWeights, characterWeights, executionProviders) {
  const options = { executionProviders };
  const plate = await ort.InferenceSession.create(plateWeights, options);
  try {
    const characters = await ort.InferenceSession.create(
      characterWeights,
      options,
    );
    return [plate, characters];
  } catch (error) {
    await plate.release();
    throw error;
  }
}

async function initialize() {
  try {
    if (!window.ort)
      throw new Error(
        "ONNX Runtime Web is missing. See the local setup instructions in the README.",
      );
    ort.env.wasm.wasmPaths = new URL(
      "./node_modules/onnxruntime-web/dist/",
      document.baseURI,
    ).href;
    // GitHub Pages does not set the headers required for multiple WebAssembly threads.
    ort.env.wasm.numThreads = 1;

    const weights = await Promise.all([
      loadModel("license_plate_yolo"),
      loadModel("plate_character_yolo"),
    ]);
    showStatus("Starting the model runtime…");

    if (navigator.gpu) {
      try {
        [plateModel, characterModel] = await openModels(...weights, [
          "webgpu",
          "wasm",
        ]);
      } catch (error) {
        console.warn(
          "WebGPU initialization failed. Trying WebAssembly.",
          error,
        );
      }
    }
    if (!plateModel) {
      [plateModel, characterModel] = await openModels(...weights, ["wasm"]);
    }

    controls.disabled = false;
    showStatus("Ready. Choose a sample or an image to get started.");
  } catch (error) {
    showStatus("Could not start the demo. " + error.message, true);
  }
}

function preprocess(image, crop, placement) {
  const { left, top, width, height } = placement;
  modelContext.fillStyle = "#727272";
  modelContext.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
  modelContext.drawImage(
    image,
    crop.x1,
    crop.y1,
    crop.x2 - crop.x1,
    crop.y2 - crop.y1,
    left,
    top,
    width,
    height,
  );

  const { data } = modelContext.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);
  const pixels = INPUT_SIZE * INPUT_SIZE;
  const rgb = new Float32Array(3 * pixels);
  for (let i = 0; i < pixels; i++) {
    rgb[i] = data[4 * i] / 255;
    rgb[pixels + i] = data[4 * i + 1] / 255;
    rgb[2 * pixels + i] = data[4 * i + 2] / 255;
  }
  return new ort.Tensor("float32", rgb, [1, 3, INPUT_SIZE, INPUT_SIZE]);
}

function intersectionOverUnion(a, b) {
  const width = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const height = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const intersection = width * height;
  const area = (box) => (box.x2 - box.x1) * (box.y2 - box.y1);
  return intersection / (area(a) + area(b) - intersection);
}

async function detect(model, image, crop, labels, threshold, maxOverlap) {
  const cropWidth = crop.x2 - crop.x1;
  const cropHeight = crop.y2 - crop.y1;
  const scale = INPUT_SIZE / Math.max(cropWidth, cropHeight);
  const width = Math.max(1, Math.round(cropWidth * scale));
  const height = Math.max(1, Math.round(cropHeight * scale));
  const left = Math.floor((INPUT_SIZE - width) / 2);
  const top = Math.floor((INPUT_SIZE - height) / 2);
  const images = preprocess(image, crop, { left, top, width, height });
  const { output0 } = await model.run({ images });
  const { data, dims } = output0;
  const [batch, channels, anchors] = dims;
  if (batch !== 1 || channels !== 4 + labels.length || !anchors) {
    throw new Error("Unexpected model output shape.");
  }

  const boxes = [];
  for (let i = 0; i < anchors; i++) {
    let score = threshold;
    let label;
    for (let j = 0; j < labels.length; j++) {
      const classScore = data[(4 + j) * anchors + i];
      if (classScore > score) {
        score = classScore;
        label = labels[j];
      }
    }
    if (label === undefined) continue;

    const x = data[i] - left;
    const y = data[anchors + i] - top;
    const halfWidth = data[2 * anchors + i] / 2;
    const halfHeight = data[3 * anchors + i] / 2;
    const x1 = Math.max(
      crop.x1,
      crop.x1 + ((x - halfWidth) * cropWidth) / width,
    );
    const y1 = Math.max(
      crop.y1,
      crop.y1 + ((y - halfHeight) * cropHeight) / height,
    );
    const x2 = Math.min(
      crop.x2,
      crop.x1 + ((x + halfWidth) * cropWidth) / width,
    );
    const y2 = Math.min(
      crop.y2,
      crop.y1 + ((y + halfHeight) * cropHeight) / height,
    );
    if (x2 > x1 && y2 > y1) boxes.push({ x1, y1, x2, y2, score, label });
  }

  // Keep the strongest box when multiple predictions overlap.
  boxes.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const box of boxes) {
    if (!kept.some((other) => intersectionOverUnion(box, other) > maxOverlap))
      kept.push(box);
  }
  return kept;
}

const centerX = (box) => (box.x1 + box.x2) / 2;
const centerY = (box) => (box.y1 + box.y2) / 2;
const isDigit = (box) => box != null && /^[0-9]$/.test(box.label);

function parseRegistration(characters) {
  const [first, second, letter, third, fourth, fifth, ...rightSide] =
    characters;
  if (
    !letter ||
    isDigit(letter) ||
    ![first, second, third, fourth, fifth].every(isDigit)
  )
    return null;

  // The region is the top row of the right-hand box. Extra digits can sit underneath.
  const cutoff = fifth.y1 + (fifth.y2 - fifth.y1) * 0.65;
  const regionCandidates = rightSide.filter(
    (box) => isDigit(box) && centerY(box) <= cutoff,
  );
  regionCandidates.sort((a, b) => centerY(a) - centerY(b));
  const [top] = regionCandidates;
  const region = regionCandidates.filter((box) => {
    const height = Math.min(top.y2 - top.y1, box.y2 - box.y1);
    return Math.abs(centerY(box) - centerY(top)) <= height * 0.6;
  });
  return {
    main: [[first, second], [letter], [third, fourth, fifth]],
    region:
      region.length === 2 ? region.sort((a, b) => centerX(a) - centerX(b)) : [],
  };
}

function displayCharacter(box) {
  if (isDigit(box)) return "۰۱۲۳۴۵۶۷۸۹"[Number(box.label)];
  return PERSIAN_LETTERS[box.label] ?? box.label;
}

async function readPlate(image, crop, threshold) {
  const characters = await detect(
    characterModel,
    image,
    crop,
    CLASSES,
    threshold,
    0.4,
  );
  return characters.sort((a, b) => centerX(a) - centerX(b));
}

async function analyze(image) {
  const start = performance.now();
  const { width, height } = image;
  const bounds = { x1: 0, y1: 0, x2: width, y2: height };
  const threshold = Number(confidence.value);
  const selectedMode = mode.value;
  let plate;
  let characters = [];
  let pipeline = "Vehicle photo";

  if (
    selectedMode === "ocr" ||
    (selectedMode === "auto" && width / height >= 2)
  ) {
    characters = await readPlate(image, bounds, threshold);
    if (selectedMode === "ocr" || parseRegistration(characters))
      pipeline = "Cropped plate";
  }

  if (pipeline === "Vehicle photo") {
    [plate] = await detect(
      plateModel,
      image,
      bounds,
      ["Plate"],
      threshold,
      Number(overlap.value),
    );
    characters = [];
    if (plate) {
      const padX = (plate.x2 - plate.x1) * 0.05;
      const padY = (plate.y2 - plate.y1) * 0.05;
      characters = await readPlate(
        image,
        {
          x1: Math.max(0, plate.x1 - padX),
          y1: Math.max(0, plate.y1 - padY),
          x2: Math.min(width, plate.x2 + padX),
          y2: Math.min(height, plate.y2 + padY),
        },
        threshold,
      );
    }
  }

  canvas.width = width;
  canvas.height = height;
  context.drawImage(image, 0, 0);
  if (plate) drawBox(plate, "#5bea96");
  for (const character of characters) drawBox(character, "#72c8ff");
  canvas.hidden = false;
  byId("placeholder").hidden = true;
  byId("download").hidden = false;
  renderRegistration(characters, pipeline === "Vehicle photo" && !plate);
  showStatus(
    pipeline +
      " processed in " +
      Math.round(performance.now() - start) +
      " ms.",
  );
}

function drawBox(box, color) {
  const fontSize = Math.max(11, Math.round(canvas.width / 70));
  const label = box.label + " " + Math.round(box.score * 100) + "%";
  context.lineWidth = Math.max(2, Math.round(canvas.width / 400));
  context.strokeStyle = color;
  context.strokeRect(box.x1, box.y1, box.x2 - box.x1, box.y2 - box.y1);
  context.font = "bold " + fontSize + "px system-ui";
  const top = Math.max(0, box.y1 - fontSize - 4);
  context.fillStyle = "#101824";
  context.fillRect(
    box.x1,
    top,
    context.measureText(label).width + 6,
    fontSize + 4,
  );
  context.fillStyle = color;
  context.fillText(label, box.x1 + 3, top + fontSize);
}

function renderRegistration(characters, noPlate) {
  const display = byId("plate");
  const registration = byId("registration");
  const table = byId("detections");
  const rows = table.tBodies[0];
  const parsed = parseRegistration(characters);
  display.replaceChildren();
  rows.replaceChildren();
  display.hidden = characters.length === 0;
  table.hidden = characters.length === 0;

  const groups = parsed
    ? [...parsed.main, parsed.region]
    : characters.map((box) => [box]);
  for (const group of groups.filter((group) => group.length > 0)) {
    const part = document.createElement("bdi");
    part.textContent = group.map(displayCharacter).join("");
    if (group === parsed?.region) part.className = "region";
    display.append(part);
  }

  if (parsed) {
    const code = groups
      .flat()
      .map((box) => box.label)
      .join("");
    registration.textContent = parsed.region.length
      ? code
      : code + " (region unavailable)";
  } else if (characters.length) {
    registration.textContent =
      "Registration incomplete. Detected characters are shown below.";
  } else {
    registration.textContent = noPlate
      ? "No plate detected."
      : "No characters detected.";
  }

  for (const box of characters) {
    const row = rows.insertRow();
    row.insertCell().textContent = displayCharacter(box);
    row.insertCell().textContent = box.label;
    row.insertCell().textContent = (box.score * 100).toFixed(1) + "%";
  }
}

async function withControlsDisabled(action) {
  controls.disabled = true;
  try {
    await action();
  } catch (error) {
    showStatus(error.message, true);
  } finally {
    controls.disabled = false;
  }
}

async function loadImage(url) {
  const image = new Image();
  image.src = url;
  await image.decode();
  currentImage = image;
  await analyze(image);
}

async function rerun() {
  if (currentImage) await withControlsDisabled(() => analyze(currentImage));
}

sample.addEventListener("change", () => {
  if (!sample.value) return;
  fileInput.value = "";
  mode.value = sample.value.startsWith("car_") ? "full" : "ocr";
  withControlsDisabled(() => loadImage("./samples/" + sample.value));
});

fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  if (!file) return;
  sample.value = "";
  mode.value = "auto";
  const url = URL.createObjectURL(file);
  withControlsDisabled(async () => {
    try {
      await loadImage(url);
    } finally {
      URL.revokeObjectURL(url);
    }
  });
});

mode.addEventListener("change", rerun);
for (const slider of [confidence, overlap]) {
  slider.addEventListener("input", () => {
    byId(slider.id + "-value").value = Number(slider.value).toFixed(2);
  });
  slider.addEventListener("change", rerun);
}

byId("start-camera").addEventListener("click", () =>
  withControlsDisabled(async () => {
    if (!navigator.mediaDevices?.getUserMedia)
      throw new Error("Camera access requires HTTPS or localhost.");
    preview.srcObject = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment" },
    });
    byId("camera").hidden = false;
    byId("start-camera").hidden = true;
  }),
);

function closeCamera() {
  preview.srcObject?.getTracks().forEach((track) => track.stop());
  preview.srcObject = null;
  byId("camera").hidden = true;
  byId("start-camera").hidden = false;
}

byId("stop-camera").addEventListener("click", closeCamera);
window.addEventListener("pagehide", closeCamera);
byId("capture").addEventListener("click", () =>
  withControlsDisabled(async () => {
    if (!preview.videoWidth) throw new Error("The camera is still starting.");
    const photo = document.createElement("canvas");
    photo.width = preview.videoWidth;
    photo.height = preview.videoHeight;
    photo.getContext("2d").drawImage(preview, 0, 0);
    closeCamera();
    sample.value = fileInput.value = "";
    mode.value = "auto";
    currentImage = photo;
    await analyze(photo);
  }),
);

byId("download").addEventListener("click", () => {
  const link = document.createElement("a");
  link.download = "plate-detection-result.png";
  link.href = canvas.toDataURL("image/png");
  link.click();
});

initialize();
