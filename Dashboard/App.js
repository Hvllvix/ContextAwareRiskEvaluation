import { CARE } from "care-risk";
import * as ortWasm from "onnxruntime-web";

ortWasm.env.wasm.wasmPaths = {
  mjs: "/care-runtime/ort-wasm-simd-threaded.mjs",
  wasm: "/care-runtime/ort-wasm-simd-threaded.wasm",
};

const LoadButton = document.querySelector("#load-model");
const ScoreButton = document.querySelector("#score-message");
const ThreadButton = document.querySelector("#score-thread");
const Status = document.querySelector("#model-status");
const Progress = document.querySelector("#model-progress");
const MessageInput = document.querySelector("#message-input");
const ContextInput = document.querySelector("#context-input");
const UseContext = document.querySelector("#use-context");
const ThreadInput = document.querySelector("#thread-input");
let Model = null;

UseContext.addEventListener("change", () => {
  ContextInput.disabled = !UseContext.checked;
});

LoadButton.addEventListener("click", async () => {
  Model = null;
  LoadButton.disabled = true;
  ScoreButton.disabled = true;
  ThreadButton.disabled = true;
  Progress.hidden = false;
  Progress.removeAttribute("value");
  Status.textContent = "Loading ONNX model and configuration…";
  try {
    Model = await CARE.Load(
      "/care-model",
      (message) => {
        Status.textContent = message;
      },
    );
    ScoreButton.disabled = false;
    ThreadButton.disabled = false;
    document.querySelector("#runtime-badge").textContent = Model.Runtime;
    Status.textContent = `Loaded ${Model.Config.ModelVersion}. Inference stays on this device.`;
  } catch (error) {
    Model = null;
    Status.textContent = `Model load failed: ${error.message}`;
  } finally {
    Progress.hidden = true;
    LoadButton.disabled = false;
  }
});

ScoreButton.addEventListener("click", async () => {
  await RunWithStatus(ScoreButton, async () => {
    const context = UseContext.checked
      ? ContextInput.value.split(/\r?\n/).map((turn) => turn.trim()).filter(Boolean)
      : [];
    const result = await Model.Score(MessageInput.value, context);
    RenderResult(result);
  });
});

ThreadButton.addEventListener("click", async () => {
  await RunWithStatus(ThreadButton, async () => {
    const turns = ThreadInput.value.split(/\r?\n/).map((turn) => turn.trim()).filter(Boolean);
    const result = await Model.ScoreConversation(turns);
    const container = document.querySelector("#thread-results");
    container.replaceChildren(
      ...result.Turns.map((turn, index) => {
        const row = document.createElement("p");
        row.textContent =
          `Turn ${index + 1}: harm ${FormatPercent(turn.Harm)}, ` +
          `escalation ${FormatPercent(turn.Escalation)}, ` +
          `cumulative risk ${FormatPercent(result.CumulativeRisk[index])}`;
        return row;
      }),
    );
  });
});

async function RunWithStatus(button, action) {
  button.disabled = true;
  try {
    await action();
  } catch (error) {
    Status.textContent = `Evaluation failed: ${error.message}`;
  } finally {
    button.disabled = false;
  }
}

function RenderResult(result) {
  document.querySelector("#harm-score").textContent = FormatPercent(result.Harm);
  document.querySelector("#harm-meter").style.width = FormatPercent(result.Harm);
  document.querySelector("#target-score").textContent = FormatPercent(result.Targeted);
  document.querySelector("#severity-score").textContent = `${result.Severity} / 3`;
  document.querySelector("#escalation-score").textContent = FormatPercent(result.Escalation);
  document.querySelector("#latency").textContent = `${result.LatencyMs} ms`;
  const categories = Object.entries(result.Categories).sort((left, right) => {
    if (left[1] === null) return 1;
    if (right[1] === null) return -1;
    return right[1] - left[1];
  });
  document.querySelector("#category-list").replaceChildren(
    ...categories.map(([name, value]) => {
      const item = document.createElement("li");
      const label = document.createElement("span");
      const score = document.createElement("strong");
      label.textContent = name;
      score.textContent = value === null ? "Not available" : FormatPercent(value);
      item.append(label, score);
      return item;
    }),
  );
  document.querySelector("#result-note").textContent =
    "Scores are model estimates, not decisions. Some categories lack training labels; span attribution is unavailable.";
}

function FormatPercent(value) {
  return `${Math.round(value * 100)}%`;
}
