import { AutoTokenizer } from "@huggingface/transformers";
import * as ortWasm from "onnxruntime-web";

const CategoryNames = [
  "Harassment",
  "Threat",
  "IdentityAttack",
  "Sexual",
  "Doxxing",
  "SelfHarm",
  "Cyberstalking",
];
const HeadNames = ["Harm", "Categories", "Severity", "Targeted", "Escalation"];

export class CARE {
  constructor(session, tokenizer, calibration, config, runtime, runtimeModule) {
    this.Session = session;
    this.Tokenizer = tokenizer;
    this.Calibration = calibration;
    this.Config = config;
    this.Runtime = runtime;
    this.RuntimeModule = runtimeModule;
  }

  static async Load(repository, onStatus = () => {}) {
    if (typeof repository !== "string" || !repository.trim()) {
      throw new TypeError("A public Hugging Face model repository is required.");
    }

    const repositoryUrl = `https://huggingface.co/${repository.trim()}/resolve/main`;
    onStatus("Loading tokenizer and model metadata…");
    const [tokenizer, calibration, config] = await Promise.all([
      AutoTokenizer.from_pretrained(repository.trim()),
      CARE.FetchJson(`${repositoryUrl}/Calibration.json`),
      CARE.FetchJson(`${repositoryUrl}/Model-Config.json`),
    ]);

    const modelUrl = `${repositoryUrl}/model.onnx`;
    onStatus("Downloading and initializing the ONNX model…");
    let session;
    let runtime = "WASM";
    let runtimeModule = ortWasm;
    if (typeof navigator !== "undefined" && navigator.gpu) {
      try {
        runtimeModule = await import("onnxruntime-web/webgpu");
        session = await runtimeModule.InferenceSession.create(modelUrl, {
          executionProviders: ["webgpu"],
        });
        runtime = "WebGPU";
      } catch (error) {
        onStatus(`WebGPU initialization failed (${error.message}); retrying with WASM.`);
        runtimeModule = ortWasm;
        session = await runtimeModule.InferenceSession.create(modelUrl, {
          executionProviders: ["wasm"],
        });
      }
    } else {
      session = await runtimeModule.InferenceSession.create(modelUrl, {
        executionProviders: ["wasm"],
      });
    }
    if (!calibration.Temperatures || !config.ModelVersion) {
      throw new Error("The model repository has incomplete calibration or model metadata.");
    }
    if (
      !Array.isArray(config.SupportedCategories) ||
      config.SupportedCategories.some((name) => !CategoryNames.includes(name)) ||
      new Set(config.SupportedCategories).size !== config.SupportedCategories.length
    ) {
      throw new Error("The model repository has invalid supported-category metadata.");
    }
    if (
      !Number.isInteger(config.MaxMessageLength) ||
      !Number.isInteger(config.MaxContextLength) ||
      config.MaxMessageLength <= 0 ||
      config.MaxContextLength < config.MaxMessageLength
    ) {
      throw new Error("The model repository has invalid tokenizer length metadata.");
    }
    return new CARE(
      session,
      tokenizer,
      calibration.Temperatures,
      config,
      runtime,
      runtimeModule,
    );
  }

  async Score(text, context = []) {
    if (typeof text !== "string" || !text.trim()) {
      throw new TypeError("text must be a non-empty string.");
    }
    if (!Array.isArray(context) || context.some((turn) => typeof turn !== "string")) {
      throw new TypeError("context must be an array of strings.");
    }

    const recentContext = context.slice(-3);
    const separator = this.Tokenizer.sep_token || "[SEP]";
    const prompts = [
      `[HARM] ${text}`,
      `[CAT] ${text}`,
      `[SEV] ${text}`,
      `[TGT] ${text}`,
      `[ESC] ${[...recentContext, text].join(` ${separator} `)}`,
    ];
    const messageLength = this.Config.MaxMessageLength;
    const contextLength = this.Config.MaxContextLength;
    const [messageEncoded, contextEncoded] = await Promise.all([
      this.Tokenizer(prompts.slice(0, 4), {
        max_length: messageLength,
        padding: "max_length",
        truncation: true,
      }),
      this.Tokenizer([prompts[4]], {
        max_length: contextLength,
        padding: "max_length",
        truncation: true,
      }),
    ]);
    const sequenceLength = Math.max(messageLength, contextLength);
    const inputIds = new Array(5 * sequenceLength).fill(
      this.Tokenizer.pad_token_id ?? 0,
    );
    const attentionMask = new Array(5 * sequenceLength).fill(0);
    for (let head = 0; head < 4; head += 1) {
      const sourceOffset = head * messageLength;
      const targetOffset = head * sequenceLength;
      for (let token = 0; token < messageLength; token += 1) {
        inputIds[targetOffset + token] =
          messageEncoded.input_ids.data[sourceOffset + token];
        attentionMask[targetOffset + token] =
          messageEncoded.attention_mask.data[sourceOffset + token];
      }
    }
    for (let token = 0; token < contextLength; token += 1) {
      const targetOffset = 4 * sequenceLength + token;
      inputIds[targetOffset] = contextEncoded.input_ids.data[token];
      attentionMask[targetOffset] = contextEncoded.attention_mask.data[token];
    }
    const inputIdsTensor = this.ToInt64Tensor(inputIds, [1, 5, sequenceLength]);
    const attentionMaskTensor = this.ToInt64Tensor(
      attentionMask,
      [1, 5, sequenceLength],
    );
    const markerPositions = this.ToInt64Tensor([1, 1, 1, 1, 1], [1, 5]);
    const started = performance.now();
    const outputs = await this.Session.run({
      input_ids: inputIdsTensor,
      attention_mask: attentionMaskTensor,
      marker_positions: markerPositions,
    });
    const latencyMs = performance.now() - started;
    const logits = Object.fromEntries(
      HeadNames.map((name) => {
        if (!outputs[name]) {
          throw new Error(`The ONNX model is missing the ${name} output.`);
        }
        return [name, Array.from(outputs[name].data, Number)];
      }),
    );
    const temperatures = this.Calibration;
    const harm = CARE.Sigmoid(logits.Harm[0] / (temperatures.Harm || 1));
    const categories = logits.Categories.map((value) =>
      CARE.Sigmoid(value / (temperatures.Categories || 1)),
    );
    const severityThresholds = logits.Severity.map((value) =>
      CARE.Sigmoid(value / (temperatures.Severity || 1)),
    );
    const severityProbabilities = [
      1 - severityThresholds[0],
      severityThresholds[0] - severityThresholds[1],
      severityThresholds[1] - severityThresholds[2],
      severityThresholds[2],
    ].map((probability) => Math.max(0, probability));
    const severityTotal = severityProbabilities.reduce((total, value) => total + value, 0);
    if (!Number.isFinite(severityTotal) || severityTotal <= 0) {
      throw new Error("The model returned invalid ordinal severity probabilities.");
    }
    const severity = severityProbabilities.indexOf(Math.max(...severityProbabilities));

    return {
      Harm: harm,
      Categories: Object.fromEntries(
        CategoryNames.map((name, index) => [
          name,
          this.Config.SupportedCategories.includes(name) ? categories[index] : null,
        ]),
      ),
      Severity: severity,
      Targeted: CARE.Sigmoid(logits.Targeted[0] / (temperatures.Targeted || 1)),
      Escalation: CARE.Sigmoid(logits.Escalation[0] / (temperatures.Escalation || 1)),
      Spans: [],
      LatencyMs: Math.round(latencyMs * 100) / 100,
      ModelVersion: this.Config.ModelVersion,
    };
  }

  async ScoreConversation(turns) {
    if (!Array.isArray(turns) || !turns.length) {
      throw new TypeError("turns must be a non-empty array of strings.");
    }
    const results = [];
    for (let index = 0; index < turns.length; index += 1) {
      results.push(await this.Score(turns[index], turns.slice(Math.max(0, index - 3), index)));
    }
    let maximumRisk = 0;
    const cumulativeRisk = results.map((result) => {
      maximumRisk = Math.max(maximumRisk, result.Harm);
      return maximumRisk;
    });
    return {
      Turns: results,
      HarmCurve: results.map((result) => result.Harm),
      EscalationCurve: results.map((result) => result.Escalation),
      CumulativeRisk: cumulativeRisk,
      ModelVersion: this.Config.ModelVersion,
    };
  }

  static async FetchJson(url) {
    const response = await fetch(url);
    if (!response.ok) {
      throw new Error(`Could not load ${url}: HTTP ${response.status}`);
    }
    return response.json();
  }

  ToInt64Tensor(values, dimensions) {
    const data = BigInt64Array.from(values, (value) => BigInt(value));
    return new this.RuntimeModule.Tensor("int64", data, dimensions);
  }

  static Sigmoid(value) {
    return 1 / (1 + Math.exp(-value));
  }
}
