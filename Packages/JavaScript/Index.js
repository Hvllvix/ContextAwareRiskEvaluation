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
  constructor(session, calibration, config, runtime, runtimeModule) {
    this.Session = session;
    this.Calibration = calibration;
    this.Config = config;
    this.Runtime = runtime;
    this.RuntimeModule = runtimeModule;
  }

  static async Load(repository, onStatus = () => {}) {
    if (typeof repository !== "string" || !repository.trim()) {
      throw new TypeError("A local model URL or Hugging Face model repository is required.");
    }

    const repositoryUrl = CARE.ResolveModelBaseUrl(repository);
    onStatus("Loading model metadata…");
    const [calibration, config] = await Promise.all([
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
        runtimeModule.env.wasm.wasmPaths = ortWasm.env.wasm.wasmPaths;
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
      throw new Error("The model repository has invalid sequence length metadata.");
    }
    if (
      !Number.isInteger(config.WordVocabularySize) ||
      !Number.isInteger(config.CharacterVocabularySize) ||
      !Number.isInteger(config.CharacterNgramLimit) ||
      config.WordVocabularySize < 2 ||
      config.CharacterVocabularySize < 2 ||
      config.CharacterNgramLimit < 1
    ) {
      throw new Error("The model repository has invalid character feature metadata.");
    }
    return new CARE(
      session,
      calibration.Temperatures,
      config,
      runtime,
      runtimeModule,
    );
  }

  static ResolveModelBaseUrl(source) {
    const trimmed = source.trim().replace(/\/+$/u, "");
    if (trimmed.startsWith("/") || /^https?:\/\//iu.test(trimmed)) {
      return trimmed;
    }
    return `https://huggingface.co/${trimmed}/resolve/main`;
  }

  async Score(text, context = []) {
    if (typeof text !== "string" || !text.trim()) {
      throw new TypeError("text must be a non-empty string.");
    }
    if (!Array.isArray(context) || context.some((turn) => typeof turn !== "string")) {
      throw new TypeError("context must be an array of strings.");
    }

    const recentContext = context.slice(-3);
    const started = performance.now();
    const message = CARE.Encode(
      text,
      this.Config.MaxMessageLength,
      this.Config,
    );
    const thread = CARE.EncodeContext(
      [...recentContext, text],
      this.Config.MaxContextLength,
      this.Config,
    );
    const outputs = await this.Session.run({
      message_word_ids: this.ToInt64Tensor(
        message.WordIds,
        [1, this.Config.MaxMessageLength],
      ),
      message_character_ids: this.ToInt64Tensor(
        message.CharacterIds,
        [1, this.Config.MaxMessageLength, this.Config.CharacterNgramLimit],
      ),
      context_word_ids: this.ToInt64Tensor(
        thread.WordIds,
        [1, this.Config.MaxContextLength],
      ),
      context_character_ids: this.ToInt64Tensor(
        thread.CharacterIds,
        [1, this.Config.MaxContextLength, this.Config.CharacterNgramLimit],
      ),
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

  static Encode(text, maximumLength, config) {
    const normalized = text
      .normalize("NFKC")
      .replace(/[\u200b\u200c\u200d\ufeff]/gu, "")
      .toLowerCase();
    const tokens = normalized.match(/\S+/gu) ?? ["<empty>"];
    const wordIds = [];
    const characterRows = [];
    for (const token of tokens.slice(-maximumLength)) {
      wordIds.push(
        CARE.HashBucket(token, config.WordVocabularySize - 1),
      );
      const features = CARE.CharacterNgramIds(token, config);
      characterRows.push([
        ...features,
        ...new Array(config.CharacterNgramLimit - features.length).fill(0),
      ]);
    }
    const missing = maximumLength - wordIds.length;
    return {
      WordIds: [...new Array(missing).fill(0), ...wordIds],
      CharacterIds: [
        ...new Array(missing * config.CharacterNgramLimit).fill(0),
        ...characterRows.flat(),
      ],
    };
  }

  static EncodeContext(turns, maximumLength, config) {
    const features = [];
    const characters = [];
    const recentTurns = turns.slice(-4);
    for (let index = 0; index < recentTurns.length; index += 1) {
      if (index > 0) {
        features.push(config.WordVocabularySize - 1);
        characters.push(new Array(config.CharacterNgramLimit).fill(0));
      }
      const encoded = CARE.Encode(
        recentTurns[index],
        maximumLength,
        config,
      );
      for (let token = 0; token < maximumLength; token += 1) {
        const wordId = encoded.WordIds[token];
        if (wordId !== 0) {
          features.push(wordId);
          characters.push(
            encoded.CharacterIds.slice(
              token * config.CharacterNgramLimit,
              (token + 1) * config.CharacterNgramLimit,
            ),
          );
        }
      }
    }
    const selectedWords = features.slice(-maximumLength);
    const selectedCharacters = characters.slice(-maximumLength);
    const missing = maximumLength - selectedWords.length;
    return {
      WordIds: [...new Array(missing).fill(0), ...selectedWords],
      CharacterIds: [
        ...new Array(missing * config.CharacterNgramLimit).fill(0),
        ...selectedCharacters.flat(),
      ],
    };
  }

  static CharacterNgramIds(token, config) {
    const characters = Array.from(`<${token}>`);
    const result = [];
    const seen = new Set();
    for (const size of [3, 4, 5]) {
      for (let start = 0; start + size <= characters.length; start += 1) {
        const bucket = CARE.HashBucket(
          characters.slice(start, start + size).join(""),
          config.CharacterVocabularySize,
        );
        if (!seen.has(bucket)) {
          seen.add(bucket);
          result.push(bucket);
          if (result.length === config.CharacterNgramLimit) {
            return result;
          }
        }
      }
    }
    return result;
  }

  static HashBucket(value, bucketCount) {
    let hash = 2166136261;
    for (const byte of new TextEncoder().encode(value)) {
      hash = Math.imul(hash ^ byte, 16777619) >>> 0;
    }
    return 1 + (hash % (bucketCount - 1));
  }

  ToInt64Tensor(values, dimensions) {
    const data = BigInt64Array.from(values, (value) => BigInt(value));
    return new this.RuntimeModule.Tensor("int64", data, dimensions);
  }

  static Sigmoid(value) {
    return 1 / (1 + Math.exp(-value));
  }
}
