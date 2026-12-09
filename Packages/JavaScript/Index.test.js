import test from "node:test";
import assert from "node:assert/strict";

import { CARE } from "./Index.js";

const config = {
  ModelVersion: "test",
  MaxMessageLength: 8,
  MaxContextLength: 12,
  WordVocabularySize: 32768,
  CharacterVocabularySize: 65536,
  CharacterNgramLimit: 16,
  SupportedCategories: ["Harassment", "Threat", "IdentityAttack", "Sexual"],
};

class MockTensor {
  constructor(type, data, dims) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }
}

test("int64 tensor preserves shape and values", () => {
  const care = new CARE(null, {}, config, "WASM", { Tensor: MockTensor });
  const tensor = care.ToInt64Tensor([2, 4, 8, 16], [1, 4]);
  assert.equal(tensor.type, "int64");
  assert.deepEqual(tensor.dims, [1, 4]);
  assert.deepEqual(Array.from(tensor.data), [2n, 4n, 8n, 16n]);
});

test("hash features are deterministic and include character n-grams", () => {
  const first = CARE.Encode("HÄRM!", 8, config);
  const second = CARE.Encode("HÄRM!", 8, config);
  assert.deepEqual(first, second);
  assert.equal(first.WordIds.length, 8);
  assert.equal(first.CharacterIds.length, 8 * config.CharacterNgramLimit);
  assert.equal(first.WordIds[7], 28115);
  assert.deepEqual(first.CharacterIds.slice(-16), [
    44745,
    59746,
    3790,
    48500,
    32642,
    17699,
    52375,
    57031,
    28389,
    23878,
    47459,
    800,
    0,
    0,
    0,
    0,
  ]);
});

test("score preserves output schema and passes compact message/context inputs", async () => {
  const session = {
    async run(inputs) {
      assert.deepEqual(inputs.message_word_ids.dims, [1, 8]);
      assert.deepEqual(inputs.message_character_ids.dims, [1, 8, 16]);
      assert.deepEqual(inputs.context_word_ids.dims, [1, 12]);
      assert.deepEqual(inputs.context_character_ids.dims, [1, 12, 16]);
      assert.equal(inputs.context_character_ids.data.length, 12 * 16);
      return {
        Harm: { data: new Float32Array([0]) },
        Categories: { data: new Float32Array(7) },
        Severity: { data: new Float32Array([1, 0, -1]) },
        Targeted: { data: new Float32Array([0]) },
        Escalation: { data: new Float32Array([0]) },
      };
    },
  };
  const care = new CARE(
    session,
    {},
    config,
    "WASM",
    { Tensor: MockTensor },
  );

  const result = await care.Score("sample message", ["prior turn"]);

  assert.equal(result.Categories.Harassment, 0.5);
  assert.equal(result.Categories.Doxxing, null);
});

test("sigmoid produces a bounded probability", () => {
  assert.equal(CARE.Sigmoid(0), 0.5);
  assert.ok(CARE.Sigmoid(20) > 0.99);
  assert.ok(CARE.Sigmoid(-20) < 0.01);
});

test("model loading accepts a local checkpoint URL or Hugging Face repository", () => {
  assert.equal(CARE.ResolveModelBaseUrl("/care-model/"), "/care-model");
  assert.equal(
    CARE.ResolveModelBaseUrl("owner/CARE-Model-v2"),
    "https://huggingface.co/owner/CARE-Model-v2/resolve/main",
  );
});
