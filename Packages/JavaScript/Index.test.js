import test from "node:test";
import assert from "node:assert/strict";

import { CARE } from "./Index.js";

test("int64 tensor preserves shape and values", () => {
  class MockTensor {
    constructor(type, data, dims) {
      this.type = type;
      this.data = data;
      this.dims = dims;
    }
  }
  const care = new CARE(null, null, {}, {}, "WASM", { Tensor: MockTensor });
  const tensor = care.ToInt64Tensor([2, 4, 8, 16], [1, 4]);
  assert.equal(tensor.type, "int64");
  assert.deepEqual(tensor.dims, [1, 4]);
  assert.deepEqual(Array.from(tensor.data), [2n, 4n, 8n, 16n]);
});

test("sigmoid produces a bounded probability", () => {
  assert.equal(CARE.Sigmoid(0), 0.5);
  assert.ok(CARE.Sigmoid(20) > 0.99);
  assert.ok(CARE.Sigmoid(-20) < 0.01);
});

test("score preserves training lengths and hides unsupported categories", async () => {
  class MockTensor {
    constructor(type, data, dims) {
      this.type = type;
      this.data = data;
      this.dims = dims;
    }
  }
  const calls = [];
  const tokenizer = Object.assign(
    (prompts, options) => {
      calls.push({ prompts, options });
      return {
        input_ids: {
          data: new BigInt64Array(prompts.length * options.max_length).fill(1n),
        },
        attention_mask: {
          data: new BigInt64Array(prompts.length * options.max_length).fill(1n),
        },
      };
    },
    { pad_token_id: 0, sep_token: "[SEP]" },
  );
  const session = {
    async run(inputs) {
      assert.deepEqual(inputs.input_ids.dims, [1, 5, 512]);
      return {
        Harm: { data: new Float32Array([0]) },
        Categories: { data: new Float32Array(7) },
        Severity: { data: new Float32Array([1, 0, -1]) },
        Targeted: { data: new Float32Array([0]) },
        Escalation: { data: new Float32Array([0]) },
      };
    },
  };
  const config = {
    ModelVersion: "test",
    MaxMessageLength: 256,
    MaxContextLength: 512,
    SupportedCategories: ["Harassment", "Threat", "IdentityAttack", "Sexual"],
  };
  const care = new CARE(
    session,
    tokenizer,
    {},
    config,
    "WASM",
    { Tensor: MockTensor },
  );

  const result = await care.Score("sample message");

  assert.deepEqual(
    calls.map((call) => call.options.max_length),
    [256, 512],
  );
  assert.equal(result.Categories.Harassment, 0.5);
  assert.equal(result.Categories.Doxxing, null);
});
