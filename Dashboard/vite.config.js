import { createReadStream, existsSync, statSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

const RepositoryRoot = resolve(fileURLToPath(new URL("..", import.meta.url)));
const ModelRoot = resolve(
  RepositoryRoot,
  "Models",
  "Checkpoints",
  "CARE-Model-v1",
);
const RuntimeRoot = resolve(
  RepositoryRoot,
  "Dashboard",
  "node_modules",
  "onnxruntime-web",
  "dist",
);
const LocalAssets = {
  "/care-model": {
    "/Calibration.json": {
      Name: "Calibration.json",
      ContentType: "application/json",
    },
    "/Model-Config.json": {
      Name: "Model-Config.json",
      ContentType: "application/json",
    },
    "/model.onnx": {
      Name: "model.onnx",
      ContentType: "application/octet-stream",
    },
  },
  "/care-runtime": {
    "/ort-wasm-simd-threaded.mjs": {
      Name: "ort-wasm-simd-threaded.mjs",
      ContentType: "text/javascript",
    },
    "/ort-wasm-simd-threaded.wasm": {
      Name: "ort-wasm-simd-threaded.wasm",
      ContentType: "application/wasm",
    },
  },
};

function ServeLocalAssets(root, assets) {
  return (request, response, next) => {
    if (request.method !== "GET" && request.method !== "HEAD") {
      next();
      return;
    }

    const requestPath = new URL(request.url || "/", "http://localhost").pathname;
    const asset = assets[requestPath];
    if (!asset) {
      next();
      return;
    }

    const assetPath = resolve(root, asset.Name);
    if (!existsSync(assetPath)) {
      response.statusCode = 404;
      response.end(`Missing local CARE asset: ${asset.Name}`);
      return;
    }

    response.statusCode = 200;
    response.setHeader("Content-Type", asset.ContentType);
    response.setHeader("Content-Length", statSync(assetPath).size);
    response.setHeader("Cache-Control", "no-store");
    if (request.method === "HEAD") {
      response.end();
      return;
    }

    const stream = createReadStream(assetPath);
    stream.on("error", next);
    stream.pipe(response);
  };
}

function ServeLocalCheckpoint() {
  const ServeModelAsset = ServeLocalAssets(ModelRoot, LocalAssets["/care-model"]);
  const ServeRuntimeAsset = ServeLocalAssets(RuntimeRoot, LocalAssets["/care-runtime"]);
  return {
    name: "care-local-checkpoint",
    configureServer(server) {
      server.middlewares.use("/care-model", ServeModelAsset);
      server.middlewares.use("/care-runtime", ServeRuntimeAsset);
    },
    configurePreviewServer(server) {
      server.middlewares.use("/care-model", ServeModelAsset);
      server.middlewares.use("/care-runtime", ServeRuntimeAsset);
    },
  };
}

export default defineConfig({
  plugins: [ServeLocalCheckpoint()],
});
