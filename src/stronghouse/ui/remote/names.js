// Short model names for a phone screen, and which vault files are worth listing.
"use strict";

// "…/Huihui-X-ggml-model-Q2_K.gguf" -> "X · Q2_K"
function shortName(path) {
  const file = (path || "").split("/").pop()
    .replace(/\.gguf$/i, "")
    .replace(/-\d{5}-of-\d{5}$/, "")
    .replace(/^(huihui-ai_|huihui-)/i, "")
    .replace(/-ggml-model(?=-|$)/i, "");
  return file.replace(/[-.]((?:UD-)?(?:I?Q\d\w*|BF16|F16|F32))$/i, " · $1");
}

// Add-on files (vision, patches) have no architecture and cannot be loaded. The same
// file indexed twice is shown once, keeping the newest entry.
function loadableModels(models) {
  const unique = new Map();
  for (const model of models.filter((m) => m.architecture)) {
    unique.set(`${model.repo_id}/${model.filename}/${model.size_bytes}`, model);
  }
  return [...unique.values()];
}
