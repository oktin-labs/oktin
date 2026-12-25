# Hugging Face *Local Apps* Submission (`huggingface/huggingface.js`)

Submitted upstream entry for [`huggingface/huggingface.js`](https://github.com/huggingface/huggingface.js) at `packages/tasks/src/local-apps.ts` so SafeTensors model pages on Hugging Face can surface Oktin directly.

- **Upstream PR:** https://github.com/huggingface/huggingface.js/pull/3133 (`alifakbxr:feat/add-oktin-local-app` → `huggingface:main`)
- **Status:** Open, awaiting upstream review. Non-NVIDIA backends remain *CI-checked, awaiting hardware receipts*.

## Highlights

- **Direct SafeTensors loading:** Pulls and runs Hugging Face `SafeTensors` checkpoints (single or sharded) with no GGUF conversion step.
- **CLI one-liner:** `oktin run <owner/repo> "<prompt>"` auto-pulls and runs the model on the best detected backend.
- **Pure headless engine:** `1.50 MiB` CUDA+NVRTC / `1.13 MiB` CPU-only Rust binary (`30` crates total) with zero chat UI, Python, Docker, or agent bloat.
- **Permissive license:** Dual-licensed under `Apache-2.0 OR MIT`.

## Submitted Snippet (`packages/tasks/src/local-apps.ts`)

```ts
function isOktinModel(model: ModelData): boolean {
	return isTransformersModel(model) && model.tags.includes("safetensors") && model.pipeline_tag === "text-generation";
}

const snippetOktin = (model: ModelData): LocalAppSnippet[] => [
	{
		title: "Run with Oktin CLI",
		setup: "curl -fsSL https://raw.githubusercontent.com/oktin-labs/oktin/main/install.sh | bash",
		content: [
			"# Load Hugging Face SafeTensors directly (no GGUF conversion):",
			`oktin run ${model.id} "Explain Rust ownership."`,
		].join("\n"),
	},
	{
		title: "Start local OpenAI-compatible API",
		setup: "curl -fsSL https://raw.githubusercontent.com/oktin-labs/oktin/main/install.sh | bash",
		content: [
			`oktin serve --model ${model.id} --device auto --quant q4`,
			"oktin-edge --bind 127.0.0.1:8080 --no-auth-loopback",
		].join("\n"),
	},
];

oktin: {
	prettyLabel: "Oktin",
	docsUrl: "https://github.com/oktin-labs/oktin",
	mainTask: "text-generation",
	displayOnModelPage: isOktinModel,
	snippet: snippetOktin,
},
```
