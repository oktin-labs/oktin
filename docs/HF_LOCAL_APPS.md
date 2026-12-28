# Hugging Face *Local Apps* Submission (`huggingface/huggingface.js`)

Submitted upstream entry for [`huggingface/huggingface.js`](https://github.com/huggingface/huggingface.js) at `packages/tasks/src/local-apps.ts` so SafeTensors model pages on Hugging Face can surface Oktin directly.

- **Upstream PR:** https://github.com/huggingface/huggingface.js/pull/3133 (`alifakbxr:feat/add-oktin-local-app` → `huggingface:main`)
- **Status:** Open, awaiting upstream review. Non-NVIDIA backends remain *CI-checked, awaiting hardware receipts* (except partial ROCm/HIP receipts: dual-GPU detection on R9700 + RX 7800 XT, PR #49, and raw HIP kernels on RX 9070 XT, #53; daemon `Q4_G64` ROCm dispatch & 6-kernel live HIP parity are wired in #65, awaiting live hardware verification in #54).

## Highlights

- **Direct SafeTensors loading:** Pulls and runs standard decoder-only Hugging Face `SafeTensors` checkpoints (single or sharded) with no GGUF conversion step. Pre-quantized packed checkpoints (`AWQ`/`GPTQ`), `PEFT` adapters, and custom `auto_map` Python code are excluded.
- **CLI one-liner:** `oktin run <owner/repo> "<prompt>"` auto-pulls and runs the model on the best detected backend.
- **Headless engine:** `1.603 MiB` CUDA+NVRTC (dynamically loads host NVIDIA driver) / `1.192 MiB` CPU-only Rust binary (`30` crates total) with zero chat UI, Python, Docker, or agent bloat.
- **Permissive license:** Licensed under `Apache-2.0`.

## Submitted Snippet (`packages/tasks/src/local-apps.ts`)

```ts
function isOktinModel(model: ModelData): boolean {
	return (
		isTransformersModel(model) &&
		model.tags.includes("safetensors") &&
		model.pipeline_tag === "text-generation" &&
		!model.config?.quantization_config &&
		!model.config?.auto_map &&
		!model.config?.peft
	);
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
			`# Terminal 1: start the Oktin inference daemon\noktin serve --model ${model.id} --device auto --quant q4`,
			"# Terminal 2: start the local OpenAI/Anthropic HTTP gateway\noktin-edge --bind 127.0.0.1:8080 --no-auth-loopback",
		],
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
