import { useState, type FormEvent } from "react";
import type { ModelKey } from "../api";

export const PRESETS: { label: string; prompt: string; gen: number }[] = [
  { label: "Eiffel Tower → Paris", prompt: "The Eiffel Tower is in the city of", gen: 0 },
  { label: "Translation", prompt: 'English: "The cat is sleeping." Français: "Le', gen: 6 },
  { label: "Induction", prompt: "Zorbit quexl plin 4821 marrow. Zorbit quexl plin 4821 marrow. Zorbit quexl", gen: 4 },
  { label: "Arithmetic", prompt: "23 + 19 =", gen: 3 },
  { label: "Multilingual", prompt: "La capitale de l'Allemagne est", gen: 2 },
  { label: "Code", prompt: "def fibonacci(n):\n    if n < 2:\n        return", gen: 8 },
];

type Props = {
  busy: boolean;
  onRun: (prompt: string, gen: number, model: ModelKey) => void;
};

export function PromptBar({ busy, onRun }: Props) {
  const [prompt, setPrompt] = useState(PRESETS[0].prompt);
  const [gen, setGen] = useState(0);
  const [model, setModel] = useState<ModelKey>("base");

  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (prompt.trim()) onRun(prompt, gen, model);
  };

  return (
    <form className="prompt-bar" onSubmit={submit}>
      <label className="prompt-label">
        <span className="sr-only">Prompt</span>
        <textarea
          value={prompt}
          rows={2}
          onChange={(e) => setPrompt(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) submit(e);
          }}
          placeholder="Type a prompt… (⌘↵ to analyze)"
        />
      </label>
      <div className="prompt-controls">
        <label className="model-select">
          Model
          <select value={model} onChange={(e) => setModel(e.target.value as ModelKey)}>
            <option value="base">gemma-2-2b (base)</option>
            <option value="it">gemma-2-2b-it (chat)</option>
          </select>
        </label>
        <label>
          Generate
          <input type="number" min={0} max={128} value={gen} onChange={(e) => setGen(Math.max(0, Math.min(128, Number(e.target.value) || 0)))} />
          tokens
        </label>
        <button type="submit" disabled={busy}>
          {busy ? "Analyzing…" : "Analyze"}
        </button>
      </div>
      {model === "it" && (
        <p className="warn small model-warn">
          Chat model: your prompt is wrapped in Gemma's chat template. First use loads a second model (~10 s). Gemma Scope SAEs were trained on the base model, so SAE features are less faithful here.
        </p>
      )}
      <div className="presets" role="group" aria-label="Example prompts">
        {PRESETS.map((p) => (
          <button
            type="button"
            key={p.label}
            className="chip"
            disabled={busy}
            onClick={() => {
              setPrompt(p.prompt);
              setGen(p.gen);
              onRun(p.prompt, p.gen, model);
            }}
          >
            {p.label}
          </button>
        ))}
      </div>
    </form>
  );
}
