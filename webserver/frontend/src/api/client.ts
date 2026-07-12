import type { ExampleMolecule, ModelInfo, PredictRequest, PredictionResponse, StructureDiffRequest, StructureDiffResponse } from "../types";

function defaultApiBase() {
  if (typeof window === "undefined") {
    return "http://localhost:8000";
  }
  if (window.location.port && window.location.port !== "5173") {
    return "";
  }
  if (!window.location.port) {
    return "";
  }
  return `${window.location.protocol}//${window.location.hostname}:8000`;
}

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? defaultApiBase();

async function parseJson<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const message = await response.text();
    throw new Error(message || `Request failed with status ${response.status}`);
  }
  return response.json() as Promise<T>;
}

export async function getHealth() {
  return parseJson<{ status: string; app_name: string; model_mode: string; rdkit_available: boolean }>(
    await fetch(`${API_BASE}/api/health`)
  );
}

export async function getModelInfo() {
  return parseJson<ModelInfo>(await fetch(`${API_BASE}/api/model_info`));
}

export async function getExamples() {
  return parseJson<ExampleMolecule[]>(await fetch(`${API_BASE}/api/examples`));
}

export async function predictOne(payload: PredictRequest) {
  return parseJson<PredictionResponse>(
    await fetch(`${API_BASE}/api/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    })
  );
}

export async function predictBatch(items: PredictRequest[]) {
  return parseJson<PredictionResponse[]>(
    await fetch(`${API_BASE}/api/batch_predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ items })
    })
  );
}

export async function predictCsv(file: File) {
  const form = new FormData();
  form.append("file", file);
  return parseJson<PredictionResponse[]>(
    await fetch(`${API_BASE}/api/batch_predict`, {
      method: "POST",
      body: form
    })
  );
}

export async function getStructureDiff(payload: StructureDiffRequest) {
  return parseJson<StructureDiffResponse>(
    await fetch(`${API_BASE}/api/structure_diff`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    })
  );
}
