// Talks to the FastAPI prototype. An empty base uses the Vite dev proxy.

const BASE = String(import.meta.env.VITE_API_BASE || "").replace(/\/$/, "");

export const API_UNREACHABLE =
  "Could not reach the API. From the repository root, run: uvicorn backend.main:app --reload";

async function readError(response) {
  let body = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  if (typeof body?.detail === "string" && body.detail) return body.detail;
  if (Array.isArray(body?.detail) && body.detail[0]?.msg) {
    return body.detail[0].msg;
  }
  // The dev proxy answers 502 with an empty body when nothing is listening.
  if (response.status === 502 || response.status === 503 || response.status === 504) {
    return API_UNREACHABLE;
  }
  return `The API returned ${response.status}.`;
}

export async function getHealth() {
  const response = await fetch(`${BASE}/health`);
  if (!response.ok) {
    throw new Error(`Health check failed (${response.status}).`);
  }
  const data = await response.json();
  if (!data || data.status !== "ok") {
    throw new Error("Health check failed.");
  }
  return data;
}

export async function getPersonas() {
  const response = await fetch(`${BASE}/personas`);
  if (!response.ok) {
    throw new Error(`Could not load roles (${response.status}).`);
  }
  const data = await response.json();
  return Array.isArray(data?.personas) ? data.personas : [];
}

export async function postQuery(query, k = 4, persona = null) {
  let response;
  try {
    response = await fetch(`${BASE}/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, k, persona: persona || null }),
    });
  } catch {
    throw new Error(API_UNREACHABLE);
  }
  if (!response.ok) throw new Error(await readError(response));
  try {
    return await response.json();
  } catch {
    throw new Error("The API returned a response that was not JSON.");
  }
}
