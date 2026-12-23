const API_BASE = "/api";

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.detail) msg = data.detail;
    } catch {
      // ignore parse error
    }
    throw new Error(msg);
  }
  return res.json();
}

export const api = {
  health: () => request("/health"),
  locations: () => request("/locations"),
  forecast: (ctx) =>
    request("/forecast", { method: "POST", body: JSON.stringify(ctx) }),
  overview: (ctx) =>
    request("/overview", { method: "POST", body: JSON.stringify(ctx) }),
  weekly: (payload) =>
    request("/weekly", { method: "POST", body: JSON.stringify(payload) }),
  compare: (payload) =>
    request("/compare", { method: "POST", body: JSON.stringify(payload) }),
  insights: (location) => request(`/insights/${location}`),
  performance: (location) => request(`/performance/${location}`),
  about: () => request("/about"),
};

