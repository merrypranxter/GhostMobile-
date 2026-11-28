/**
 * /api/ghost-chat — streaming proxy to any OpenAI-compatible endpoint.
 * Edge Function (Deno) because it can stream for as long as tokens keep flowing;
 * regular Netlify Functions cap out (60s) and long Ghost dumps can exceed that.
 *
 * Netlify env vars:
 *   LLM_API_KEY        (required) HF token (hf_...) or OpenRouter key (sk-or-...)
 *   LLM_BASE_URL       default https://router.huggingface.co/v1
 *   LLM_MODEL          default deepseek-ai/DeepSeek-V4.1-Flash
 *   ALLOWED_MODELS     comma list the /model command may switch to
 *   WEB_SEARCH         "openrouter" to give Ghost web search (OpenRouter only)
 *   GHOST_PROXY_SECRET optional access phrase so randos can't burn your credits
 */
declare const Netlify: { env: { get(key: string): string | undefined } };

const json = (data: unknown, status = 200) =>
  new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });

export default async (req: Request): Promise<Response> => {
  if (req.method !== "POST") return json({ error: { message: "POST only" } }, 405);
  const env = (k: string) => Netlify.env.get(k) ?? "";

  const secret = env("GHOST_PROXY_SECRET");
  if (secret && req.headers.get("x-ghost-key") !== secret) {
    return json({ error: { code: "PROXY_LOCKED", message: "Access phrase required" } }, 401);
  }

  const apiKey = env("LLM_API_KEY");
  if (!apiKey) return json({ error: { message: "LLM_API_KEY not set on the server" } }, 401);

  const baseUrl = (env("LLM_BASE_URL") || "https://router.huggingface.co/v1").replace(/\/$/, "");
  const defaultModel = env("LLM_MODEL") || "deepseek-ai/DeepSeek-V4.1-Flash";
  const allowed = env("ALLOWED_MODELS").split(",").map((s) => s.trim()).filter(Boolean);

  let body: Record<string, unknown>;
  try {
    body = await req.json();
  } catch {
    return json({ error: { message: "Bad JSON" } }, 400);
  }

  const requested = typeof body.model === "string" ? body.model : "";
  body.model = requested && allowed.includes(requested) ? requested : defaultModel;

  const wantSearch = body.ghost_search === true;
  delete body.ghost_search;
  if (wantSearch && env("WEB_SEARCH") === "openrouter" && baseUrl.includes("openrouter.ai")) {
    body.tools = [...((body.tools as unknown[]) || []), { type: "openrouter:web_search" }];
  }

  const headers: Record<string, string> = {
    Authorization: `Bearer ${apiKey}`,
    "Content-Type": "application/json",
  };
  if (baseUrl.includes("openrouter.ai")) {
    headers["HTTP-Referer"] = new URL(req.url).origin;
    headers["X-Title"] = "GhostMobile";
  }

  const upstream = await fetch(`${baseUrl}/chat/completions`, {
    method: "POST",
    headers,
    body: JSON.stringify(body),
    signal: req.signal,
  });

  return new Response(upstream.body, {
    status: upstream.status,
    headers: {
      "Content-Type": upstream.headers.get("content-type") ?? "application/json",
      "Cache-Control": "no-cache",
    },
  });
};

export const config = { path: "/api/ghost-chat" };
