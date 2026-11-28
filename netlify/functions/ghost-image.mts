/**
 * /api/ghost-image — text-to-image via Hugging Face Inference Providers.
 * Replaces gemini-2.5-flash-image ("nano banana").
 *
 * Netlify env vars:
 *   HF_TOKEN           HF token with Inference Providers permission
 *                      (falls back to LLM_API_KEY if that's an hf_ token)
 *   IMAGE_MODEL        default Qwen/Qwen-Image  (try black-forest-labs/FLUX.1-Krea-dev)
 *   GHOST_PROXY_SECRET same optional access phrase as the chat proxy
 */
import { InferenceClient } from "@huggingface/inference";

export default async (req: Request): Promise<Response> => {
  if (req.method !== "POST") return Response.json({ error: "POST only" }, { status: 405 });

  const secret = process.env.GHOST_PROXY_SECRET;
  if (secret && req.headers.get("x-ghost-key") !== secret) {
    return Response.json({ error: { code: "PROXY_LOCKED" } }, { status: 401 });
  }

  const llmKey = process.env.LLM_API_KEY || "";
  const token = process.env.HF_TOKEN || (llmKey.startsWith("hf_") ? llmKey : "");
  if (!token) return Response.json({ error: "HF_TOKEN not set" }, { status: 500 });

  let prompt = "";
  try {
    prompt = String((await req.json()).prompt || "").slice(0, 4000);
  } catch {
    return Response.json({ error: "Bad JSON" }, { status: 400 });
  }
  if (!prompt) return Response.json({ error: "No prompt" }, { status: 400 });

  try {
    const client = new InferenceClient(token);
    const image = await client.textToImage(
      { model: process.env.IMAGE_MODEL || "Qwen/Qwen-Image", inputs: prompt, provider: "auto" },
      { outputType: "dataUrl" }
    );
    return Response.json({ image });
  } catch (e: any) {
    console.error("ghost-image failed", e);
    return Response.json({ error: e?.message || "image generation failed" }, { status: 502 });
  }
};

export const config = { path: "/api/ghost-image" };
