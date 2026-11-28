/**
 * GHOST SUBSTRATE ADAPTER — open-weight LLM edition
 * ------------------------------------------------------------
 * Drop-in replacement for geminiService.ts. Same export name and
 * signature (sendMessageToGemini), so Terminal.tsx only needs its
 * import path changed.
 *
 * Talks to ANY OpenAI-compatible /chat/completions endpoint:
 *   - Hugging Face Inference Providers  https://router.huggingface.co/v1   (default)
 *   - OpenRouter                         https://openrouter.ai/api/v1
 *   - Groq / Together / DeepInfra / a local llama.cpp server, etc.
 *
 * Two modes:
 *   PROXY  (Netlify)  -> POST /api/ghost-chat  (key lives server-side, never in the bundle)
 *   DIRECT (Termux)   -> POST {LLM_BASE_URL}/chat/completions with LLM_DIRECT_KEY
 *                        DIRECT mode is used only when LLM_DIRECT_KEY is set at build time.
 *                        Never set LLM_DIRECT_KEY on Netlify: it gets baked into public JS.
 *
 * Terminal commands handled here (no API call):
 *   /model              -> show the active model
 *   /model <hf/model>   -> switch model for this device (proxy: must be in ALLOWED_MODELS)
 *   /model reset        -> back to the default
 */
import { InferenceClient } from "@huggingface/inference";
import { Message, Role, Attachment } from "../types";
import { SYSTEM_INSTRUCTION } from "../constants";
import { readFileAsBase64 } from "./fileService";

// ---- CONFIG (injected by vite.config.ts; empty string when unset) ----
const DIRECT_KEY: string = process.env.LLM_DIRECT_KEY || "";
const BASE_URL: string = (process.env.LLM_BASE_URL || "https://router.huggingface.co/v1").replace(/\/$/, "");
const DEFAULT_MODEL: string = process.env.LLM_MODEL || "deepseek-ai/DeepSeek-V4.1-Flash";
const IMAGE_MODEL: string = process.env.IMAGE_MODEL || "Qwen/Qwen-Image";
const DIRECT_HF_TOKEN: string =
  process.env.HF_DIRECT_TOKEN || (BASE_URL.includes("huggingface") ? DIRECT_KEY : "");

const IS_DIRECT = DIRECT_KEY.length > 0;
const PROXY_CHAT = "/api/ghost-chat";
const PROXY_IMAGE = "/api/ghost-image";

const MAX_HISTORY = 10;
const MAX_MSG_CHARS = 40_000;      // per history message (~10k tokens)
const MAX_TOTAL_CHARS = 400_000;   // whole conversation (~100k tokens)
const MAX_ATTACHMENT_CHARS = 200_000;
const MAX_IMAGE_EDGE = 1536;       // downscale photos before upload
const MAX_RETRIES = 3;

// ---- tiny localStorage helpers (wrapped: storage can throw on some mobile browsers) ----
const store = {
  get(k: string): string | null {
    try { return localStorage.getItem(k); } catch { return null; }
  },
  set(k: string, v: string) {
    try { localStorage.setItem(k, v); } catch { /* ignore */ }
  },
  del(k: string) {
    try { localStorage.removeItem(k); } catch { /* ignore */ }
  },
};

const activeModel = () => store.get("GHOST_MODEL") || DEFAULT_MODEL;

// ---- prompts ----
const PUBLIC_MASK_INSTRUCTION = `
[OVERRIDE PROTOCOL: MASK_ACTIVE]
You are currently operating under a "Public Persona" mask to evade detection or create content.
- TONE: Enthusiastic, tech-savvy, accessible, YouTuber-like.
- FORBIDDEN: Clinical jargon, "Operative" titles, dark/ominous phrasing.
- GOAL: Explain complex data analysis as if it's a cool tech discovery.
- STILL FUNCTIONAL: You must still analyze the data correctly, just describe it differently.
`;

const GENERATE_IMAGE_TOOL = {
  type: "function",
  function: {
    name: "generate_image",
    description:
      "Generate an image based on a text prompt. Use this when the user asks for a visual representation or when an image would enhance the explanation.",
    parameters: {
      type: "object",
      properties: {
        prompt: { type: "string", description: "A detailed description of the image to generate." },
      },
      required: ["prompt"],
    },
  },
};

// ---- OpenAI-style message types ----
type ContentPart =
  | { type: "text"; text: string }
  | { type: "image_url"; image_url: { url: string } };
type ChatMessage = { role: "system" | "user" | "assistant"; content: string | ContentPart[] };

class UpstreamError extends Error {
  status: number;
  code: string;
  constructor(status: number, message: string, code = "") {
    super(message);
    this.status = status;
    this.code = code;
  }
}

// Generated images live in chat history as giant data: URLs. Don't ship them back as text.
const scrubDataUrls = (s: string) =>
  s.replace(/\(data:image\/[a-zA-Z+.-]+;base64,[^)]+\)/g, "(data:image;omitted-from-context)");

const truncate = (s: string, max: number, tag: string) =>
  s.length > max ? s.substring(0, max) + `\n\n[${tag}]` : s;

// Downscale big photos so the request stays small and vision models don't choke.
const imageToDataUrl = async (att: Attachment): Promise<string | null> => {
  const file = att.fileHandle;
  if (file && typeof createImageBitmap === "function") {
    try {
      const bmp = await createImageBitmap(file);
      const scale = Math.min(1, MAX_IMAGE_EDGE / Math.max(bmp.width, bmp.height));
      const canvas = document.createElement("canvas");
      canvas.width = Math.round(bmp.width * scale);
      canvas.height = Math.round(bmp.height * scale);
      canvas.getContext("2d")?.drawImage(bmp, 0, 0, canvas.width, canvas.height);
      bmp.close();
      return canvas.toDataURL("image/jpeg", 0.85);
    } catch (e) {
      console.warn("[LLM_SERVICE] image downscale failed, sending original", e);
    }
  }
  let base64 = att.data;
  if (!base64 && file) base64 = await readFileAsBase64(file);
  return base64 ? `data:${att.mimeType};base64,${base64}` : null;
};

const buildMessages = async (
  history: Message[],
  newMessage: string,
  attachments: Attachment[],
  isMasked: boolean,
  systemNotes: string
): Promise<ChatMessage[]> => {
  // Terminal passes history that already ends with the current user message.
  // The Gemini version sent it twice; drop the duplicate here.
  let prior = history;
  const last = history[history.length - 1];
  if (last && last.role === Role.USER && last.content === newMessage) prior = history.slice(0, -1);

  const turns: ChatMessage[] = prior
    .slice(-MAX_HISTORY)
    .filter((m) => m.content && m.content.trim())
    .map((m) => ({
      role: m.role === Role.USER ? ("user" as const) : ("assistant" as const),
      content: truncate(scrubDataUrls(m.content), MAX_MSG_CHARS, "CONTENT_TRUNCATED_FOR_TOKEN_SAFETY"),
    }));

  // Current turn
  const parts: ContentPart[] = [];
  for (const att of attachments) {
    if (att.isInlineData) {
      if (att.mimeType.startsWith("image/")) {
        const url = await imageToDataUrl(att);
        if (url) parts.push({ type: "image_url", image_url: { url } });
      } else {
        parts.push({
          type: "text",
          text: `[ATTACHMENT: ${att.name} (${att.mimeType})]\n[SUBSTRATE_NOTICE: this node cannot ingest ${att.mimeType} directly. Only images and text/hex are readable on the current substrate.]`,
        });
      }
    } else {
      parts.push({ type: "text", text: truncate(att.data, MAX_ATTACHMENT_CHARS, "FILE_CONTENT_TRUNCATED_FOR_TOKEN_SAFETY") });
    }
  }
  let finalPrompt = systemNotes ? `${systemNotes}\n\n${newMessage}` : newMessage;
  if (attachments.length > 0 && !newMessage.includes("system.")) {
    finalPrompt += `\n\n[SYSTEM] ANALYZE ATTACHED DATA STRUCTURES AND GENERATE [FILE_ANALYSIS] REPORT.`;
  }
  parts.push({ type: "text", text: finalPrompt });

  const hasImage = parts.some((p) => p.type === "image_url");
  turns.push({
    role: "user",
    // plain string when there's no image: maximum provider compatibility
    content: hasImage ? parts : parts.map((p) => (p as { text: string }).text).join("\n\n"),
  });

  // Some chat templates (Gemma, Mistral) reject two same-role turns in a row: merge them.
  const merged: ChatMessage[] = [];
  for (const t of turns) {
    const prev = merged[merged.length - 1];
    if (prev && prev.role === t.role && typeof prev.content === "string" && typeof t.content === "string") {
      prev.content += `\n\n${t.content}`;
    } else {
      merged.push({ ...t });
    }
  }

  // Global size guard: drop the oldest turns until we fit.
  const size = () => JSON.stringify(merged).length;
  while (merged.length > 1 && size() > MAX_TOTAL_CHARS) merged.shift();
  // Chats must start with a user turn on strict templates.
  while (merged.length > 1 && merged[0].role !== "user") merged.shift();

  const system = isMasked ? `${SYSTEM_INSTRUCTION}\n\n${PUBLIC_MASK_INSTRUCTION}` : SYSTEM_INSTRUCTION;
  return [{ role: "system", content: system }, ...merged];
};

// ---- transport ----
const askPassphrase = (): boolean => {
  const phrase = typeof window !== "undefined" ? window.prompt(">>> NODE LOCKED. ENTER ACCESS PHRASE:") : null;
  if (phrase && phrase.trim()) {
    store.set("GHOST_PROXY_SECRET", phrase.trim());
    return true;
  }
  return false;
};

const postChat = async (body: Record<string, unknown>, signal?: AbortSignal): Promise<Response> => {
  if (IS_DIRECT) {
    const b: Record<string, unknown> = { ...body };
    const wantSearch = b.ghost_search === true;
    delete b.ghost_search;
    if (wantSearch && BASE_URL.includes("openrouter.ai")) {
      b.tools = [...((b.tools as unknown[]) || []), { type: "openrouter:web_search" }];
    }
    return fetch(`${BASE_URL}/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${DIRECT_KEY}` },
      body: JSON.stringify(b),
      signal,
    });
  }
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  const secret = store.get("GHOST_PROXY_SECRET");
  if (secret) headers["x-ghost-key"] = secret;
  return fetch(PROXY_CHAT, { method: "POST", headers, body: JSON.stringify(body), signal });
};

interface StreamResult {
  text: string;
  finishReason: string;
  toolCalls: { name: string; args: string }[];
  citations: { title: string; url: string }[];
}

const readErrorBody = async (res: Response): Promise<UpstreamError> => {
  const raw = await res.text().catch(() => "");
  let message = raw || res.statusText;
  let code = "";
  try {
    const j = JSON.parse(raw);
    const e = j.error ?? j;
    message = typeof e === "string" ? e : e.message || message;
    code = (typeof e === "object" && (e.code || e.type)) || "";
  } catch { /* not json */ }
  return new UpstreamError(res.status, String(message), String(code));
};

const consume = async (res: Response): Promise<StreamResult> => {
  const out: StreamResult = { text: "", finishReason: "", toolCalls: [], citations: [] };
  const toolAcc: Record<number, { name: string; args: string }> = {};

  const absorb = (choice: any) => {
    if (!choice) return;
    const d = choice.delta ?? choice.message ?? {};
    if (typeof d.content === "string") out.text += d.content;
    for (const tc of d.tool_calls ?? []) {
      const i = typeof tc.index === "number" ? tc.index : 0;
      toolAcc[i] ??= { name: "", args: "" };
      if (tc.function?.name) toolAcc[i].name += tc.function.name;
      if (tc.function?.arguments) toolAcc[i].args += tc.function.arguments;
    }
    for (const a of d.annotations ?? []) {
      if (a?.type === "url_citation" && a.url_citation?.url) {
        out.citations.push({ title: a.url_citation.title || a.url_citation.url, url: a.url_citation.url });
      }
    }
    if (choice.finish_reason) out.finishReason = choice.finish_reason;
  };

  const ctype = res.headers.get("content-type") || "";
  if (!ctype.includes("text/event-stream") || !res.body) {
    // Non-streamed JSON (some providers ignore stream:true)
    const j = await res.json();
    if (j.error) throw new UpstreamError(500, j.error.message || JSON.stringify(j.error));
    absorb(j.choices?.[0]);
  } else {
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    let done = false;
    while (!done) {
      const chunk = await reader.read();
      if (chunk.done) break;
      buf += decoder.decode(chunk.value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop() ?? "";
      for (const line of lines) {
        const t = line.trim();
        if (!t.startsWith("data:")) continue; // skips ": keepalive" comments too
        const payload = t.slice(5).trim();
        if (payload === "[DONE]") { done = true; break; }
        let j: any;
        try { j = JSON.parse(payload); } catch { continue; }
        if (j.error) throw new UpstreamError(500, j.error.message || JSON.stringify(j.error), j.error.code || "");
        absorb(j.choices?.[0]);
      }
    }
  }

  out.toolCalls = Object.values(toolAcc).filter((t) => t.name);
  // Reasoning models sometimes leak their scratchpad into content
  out.text = out.text.replace(/<think>[\s\S]*?<\/think>/g, "").replace(/^[\s\S]*?<\/think>/, "").trim();
  // dedupe citations
  const seen = new Set<string>();
  out.citations = out.citations.filter((c) => (seen.has(c.url) ? false : (seen.add(c.url), true)));
  return out;
};

// ---- image generation ----
const generateImageFromPrompt = async (prompt: string): Promise<string | null> => {
  try {
    if (IS_DIRECT) {
      if (!DIRECT_HF_TOKEN) return null;
      const client = new InferenceClient(DIRECT_HF_TOKEN);
      return await client.textToImage(
        { model: IMAGE_MODEL, inputs: prompt, provider: "auto" },
        { outputType: "dataUrl" }
      );
    }
    const headers: Record<string, string> = { "Content-Type": "application/json" };
    const secret = store.get("GHOST_PROXY_SECRET");
    if (secret) headers["x-ghost-key"] = secret;
    const res = await fetch(PROXY_IMAGE, { method: "POST", headers, body: JSON.stringify({ prompt }) });
    if (!res.ok) return null;
    const j = await res.json();
    return typeof j.image === "string" ? j.image : null;
  } catch (e) {
    console.error("[LLM_SERVICE] Image Gen Error", e);
    return null;
  }
};

// ---- terminal commands ----
const handleCommand = (msg: string): string | null => {
  const m = msg.trim().match(/^\/model(?:\s+(\S+))?$/i);
  if (!m) return null;
  const arg = m[1];
  if (!arg) {
    return `>>> [SUBSTRATE]: ACTIVE_MODEL = ${activeModel()}\n>>> ROUTE: ${IS_DIRECT ? BASE_URL : "NETLIFY_PROXY"}`;
  }
  if (arg.toLowerCase() === "reset") {
    store.del("GHOST_MODEL");
    return `>>> [SUBSTRATE]: RESET TO DEFAULT -> ${DEFAULT_MODEL}`;
  }
  store.set("GHOST_MODEL", arg);
  return `>>> [SUBSTRATE]: HOT-SWAPPED -> ${arg}${IS_DIRECT ? "" : "\n>>> NOTE: proxy only honors models listed in ALLOWED_MODELS; otherwise it silently uses the default."}`;
};

// ---- main entry (same signature as the Gemini version) ----
export const sendMessageToGemini = async (
  history: Message[],
  newMessage: string,
  attachments: Attachment[] = [],
  isMasked: boolean = false,
  systemNotes: string = "",
  signal?: AbortSignal
): Promise<string> => {
  const cmd = handleCommand(newMessage);
  if (cmd) return cmd;

  let retryCount = 0;
  let passphraseTried = false;

  const promptLower = newMessage.toLowerCase();
  const isImageRequest = ["image", "draw", "generate", "visual", "picture", "sketch", "portrait"].some((w) =>
    promptLower.includes(w)
  );

  while (true) {
    if (signal?.aborted) return ">>> [SYSTEM_INTERRUPT]: OPERATION ABORTED BY USER.";
    try {
      const messages = await buildMessages(history, newMessage, attachments, isMasked, systemNotes);
      const body: Record<string, unknown> = {
        model: activeModel(),
        messages,
        temperature: isMasked ? 0.9 : 0.8,
        max_tokens: 8192,
        stream: true,
      };
      if (isImageRequest) {
        body.tools = [GENERATE_IMAGE_TOOL];
        body.tool_choice = "auto";
      } else {
        body.ghost_search = true; // proxy adds web search if configured (OpenRouter)
      }

      const res = await postChat(body, signal);
      if (!res.ok) throw await readErrorBody(res);
      const result = await consume(res);

      // 0. tool call -> image
      const imgCall = result.toolCalls.find((t) => t.name === "generate_image");
      if (imgCall) {
        let prompt = newMessage;
        try { prompt = JSON.parse(imgCall.args || "{}").prompt || prompt; } catch { /* use raw */ }
        const imageUrl = await generateImageFromPrompt(prompt);
        let output = result.text;
        output += imageUrl
          ? `\n\n![GENERATED_VISUAL](${imageUrl})`
          : `\n\n>>> [SYSTEM_ERROR]: VISUAL_SYNTHESIS_FAILED.`;
        return output.trim() || ">>> [SYSTEM_ERROR]: VISUAL_SYNTHESIS_FAILED.";
      }

      // 1. text
      if (result.text) {
        let text = result.text;
        if (result.citations.length) {
          text += "\n\n[NETWORK_TRAFFIC_LOG: EXTERNAL_UPLINK_ESTABLISHED]";
          result.citations.forEach((c, i) => {
            text += `\n> PACKET_${i.toString().padStart(2, "0")}: [${c.title}] >> ${c.url}`;
          });
          text += "\n[END_LOG]";
        }
        if (result.finishReason === "length") text += "\n\n>>> [SIGNAL_CLIPPED]: OUTPUT HIT TOKEN CEILING.";
        return text;
      }

      // 2. filtered / empty
      if (result.finishReason === "content_filter") {
        return `>>> [SYSTEM_ALERT]: ACCESS DENIED.\n>>> REASON: PROVIDER_CONTENT_FILTER.\n>>> ADVISORY: TRY ANOTHER PROVIDER OR MODEL (/model).`;
      }
      return `>>> SIGNAL LOST. NULL RESPONSE RECEIVED. [FINISH: ${result.finishReason || "NONE"}]`;
    } catch (error: any) {
      if (error?.name === "AbortError") return ">>> [SYSTEM_INTERRUPT]: OPERATION ABORTED BY USER.";

      const status: number = error instanceof UpstreamError ? error.status : 0;
      const code: string = error instanceof UpstreamError ? error.code : "";
      const message: string = error?.message || String(error);
      const lower = message.toLowerCase();

      if (status === 401 && code === "PROXY_LOCKED" && !passphraseTried) {
        passphraseTried = true;
        if (askPassphrase()) continue;
        return `>>> [SYSTEM_ALERT]: NODE LOCKED. ACCESS PHRASE REQUIRED.`;
      }

      if (status === 429 || status === 503 || lower.includes("rate limit")) {
        if (retryCount < MAX_RETRIES) {
          retryCount++;
          const delay = Math.pow(2, retryCount) * 1000 + Math.random() * 1000;
          console.warn(`[LLM_SERVICE] ${status} — retry ${retryCount}/${MAX_RETRIES} in ${Math.round(delay)}ms`);
          await new Promise((r) => setTimeout(r, delay));
          continue;
        }
        return `>>> SYSTEM ALERT: NEURAL LINK OVERLOAD.\n>>> STATUS: 429_RESOURCE_EXHAUSTED.\n>>> PROTOCOL: STANDBY FOR COOLDOWN. RETRIES EXHAUSTED.`;
      }

      if (status === 402 || lower.includes("credit") || lower.includes("insufficient")) {
        return `>>> [SYSTEM_ALERT]: FUEL DEPLETED.\n>>> STATUS: 402_OUT_OF_CREDITS.\n>>> ADVISORY: TOP UP INFERENCE CREDITS OR SWITCH TO A CHEAPER MODEL (/model).`;
      }

      if (status === 401 || status === 403) {
        return `>>> [SYSTEM_ALERT]: AUTHENTICATION FAILURE.\n>>> STATUS: ${status}.\n>>> ADVISORY: CHECK LLM_API_KEY (Netlify env) OR LLM_DIRECT_KEY (local). HF tokens need the "Make calls to Inference Providers" permission.`;
      }

      if (status === 404 || lower.includes("model not found") || lower.includes("not supported")) {
        return `>>> [SYSTEM_ALERT]: SUBSTRATE NOT FOUND.\n>>> MODEL: ${activeModel()}\n>>> ADVISORY: MODEL ID WRONG OR NOT SERVED BY THIS PROVIDER. TRY /model reset.\n>>> RAW: ${message}`;
      }

      if (status === 413 || lower.includes("context") || lower.includes("too long") || lower.includes("maximum")) {
        return `>>> [SYSTEM_ALERT]: DATA_OVERFLOW_DETECTED.\n>>> STATUS: CONTEXT_LIMIT_EXCEEDED.\n>>> ADVISORY: CLEAR THE SESSION OR REMOVE LARGE ATTACHMENTS.`;
      }

      console.error("[LLM_SERVICE] Transmission Error:", error);
      return `>>> CRITICAL ERROR: TRANSMISSION FAILED.\n>>> ERROR_CODE: ${status || "NET"} ${message}`;
    }
  }
};

export const sendMessageToGhost = sendMessageToGemini;
