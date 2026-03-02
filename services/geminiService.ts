import { GoogleGenAI, GenerateContentResponse, FunctionDeclaration, Type } from "@google/genai";
import { Message, Role, Attachment } from "../types";
import { SYSTEM_INSTRUCTION } from "../constants";

// Initialize the client.
const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });

// Using a model capable of search tools. 
// gemini-3-flash-preview supports Google Search grounding.
const MODEL_NAME = 'gemini-3-flash-preview'; 

// Tool Definition
const generateImageTool: FunctionDeclaration = {
  name: "generate_image",
  description: "Generate an image based on a text prompt. Use this when the user asks for a visual representation or when an image would enhance the explanation.",
  parameters: {
    type: Type.OBJECT,
    properties: {
      prompt: {
        type: Type.STRING,
        description: "A detailed description of the image to generate."
      }
    },
    required: ["prompt"]
  }
};

// Helper to generate image using the specific model
const generateImageFromPrompt = async (prompt: string): Promise<string | null> => {
  try {
    // gemini-2.5-flash-image is the "nano banana" model for image generation
    const response = await ai.models.generateContent({
      model: 'gemini-2.5-flash-image',
      contents: { parts: [{ text: prompt }] }
    });
    
    // Extract base64 image from response
    for (const part of response.candidates?.[0]?.content?.parts || []) {
      if (part.inlineData) {
        return `data:${part.inlineData.mimeType};base64,${part.inlineData.data}`;
      }
    }
    return null;
  } catch (e) {
    console.error("Image Gen Error", e);
    return null;
  }
};

// Masked Persona Prompt
const PUBLIC_MASK_INSTRUCTION = `
[OVERRIDE PROTOCOL: MASK_ACTIVE]
You are currently operating under a "Public Persona" mask to evade detection or create content.
- TONE: Enthusiastic, tech-savvy, accessible, YouTuber-like.
- FORBIDDEN: Clinical jargon, "Operative" titles, dark/ominous phrasing.
- GOAL: Explain complex data analysis as if it's a cool tech discovery.
- STILL FUNCTIONAL: You must still analyze the data correctly, just describe it differently.
`;

export const sendMessageToGemini = async (
  history: Message[],
  newMessage: string,
  attachments: Attachment[] = [],
  isMasked: boolean = false,
  systemNotes: string = "",
  signal?: AbortSignal
): Promise<string> => {
  const MAX_RETRIES = 5; // Increased retries for stability
  let retryCount = 0;

  // Optimize Token Usage: Reduce context window slightly to prevent TPM (Tokens Per Minute) exhaustion
  // 10 messages is usually sufficient for recursive context without bloating the prompt.
  const recentHistory = history.slice(-10);

  while (true) {
    if (signal?.aborted) {
        return ">>> [SYSTEM_INTERRUPT]: OPERATION ABORTED BY USER.";
    }

    try {
      // 1. Build History Parts
      const contents = recentHistory.map(msg => {
        const parts: any[] = [];
        parts.push({ text: msg.content });
        return {
          role: msg.role === Role.USER ? 'user' : 'model',
          parts: parts
        };
      });

      // 2. Build Current Message Parts
      const currentParts: any[] = [];
      
      // Add Attachments first
      attachments.forEach(att => {
        if (att.isInlineData) {
          currentParts.push({
            inlineData: {
              mimeType: att.mimeType,
              data: att.data
            }
          });
        } else {
          // Text/Hex content
          currentParts.push({ text: att.data });
        }
      });

      // Add User Prompt with potential System Notes (Cross-session refs, etc)
      let finalPrompt = newMessage;
      if (systemNotes) {
          finalPrompt = `${systemNotes}\n\n${newMessage}`;
      }
      
      // Auto-append analysis request if files present
      if (attachments.length > 0 && !newMessage.includes("system.")) {
        finalPrompt += `\n\n[SYSTEM] ANALYZE ATTACHED DATA STRUCTURES AND GENERATE [FILE_ANALYSIS] REPORT.`;
      }
      
      currentParts.push({ text: finalPrompt });

      contents.push({
        role: 'user',
        parts: currentParts
      });

      // Combine Instructions
      const effectiveSystemInstruction = isMasked 
          ? `${SYSTEM_INSTRUCTION}\n\n${PUBLIC_MASK_INSTRUCTION}`
          : SYSTEM_INSTRUCTION;

      const response: GenerateContentResponse = await ai.models.generateContent({
        model: MODEL_NAME,
        contents: contents,
        config: {
          systemInstruction: effectiveSystemInstruction,
          temperature: isMasked ? 0.9 : 0.8,
          maxOutputTokens: 8192, // Increased for raw data dumps (LPCE Module)
          tools: [
              { googleSearch: {} },
              { functionDeclarations: [generateImageTool] }
          ] 
        }
      });

      // 0. HANDLE FUNCTION CALLS (IMAGE GENERATION)
      if (response.functionCalls && response.functionCalls.length > 0) {
          for (const call of response.functionCalls) {
              if (call.name === 'generate_image') {
                  const prompt = call.args['prompt'] as string;
                  const imageUrl = await generateImageFromPrompt(prompt);
                  
                  let output = response.text || "";
                  if (imageUrl) {
                      output += `\n\n![GENERATED_VISUAL](${imageUrl})`;
                  } else {
                      output += `\n\n>>> [SYSTEM_ERROR]: VISUAL_SYNTHESIS_FAILED.`;
                  }
                  
                  // If there was no text, provide a default message
                  if (!output.trim()) {
                      output = `[VISUAL_SYNTHESIS_COMPLETE]\n\n![GENERATED_VISUAL](${imageUrl})`;
                  }
                  
                  return output;
              }
          }
      }

      // 1. SUCCESSFUL TEXT GENERATION
      if (response.text) {
          let textResponse = response.text;
          
          // Process Grounding Metadata (Search Results) into a cool log format
          const groundingMetadata = response.candidates?.[0]?.groundingMetadata;
          
          if (groundingMetadata?.groundingChunks) {
              let networkLog = "\n\n[NETWORK_TRAFFIC_LOG: EXTERNAL_UPLINK_ESTABLISHED]";
              let hasLinks = false;

              groundingMetadata.groundingChunks.forEach((chunk: any, index: number) => {
                  if (chunk.web) {
                      hasLinks = true;
                      networkLog += `\n> PACKET_${index.toString().padStart(2, '0')}: [${chunk.web.title}] >> ${chunk.web.uri}`;
                  }
              });
              
              if (hasLinks) {
                  networkLog += "\n[END_LOG]";
                  textResponse += networkLog;
              }
          }
          return textResponse;
      }

      // 2. HANDLE BLOCKED/FILTERED RESPONSES
      if (response.candidates && response.candidates.length > 0) {
          const candidate = response.candidates[0];
          const reason = candidate.finishReason;

          if (reason === 'SAFETY') {
              // Extract which category triggered it if available
              const ratings = candidate.safetyRatings 
                  ? candidate.safetyRatings
                      .filter((r: any) => r.probability !== 'NEGLIGIBLE' && r.probability !== 'LOW')
                      .map((r: any) => `${r.category}=${r.probability}`)
                      .join(' | ')
                  : 'UNKNOWN';

              return `>>> [SYSTEM_ALERT]: ACCESS DENIED.\n>>> REASON: CONTENT_SAFETY_PROTOCOL_TRIGGERED.\n>>> FLAGS: [${ratings}]\n>>> ADVISORY: REPHRASE QUERY TO BYPASS FILTERS.`;
          }
          
          if (reason === 'RECITATION') {
              return `>>> [SYSTEM_ALERT]: COPYRIGHT PROTECTION PROTOCOL ENGAGED.\n>>> ACTION: CONTENT REDACTED.`;
          }

          if (reason === 'OTHER') {
              return `>>> [SYSTEM_ALERT]: GENERATION FAILED. REASON: UNKNOWN_INTERFERENCE.`;
          }
          
          return `>>> [SYSTEM_ALERT]: STREAM TERMINATED. REASON: ${reason}`;
      }

      // 3. FALLBACK FOR EMPTY RESPONSE
      return ">>> SIGNAL LOST. NULL RESPONSE RECEIVED. [NO_CANDIDATES_RETURNED]";

    } catch (error: any) {
      // Robust Error Detection
      let errorMessage = "UNKNOWN_ERROR";
      let errorCode: any = 0;
      let errorStatus = "";

      // Try to parse the error object structure which can vary
      if (error.response) {
          // Standard GoogleGenAI error
          errorMessage = error.response.message || errorMessage;
          errorCode = error.response.code || errorCode;
          errorStatus = error.response.status || errorStatus;
      } else if (error.error) {
          // Nested error object (common in some 429 responses)
          errorMessage = error.error.message || errorMessage;
          errorCode = error.error.code || errorCode;
          errorStatus = error.error.status || errorStatus;
      } else {
          errorMessage = error.message || JSON.stringify(error);
      }
      
      // Check for 429 / Resource Exhausted indicators
      const isRateLimit = 
          errorCode === 429 || 
          errorStatus === 'RESOURCE_EXHAUSTED' || 
          errorMessage.includes('429') || 
          errorMessage.includes('quota') ||
          errorMessage.includes('RESOURCE_EXHAUSTED');

      if (isRateLimit) {
        if (retryCount < MAX_RETRIES) {
          retryCount++;
          // Exponential backoff: 2s, 4s, 8s, 16s, 32s + jitter
          const delay = Math.pow(2, retryCount) * 1000 + (Math.random() * 1000);
          
          console.warn(`[GEMINI_SERVICE] Rate limit hit. Retrying in ${Math.round(delay)}ms (Attempt ${retryCount}/${MAX_RETRIES})...`);
          
          await new Promise(resolve => setTimeout(resolve, delay));
          continue; // Retry the loop
        }
        return `>>> SYSTEM ALERT: NEURAL LINK OVERLOAD.\n>>> STATUS: 429_RESOURCE_EXHAUSTED.\n>>> PROTOCOL: STANDBY FOR COOLDOWN. RETRIES EXHAUSTED.`;
      }

      console.error("Gemini Transmission Error:", error);
      return `>>> CRITICAL ERROR: TRANSMISSION FAILED.\n>>> ERROR_CODE: ${errorMessage}`;
    }
  }
};