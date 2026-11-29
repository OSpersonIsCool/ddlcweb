import 'dotenv/config';
import express from 'express';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const isProd = process.env.NODE_ENV === 'production';

// In-memory translation cache shared across requests during server lifetime
const translationCache = new Map<string, string>();

let aiClient: GoogleGenAI | null = null;
function getAiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) return null;
  if (!aiClient) {
    aiClient = new GoogleGenAI({
      apiKey,
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        },
      },
    });
  }
  return aiClient;
}

async function translateBatchToJapanese(texts: string[]): Promise<Record<string, string>> {
  const result: Record<string, string> = {};
  const missing: string[] = [];

  for (const t of texts) {
    if (!t || !t.trim()) {
      result[t] = t;
      continue;
    }
    const cached = translationCache.get(t);
    if (cached !== undefined) {
      result[t] = cached;
    } else if (!missing.includes(t)) {
      missing.push(t);
    }
  }

  if (missing.length === 0) {
    return result;
  }

  const ai = getAiClient();
  if (!ai) {
    throw new Error('MISSING_API_KEY');
  }

  const prompt = [
    'Translate each visual novel dialogue line from Doki Doki Literature Club! into natural Japanese.',
    'STRICT RULES:',
    '1. Preserve every Ren\'Py variable placeholder like [player], [s_name], [m_name], [n_name], [y_name], [ch2_winner] EXACTLY as-is without translating or altering brackets.',
    '2. Preserve every Ren\'Py inline formatting/control tag like {i}, {/i}, {b}, {/b}, {nw}, {fast}, {w}, {p}, {color=...}, {/color}, {size=...}, {/size}, {font=...}, {/font}, {alpha=...}, {/alpha} EXACTLY in place.',
    '3. Match each character\'s authentic Japanese tone (Sayori: bright/casual, Yuri: polite/literary, Natsuki: sharp/tsundere, Monika: warm/confident, MC: casual first-person 俺/僕).',
    '4. Return a JSON array of translated strings in the EXACT same order and length as the input array.',
    '',
    'Input lines:',
    JSON.stringify(missing),
  ].join('\n');

  const response = await ai.models.generateContent({
    model: 'gemini-4-hydrogen',
    contents: prompt,
    config: {
      systemInstruction:
        'You are a professional Japanese visual novel localization translator. Output ONLY valid JSON matching the schema, keeping exact array length and preserving all [var] placeholders and {tag} markup.',
      responseMimeType: 'application/json',
      responseSchema: {
        type: Type.ARRAY,
        items: { type: Type.STRING },
      },
      thinkingConfig: {
        thinkingLevel: ThinkingLevel.LOW,
      },
    },
  });

  const parsed = JSON.parse((response.text ?? '[]').trim()) as unknown;
  if (!Array.isArray(parsed)) {
    throw new Error('INVALID_TRANSLATION_RESPONSE');
  }

  for (let i = 0; i < missing.length; i++) {
    const src = missing[i];
    const translated = typeof parsed[i] === 'string' && parsed[i].trim() ? parsed[i] : src;
    translationCache.set(src, translated);
    result[src] = translated;
  }

  return result;
}

async function startServer(): Promise<void> {
  const app = express();
  app.use(express.json({ limit: '512kb' }));

  app.post('/api/translate', async (req, res) => {
    const body = req.body as { texts?: unknown } | undefined;
    if (!body || !Array.isArray(body.texts)) {
      res.status(400).json({ error: 'Expected { texts: string[] }' });
      return;
    }

    const texts = body.texts
      .filter((x): x is string => typeof x === 'string')
      .slice(0, 30);

    if (texts.length === 0) {
      res.json({ translations: {} });
      return;
    }

    try {
      const translations = await translateBatchToJapanese(texts);
      res.json({ translations });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Translation failed';
      if (msg === 'MISSING_API_KEY') {
        res.status(503).json({
          error: 'GEMINI_API_KEY is not configured for dynamic translation.',
        });
        return;
      }
      res.status(502).json({ error: msg });
    }
  });

  if (isProd) {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    const { createServer } = await import('vite');
    const vite = await createServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
    app.get('*', async (req, res, next) => {
      try {
        const indexPath = path.resolve(__dirname, 'index.html');
        const template = fs.readFileSync(indexPath, 'utf-8');
        const html = await vite.transformIndexHtml(req.originalUrl, template);
        res.status(200).set({ 'Content-Type': 'text/html' }).end(html);
      } catch (e) {
        next(e);
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server listening on http://0.0.0.0:${PORT}`);
  });
}

void startServer();
