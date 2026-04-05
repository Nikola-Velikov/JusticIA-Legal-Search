import dotenv from 'dotenv';
import mongoose from 'mongoose';
import path from 'path';
import fs from 'fs';

dotenv.config();

process.env.HF_HOME = process.env.HF_HOME || path.resolve('.cache/huggingface');
process.env.TRANSFORMERS_CACHE =
  process.env.TRANSFORMERS_CACHE || path.resolve('.cache/huggingface');
process.env.XENOVA_CACHE_DIR =
  process.env.XENOVA_CACHE_DIR || path.resolve('.cache/huggingface');

fs.mkdirSync(process.env.HF_HOME, { recursive: true });

const MONGO_URI = process.env.MONGO_URI!;
const MODEL_NAME = 'Xenova/multilingual-e5-base';
const CHUNK_SIZE = 2000;
const BATCH_SIZE = 100;

if (!MONGO_URI) {
  throw new Error('Missing MONGO_URI in .env');
}

function log(message: string) {
  console.log(`[${new Date().toISOString()}] ${message}`);
}

function normalizeVector(vec: number[]): number[] {
  let norm = 0;
  for (let i = 0; i < vec.length; i++) {
    norm += vec[i] * vec[i];
  }
  norm = Math.sqrt(norm) || 1;
  return vec.map((v) => v / norm);
}

function splitIntoChunks(text: string, maxChunkSize = 2000): string[] {
  if (!text || typeof text !== 'string') return [];

  const clean = text.replace(/\r/g, '').trim();
  if (!clean) return [];

  const paragraphs = clean
    .split(/\n\s*\n+/)
    .map((p) => p.trim())
    .filter(Boolean);

  const chunks: string[] = [];
  let current = '';

  for (const p of paragraphs) {
    if (p.length > maxChunkSize) {
      if (current) {
        chunks.push(current.trim());
        current = '';
      }

      for (let i = 0; i < p.length; i += maxChunkSize) {
        chunks.push(p.slice(i, i + maxChunkSize).trim());
      }
      continue;
    }

    if ((current + '\n\n' + p).length <= maxChunkSize) {
      current += (current ? '\n\n' : '') + p;
    } else {
      if (current) chunks.push(current.trim());
      current = p;
    }
  }

  if (current) chunks.push(current.trim());

  return chunks.filter(Boolean);
}

let embedder: any = null;

async function getEmbedder() {
  if (embedder) return embedder;

  const transformers = await import('@xenova/transformers');

  if ('env' in transformers) {
    (transformers as any).env.cacheDir =
      process.env.XENOVA_CACHE_DIR || '.cache/huggingface';
    (transformers as any).env.allowLocalModels = true;
    (transformers as any).env.useBrowserCache = false;
  }

  log(`Loading model: ${MODEL_NAME}`);
  embedder = await (transformers as any).pipeline(
    'feature-extraction',
    MODEL_NAME
  );
  log('Model loaded');

  return embedder;
}

async function embedText(text: string): Promise<number[]> {
  const model = await getEmbedder();

  const chunks = splitIntoChunks(text, CHUNK_SIZE);
  if (!chunks.length) return [];

  const embeddings: number[][] = [];

  for (const chunk of chunks) {
    const output = await model(chunk, {
      pooling: 'mean',
      normalize: true,
    });

    embeddings.push(Array.from(output.data));
  }

  const dim = embeddings[0].length;
  const avg = new Array(dim).fill(0);

  for (const emb of embeddings) {
    for (let i = 0; i < dim; i++) {
      avg[i] += emb[i];
    }
  }

  for (let i = 0; i < dim; i++) {
    avg[i] /= embeddings.length;
  }

  return normalizeVector(avg);
}

const genericSchema = new mongoose.Schema({}, { strict: false });

const CuriaCase =
  mongoose.models.CuriaCase ||
  mongoose.model<any>('CuriaCase', genericSchema, 'eurupian_court_cases');

async function main() {
  await mongoose.connect(MONGO_URI);
  log('Mongo connected');

  await getEmbedder();

  const total = await CuriaCase.countDocuments({
    searchText: { $exists: true, $nin: [null, ''] },
  });

  log(`Total docs: ${total}`);

  const cursor = CuriaCase.find({
    searchText: { $exists: true, $nin: [null, ''] },
  })
    .select({ _id: 1, searchText: 1 })
    .lean()
    .cursor();

  let processed = 0;
  let updated = 0;
  let skipped = 0;
  let ops: any[] = [];

  for await (const doc of cursor) {
    processed++;

    const searchText = String(doc.searchText || '').trim();
    if (!searchText) {
      skipped++;
      continue;
    }

    try {
      const embedding = await embedText(searchText);

      ops.push({
        updateOne: {
          filter: { _id: doc._id },
          update: {
            $set: { embedding },
          },
        },
      });

      if (ops.length >= BATCH_SIZE) {
        const result = await CuriaCase.bulkWrite(ops);
        updated += result.modifiedCount || 0;
        ops = [];
        log(`Processed ${processed}/${total} | Updated ${updated} | Skipped ${skipped}`);
      }
    } catch (error: any) {
      skipped++;
      log(`Failed ${String(doc._id)}: ${error?.message || error}`);
    }
  }

  if (ops.length) {
    const result = await CuriaCase.bulkWrite(ops);
    updated += result.modifiedCount || 0;
  }

  log(`DONE | Processed ${processed} | Updated ${updated} | Skipped ${skipped}`);

  await mongoose.disconnect();
  log('Mongo disconnected');
}

main().catch(async (error) => {
  console.error('Fatal error:', error);
  try {
    await mongoose.disconnect();
  } catch {}
  process.exit(1);
});