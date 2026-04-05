import express, { Request, Response } from 'express';
import cors from 'cors';
import dotenv from 'dotenv';
import mongoose from 'mongoose';
import { Client as ElasticClient } from '@elastic/elasticsearch';
import fs from 'fs';
import path from 'path';import { GoogleGenAI } from '@google/genai';


dotenv.config();

process.env.HF_HOME = process.env.HF_HOME || path.resolve('.cache/huggingface');
process.env.TRANSFORMERS_CACHE =
  process.env.TRANSFORMERS_CACHE || path.resolve('.cache/huggingface');
process.env.XENOVA_CACHE_DIR =
  process.env.XENOVA_CACHE_DIR || path.resolve('.cache/huggingface');

fs.mkdirSync(process.env.HF_HOME, { recursive: true });

const GEMINI_API_KEY = process.env.GEMINI_API_KEY!;
const GEMINI_MODEL = process.env.GEMINI_MODEL || 'gemini-2.5-flash';

if (!GEMINI_API_KEY) throw new Error('Missing GEMINI_API_KEY in .env');

const gemini = new GoogleGenAI({
  apiKey: GEMINI_API_KEY,
});

const PORT = Number(process.env.PORT || 3001);
const MONGO_URI = process.env.MONGO_URI!;
const ES_URL = process.env.ES_URL!;
const EMBEDDING_MODEL =
  process.env.EMBEDDING_MODEL || 'Xenova/multilingual-e5-base';
const EMBEDDING_CHUNK_SIZE = Number(process.env.EMBEDDING_CHUNK_SIZE || 2000);

const OLLAMA_URL = process.env.OLLAMA_URL!;
const OLLAMA_MODEL = process.env.OLLAMA_MODEL || 'llama3:70b';

const TEXT_WEIGHT = Number(process.env.TEXT_WEIGHT || 0.3);
const SIMILARITY_WEIGHT = Number(process.env.SIMILARITY_WEIGHT || 0.7);

const MAX_FILTERED_DOCS_PER_SOURCE = Number(
  process.env.MAX_FILTERED_DOCS_PER_SOURCE || 0
);

const MAX_SUMMARY_INPUT_CHARS = Number(
  process.env.MAX_SUMMARY_INPUT_CHARS || 12000
);

if (!MONGO_URI) throw new Error('Missing MONGO_URI in .env');
if (!ES_URL) throw new Error('Missing ES_URL in .env');
if (!OLLAMA_URL) throw new Error('Missing OLLAMA_URL in .env');

const app = express();
app.use(cors());
app.use(express.json({ limit: '20mb' }));

const es = new ElasticClient({
  node: ES_URL,
  tls: {
    rejectUnauthorized: false,
  },
});

const ES_INDEX = 'legal_cases';

/* =========================
   HELPERS
========================= */

function log(message: string) {
  console.log(`[${new Date().toISOString()}] ${message}`);
}

function normalizeWhitespace(text: string | null | undefined): string {
  if (!text) return '';
  return text
    .replace(/\u00a0/g, ' ')
    .replace(/\r/g, '')
    .replace(/[ \t]+\n/g, '\n')
    .replace(/\n[ \t]+/g, '\n')
    .replace(/[ \t]{2,}/g, ' ')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

function escapeRegex(input: string): string {
  return input.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function buildRegexFilter(value: string) {
  return { $regex: escapeRegex(value), $options: 'i' };
}

function cosineSimilarity(a: number[], b: number[]): number {
  if (!Array.isArray(a) || !Array.isArray(b) || !a.length || !b.length || a.length !== b.length) {
    return 0;
  }

  let dot = 0;
  let magA = 0;
  let magB = 0;

  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    magA += a[i] * a[i];
    magB += b[i] * b[i];
  }

  if (magA === 0 || magB === 0) return 0;
  return dot / (Math.sqrt(magA) * Math.sqrt(magB));
}

function minMaxNormalize(values: number[]): number[] {
  if (!values.length) return [];
  const min = Math.min(...values);
  const max = Math.max(...values);

  if (min === max) {
    return values.map(() => (max === 0 ? 0 : 1));
  }

  return values.map((v) => (v - min) / (max - min));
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

function chunkArray<T>(arr: T[], size: number): T[][] {
  const out: T[][] = [];
  for (let i = 0; i < arr.length; i += size) {
    out.push(arr.slice(i, i + size));
  }
  return out;
}

/* =========================
   MONGOOSE MODELS
========================= */

const genericSchema = new mongoose.Schema({}, { strict: false });

const VasCase =
  mongoose.models.VasCase ||
  mongoose.model<any>('VasCase', genericSchema, 'court_cases');

const VksCase =
  mongoose.models.VksCase ||
  mongoose.model<any>('VksCase', genericSchema, 'vks');

const CuriaCase =
  mongoose.models.CuriaCase ||
  mongoose.model<any>('CuriaCase', genericSchema, 'curia_acts');

/* =========================
   TYPES
========================= */

type SourceType = 'vas' | 'vks' | 'curia';

type BgFilters = {
  gid?: string;
  title?: string;
  court?: string;
  caseType?: string;
  caseNumber?: number;
  caseYear?: number;
  formationDate?: string;
  initiatingParty?: string;
  respondentParty?: string;
  judgeReporter?: string;
  department?: string;
  panel?: string;
  incommingNumber?: number;
  hasElectronicDocuments?: boolean;
  hasElectronicPayments?: boolean;
  hasAccess?: boolean;
  hasScannedFiles?: boolean;
  focusCase?: boolean;
  archiveCase?: boolean;
};

type CuriaFilters = {
  caseName?: string;
  documentIdentifier?: string;
  decisionDate?: string;
  partyName?: string;
  field?: string;
};

type SearchRequestBody = {
  query: string;
  topN?: number;
  useSources?: SourceType[];
  vasFilters?: BgFilters;
  vksFilters?: BgFilters;
  curiaFilters?: CuriaFilters;
  aiSummary?: boolean;
};

type RankedDoc = {
  sourceResolved: SourceType;
  raw: any;
  title: string | null;
  description: string | null;
  esScoreRaw: number;
  similarityRaw: number;
  esScore: number;
  similarity: number;
  finalScore: number;
  summary: string | null;
};

/* =========================
   EMBEDDING PIPELINE
========================= */

let embeddingPipeline: any = null;

async function getEmbeddingPipeline() {
  if (embeddingPipeline) return embeddingPipeline;

  log(`Loading embedding model: ${EMBEDDING_MODEL}`);

  const transformers = await import('@xenova/transformers');

  if ('env' in transformers) {
    (transformers as any).env.cacheDir =
      process.env.XENOVA_CACHE_DIR || '.cache/huggingface';
    (transformers as any).env.allowLocalModels = true;
    (transformers as any).env.useBrowserCache = false;
  }

  embeddingPipeline = await (transformers as any).pipeline(
    'feature-extraction',
    EMBEDDING_MODEL
  );

  log('Embedding model loaded');
  return embeddingPipeline;
}

async function embedTextChunked(text: string): Promise<number[]> {
  const pipe = await getEmbeddingPipeline();

  const chunks = splitIntoChunks(text, EMBEDDING_CHUNK_SIZE);
  if (!chunks.length) return [];

  const embeddings: number[][] = [];

  for (const chunk of chunks) {
    const output = await pipe(chunk, {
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

async function embedTextSimple(text: string): Promise<number[]> {
  const pipe = await getEmbeddingPipeline();

  const clean = normalizeWhitespace(text);
  if (!clean) return [];

  const output = await pipe(clean, {
    pooling: 'mean',
    normalize: true,
  });

  return Array.from(output.data);
}

/* =========================
   OLLAMA SUMMARY
========================= */

async function generateSummaryWithGemini(
  source: SourceType,
  title: string | null,
  description: string | null,
  userQuery: string,
  metadata: Record<string, any>
): Promise<string> {
  const bigDescription = normalizeWhitespace(description || '').slice(
    0,
    MAX_SUMMARY_INPUT_CHARS
  );

  const prompt = `
Ти си юридически асистент. Напиши кратко, ясно и полезно резюме на съдебен акт на български език.

Изисквания:
- Резюмето да е 2 до 4 изречения.
- Да обясни за какво е делото.
- Да посочи основния правен въпрос.
- Да каже защо този акт е релевантен към заявката на потребителя.
- Да НЕ измисля факти, които ги няма.
- Да използва само информацията от подадения текст.
- Да пише стегнато, разбираемо и юридически коректно.
- Да не преписва огромни части буквално.
- Ако информацията е ограничена, да го каже внимателно.

Заявка на потребителя:
${userQuery}

Източник:
${source}

Заглавие:
${title || 'Няма'}

Метаданни:
${JSON.stringify(metadata, null, 2)}

Текст на акта:
${bigDescription}

Напиши само резюмето.
`.trim();

  const response = await gemini.models.generateContent({
    model: GEMINI_MODEL,
    contents: prompt,
  });

  const text = String(response.text ?? '');

  if (!text) {
    throw new Error('Gemini returned empty response');
  }

  return normalizeWhitespace(text);
}

/* =========================
   TITLE / METADATA
========================= */

function makeTitle(source: SourceType, doc: any): string | null {
  if (source === 'curia') {
    return (
      normalizeWhitespace(doc.caseName) ||
      normalizeWhitespace(doc.documentIdentifier) ||
      'CURIA дело'
    );
  }

  return (
    normalizeWhitespace(doc.title) ||
    `${normalizeWhitespace(doc.caseType) || 'Дело'} №${doc.caseNumber ?? '-'} / ${doc.caseYear ?? '-'}`
  );
}

function buildPublicMetadata(source: SourceType, doc: any) {
  if (source === 'curia') {
    return {
      source: 'curia',
      caseName: doc.caseName ?? null,
      documentIdentifier: doc.documentIdentifier ?? null,
      decisionDate: doc.decisionDate ?? null,
      partyName: doc.partyName ?? null,
      field: doc.field ?? null,
    };
  }

  return {
    source,
    gid: doc.gid ?? null,
    title: doc.title ?? null,
    court: doc.court ?? null,
    caseType: doc.caseType ?? null,
    caseNumber: doc.caseNumber ?? null,
    caseYear: doc.caseYear ?? null,
    formationDate: doc.formationDate ?? null,
    initiatingParty: doc.initiatingParty ?? null,
    respondentParty: doc.respondentParty ?? null,
    judgeReporter: doc.judgeReporter ?? null,
    department: doc.department ?? null,
    panel: doc.panel ?? null,
    incommingNumber: doc.incommingNumber ?? null,
    hasElectronicDocuments: doc.hasElectronicDocuments ?? null,
    hasElectronicPayments: doc.hasElectronicPayments ?? null,
    hasAccess: doc.hasAccess ?? null,
    hasScannedFiles: doc.hasScannedFiles ?? null,
    focusCase: doc.focusCase ?? null,
    archiveCase: doc.archiveCase ?? null,
  };
}

/* =========================
   ELASTIC INDEX
========================= */

async function ensureElasticIndex(resetIndex = false) {
  const exists = await es.indices.exists({ index: ES_INDEX });

  if (exists && resetIndex) {
    await es.indices.delete({ index: ES_INDEX });
  }

  if (!exists || resetIndex) {
    await es.indices.create({
      index: ES_INDEX,
      mappings: {
        properties: {
          mongoId: { type: 'keyword' },
          sourceResolved: { type: 'keyword' },
          title: { type: 'text' },
          description: { type: 'text' },
          searchText: { type: 'text' },
        },
      },
    });

    log(`Created Elasticsearch index "${ES_INDEX}"`);
  } else {
    log(`Elasticsearch index "${ES_INDEX}" already exists`);
  }
}

const MONGO_READ_BATCH_SIZE = 200;
const ES_BULK_DOCS_SIZE = 100;

function buildEsBulkBody(
  docs: any[],
  sourceResolved: SourceType,
  getIndexTitle: (doc: any) => string | null
) {
  const body: any[] = [];

  for (const doc of docs) {
    body.push({
      index: {
        _index: ES_INDEX,
        id: `${sourceResolved}${String(doc._id)}`,
      },
    });

    body.push({
      mongoId: String(doc._id),
      sourceResolved,
      title: getIndexTitle(doc),
      description: doc.description || null,
      searchText: doc.searchText || null,
    });
  }

  return body;
}

async function safeLoadDocsByIds(
  col: any,
  ids: any[]
): Promise<{ docs: any[]; badIds: string[] }> {
  if (!ids.length) {
    return { docs: [], badIds: [] };
  }

  try {
    const docs = await col
      .find(
        { _id: { $in: ids } },
        {
          projection: {
            _id: 1,
            title: 1,
            caseName: 1,
            documentIdentifier: 1,
            description: 1,
            searchText: 1,
          },
        }
      )
      .toArray();

    return { docs, badIds: [] };
  } catch {
    if (ids.length === 1) {
      return { docs: [], badIds: [String(ids[0])] };
    }

    const mid = Math.floor(ids.length / 2);
    const left = ids.slice(0, mid);
    const right = ids.slice(mid);

    const leftRes = await safeLoadDocsByIds(col, left);
    const rightRes = await safeLoadDocsByIds(col, right);

    return {
      docs: [...leftRes.docs, ...rightRes.docs],
      badIds: [...leftRes.badIds, ...rightRes.badIds],
    };
  }
}

async function bulkIndexDocs(
  docs: any[],
  collectionName: string,
  sourceResolved: SourceType,
  getIndexTitle: (doc: any) => string | null
): Promise<{ indexed: number; skipped: number }> {
  let indexed = 0;
  let skipped = 0;

  for (const doc of docs) {
    const rawId = doc?._id;

    if (!rawId) {
      skipped++;
      log(
        `Skipped ES failed doc in ${collectionName} | mongoId=undefined | missing id in loaded doc`
      );
      continue;
    }

    const mongoId = String(rawId);
    const esId = `${sourceResolved}${mongoId}`;

    try {
      await es.index({
        index: ES_INDEX,
        id: esId,
        document: {
          mongoId,
          sourceResolved,
          title: getIndexTitle(doc),
          description: doc.description || null,
          searchText: doc.searchText || null,
        },
        refresh: false,
      });

      indexed++;
      log(
        `Indexed doc in ${collectionName} | mongoId=${mongoId} | esId=${esId}`
      );
    } catch (error: any) {
      skipped++;
      log(
        `Skipped ES failed doc in ${collectionName} | mongoId=${mongoId} | ${
          error?.message || error
        }`
      );
    }
  }

  return { indexed, skipped };
}
async function processCollectionForSync(
  collectionName: string,
  sourceResolved: SourceType,
  getIndexTitle: (doc: any) => string | null
) {
  const db = mongoose.connection.db;
  const col = db.collection(collectionName);

  let indexed = 0;
  let skipped = 0;
  let totalIds = 0;

  const idsCursor = col
    .find({}, { projection: { _id: 1 } })
    .batchSize(MONGO_READ_BATCH_SIZE);

  let idBatch: any[] = [];

  log(`Syncing ${collectionName} ...`);

  while (await idsCursor.hasNext()) {
    const row = await idsCursor.next();
    if (!row) continue;

    totalIds++;
    idBatch.push(row._id);

    if (idBatch.length >= MONGO_READ_BATCH_SIZE) {
      const { docs, badIds } = await safeLoadDocsByIds(col, idBatch);

      for (const badId of badIds) {
        skipped++;
        log(`Skipped bad doc in ${collectionName} | _id=${badId}`);
      }

      if (docs.length) {
        const result = await bulkIndexDocs(
          docs,
          collectionName,
          sourceResolved,
          getIndexTitle
        );
        indexed += result.indexed;
        skipped += result.skipped;
      }

      idBatch = [];
    }
  }

  if (idBatch.length) {
    const { docs, badIds } = await safeLoadDocsByIds(col, idBatch);

    for (const badId of badIds) {
      skipped++;
      log(`Skipped bad doc in ${collectionName} | _id=${badId}`);
    }

    if (docs.length) {
      const result = await bulkIndexDocs(
        docs,
        collectionName,
        sourceResolved,
        getIndexTitle
      );
      indexed += result.indexed;
      skipped += result.skipped;
    }
  }

  log(
    `Finished ${collectionName} | indexed: ${indexed} | skipped: ${skipped} | total ids: ${totalIds}`
  );
}

async function syncMongoToElastic(resetIndex = false) {
  log('Syncing Mongo → Elasticsearch...');
  await ensureElasticIndex(resetIndex);

  await processCollectionForSync('court_cases', 'vas', (doc) => doc.title || null);
  await processCollectionForSync('vks', 'vks', (doc) => doc.title || null);
  await processCollectionForSync(
    'curia_acts',
    'curia',
    (doc) => doc.caseName || doc.documentIdentifier || null
  );

  await es.indices.refresh({ index: ES_INDEX });

  log('Mongo → Elasticsearch sync complete');
}

/* =========================
   MONGO FILTER BUILDERS
========================= */

function buildBgMongoFilter(filters?: BgFilters) {
  const q: any = {
    description: { $exists: true, $nin: ['', null] },
    searchText: { $exists: true, $nin: ['', null] },
    embedding: { $exists: true, $ne: [] },
  };

  if (!filters) return q;

  if (filters.gid) q.gid = buildRegexFilter(filters.gid);
  if (filters.title) q.title = buildRegexFilter(filters.title);
  if (filters.court) q.court = buildRegexFilter(filters.court);
  if (filters.caseType) q.caseType = buildRegexFilter(filters.caseType);
  if (typeof filters.caseNumber === 'number') q.caseNumber = filters.caseNumber;
  if (typeof filters.caseYear === 'number') q.caseYear = filters.caseYear;
  if (filters.formationDate) q.formationDate = buildRegexFilter(filters.formationDate);
  if (filters.initiatingParty) q.initiatingParty = buildRegexFilter(filters.initiatingParty);
  if (filters.respondentParty) q.respondentParty = buildRegexFilter(filters.respondentParty);
  if (filters.judgeReporter) q.judgeReporter = buildRegexFilter(filters.judgeReporter);
  if (filters.department) q.department = buildRegexFilter(filters.department);
  if (filters.panel) q.panel = buildRegexFilter(filters.panel);
  if (typeof filters.incommingNumber === 'number') q.incommingNumber = filters.incommingNumber;

  if (typeof filters.hasElectronicDocuments === 'boolean') q.hasElectronicDocuments = filters.hasElectronicDocuments;
  if (typeof filters.hasElectronicPayments === 'boolean') q.hasElectronicPayments = filters.hasElectronicPayments;
  if (typeof filters.hasAccess === 'boolean') q.hasAccess = filters.hasAccess;
  if (typeof filters.hasScannedFiles === 'boolean') q.hasScannedFiles = filters.hasScannedFiles;
  if (typeof filters.focusCase === 'boolean') q.focusCase = filters.focusCase;
  if (typeof filters.archiveCase === 'boolean') q.archiveCase = filters.archiveCase;

  return q;
}

function buildCuriaMongoFilter(filters?: CuriaFilters) {
  const q: any = {
    description: { $exists: true, $nin: ['', null] },
    searchText: { $exists: true, $nin: ['', null] },
    embedding: { $exists: true, $ne: [] },
  };

  if (!filters) return q;

  if (filters.caseName) q.caseName = buildRegexFilter(filters.caseName);
  if (filters.documentIdentifier) q.documentIdentifier = buildRegexFilter(filters.documentIdentifier);
  if (filters.decisionDate) q.decisionDate = buildRegexFilter(filters.decisionDate);
  if (filters.partyName) q.partyName = buildRegexFilter(filters.partyName);
  if (filters.field) q.field = buildRegexFilter(filters.field);

  return q;
}

/* =========================
   LOAD FILTERED DOCS
========================= */

const SEARCH_READ_BATCH_SIZE = 200;

function getCollectionNameForSource(source: SourceType): string {
  if (source === 'vas') return 'court_cases';
  if (source === 'vks') return 'vks';
  return 'curia_acts';
}

function getSearchProjectionForSource(source: SourceType) {
  if (source === 'curia') {
    return {
      _id: 1,
      caseName: 1,
      documentIdentifier: 1,
      decisionDate: 1,
      partyName: 1,
      field: 1,
      description: 1,
      searchText: 1,
      embedding: 1,
      source: 1,
    };
  }

  return {
    _id: 1,
    gid: 1,
    title: 1,
    description: 1,
    court: 1,
    caseType: 1,
    caseNumber: 1,
    caseYear: 1,
    formationDate: 1,
    initiatingParty: 1,
    respondentParty: 1,
    judgeReporter: 1,
    department: 1,
    panel: 1,
    incommingNumber: 1,
    hasElectronicDocuments: 1,
    hasElectronicPayments: 1,
    hasAccess: 1,
    hasScannedFiles: 1,
    focusCase: 1,
    archiveCase: 1,
    searchText: 1,
    embedding: 1,
    source: 1,
  };
}

async function safeLoadDocsByIdsForSearch(
  col: any,
  ids: any[],
  projection: Record<string, number>
): Promise<{ docs: any[]; badIds: string[] }> {
  if (!ids.length) {
    return { docs: [], badIds: [] };
  }

  try {
    const docs = await col
      .find(
        { _id: { $in: ids } },
        {
          projection,
        }
      )
      .toArray();

    return { docs, badIds: [] };
  } catch {
    if (ids.length === 1) {
      return { docs: [], badIds: [String(ids[0])] };
    }

    const mid = Math.floor(ids.length / 2);
    const left = ids.slice(0, mid);
    const right = ids.slice(mid);

    const leftRes = await safeLoadDocsByIdsForSearch(col, left, projection);
    const rightRes = await safeLoadDocsByIdsForSearch(col, right, projection);

    return {
      docs: [...leftRes.docs, ...rightRes.docs],
      badIds: [...leftRes.badIds, ...rightRes.badIds],
    };
  }
}

async function loadFilteredDocsForSource(
  source: SourceType,
  filters?: BgFilters | CuriaFilters
): Promise<any[]> {
  const db = mongoose.connection.db;
  const collectionName = getCollectionNameForSource(source);
  const col = db.collection(collectionName);

  const mongoFilter =
    source === 'curia'
      ? buildCuriaMongoFilter(filters as CuriaFilters)
      : buildBgMongoFilter(filters as BgFilters);

  let idQuery = col.find(mongoFilter, { projection: { _id: 1 } });

  if (MAX_FILTERED_DOCS_PER_SOURCE > 0) {
    idQuery = idQuery.limit(MAX_FILTERED_DOCS_PER_SOURCE);
  }

  const idDocs = await idQuery.toArray();
  const ids = idDocs.map((x: any) => x._id);

  if (!ids.length) return [];

  const projection = getSearchProjectionForSource(source);
  const allDocs: any[] = [];

  for (let i = 0; i < ids.length; i += SEARCH_READ_BATCH_SIZE) {
    const batchIds = ids.slice(i, i + SEARCH_READ_BATCH_SIZE);

    const { docs, badIds } = await safeLoadDocsByIdsForSearch(
      col,
      batchIds,
      projection
    );

    for (const badId of badIds) {
      log(`Skipped bad search doc in ${collectionName} | _id=${badId}`);
    }

    allDocs.push(...docs);
  }

  return allDocs;
}

/* =========================
   ES SCORING FOR ALL FILTERED DOCS
========================= */

async function getElasticScoresForFilteredDocs(
  sourceResolved: SourceType,
  query: string,
  mongoIds: string[]
): Promise<Map<string, number>> {
  const scoreMap = new Map<string, number>();
  if (!mongoIds.length) return scoreMap;

  const idChunks = chunkArray(mongoIds, 1000);

  for (const ids of idChunks) {
    const response = await es.search({
      index: ES_INDEX,
      size: ids.length,
      query: {
        bool: {
          filter: [
            { term: { sourceResolved } },
            { terms: { mongoId: ids } },
          ],
          should: [
            {
              multi_match: {
                query,
                fields: ['title^3', 'searchText^2', 'description'],
                fuzziness: 'AUTO',
              },
            },
          ],
          minimum_should_match: 0,
        },
      },
    });

    const hits = response.hits.hits || [];

    for (const hit of hits as any[]) {
      const mongoId = hit._source?.mongoId;
      const score = Number(hit._score || 0);
      if (mongoId) {
        scoreMap.set(mongoId, score);
      }
    }
  }

  return scoreMap;
}

/* =========================
   DEDUP
========================= */

function deduplicateResults(items: RankedDoc[]): RankedDoc[] {
  const bestByKey = new Map<string, RankedDoc>();

  for (const item of items) {
    const doc = item.raw;

    let key = '';

    if (item.sourceResolved === 'curia') {
      key = `curia::${doc.documentIdentifier || ''}::${doc.caseName || ''}::${doc.decisionDate || ''}`;
    } else {
      key = `${item.sourceResolved}::${doc.gid || ''}::${doc.caseNumber || ''}::${doc.caseYear || ''}`;
    }

    const existing = bestByKey.get(key);

    if (!existing || item.finalScore > existing.finalScore) {
      bestByKey.set(key, item);
    }
  }

  return Array.from(bestByKey.values());
}

/* =========================
   SEARCH PIPELINE
========================= */

app.post('/search', async (req: Request, res: Response) => {
  try {
    const body = req.body as SearchRequestBody;

    const query = normalizeWhitespace(body.query);
    const topN = Math.max(1, Math.min(Number(body.topN || 10), 100));
    const aiSummary = body.aiSummary !== false;

    const useSources: SourceType[] =
      body.useSources?.length ? body.useSources : ['vas', 'vks', 'curia'];

    if (!query) {
      return res.status(400).json({ error: 'Missing query' });
    }

    const needsChunkedQueryEmbedding =
      useSources.includes('vas') || useSources.includes('vks');
    const needsSimpleQueryEmbedding = useSources.includes('curia');

    const userEmbeddingChunked = needsChunkedQueryEmbedding
      ? await embedTextChunked(query)
      : [];
    const userEmbeddingSimple = needsSimpleQueryEmbedding
      ? await embedTextSimple(query)
      : [];

    const allRanked: RankedDoc[] = [];

    for (const source of useSources) {
      let filters: BgFilters | CuriaFilters | undefined = undefined;

      if (source === 'vas') filters = body.vasFilters;
      if (source === 'vks') filters = body.vksFilters;
      if (source === 'curia') filters = body.curiaFilters;

      const docs = await loadFilteredDocsForSource(source, filters);
      if (!docs.length) continue;

      const mongoIds = docs.map((d: any) => String(d._id));
      const esScoreMap = await getElasticScoresForFilteredDocs(source, query, mongoIds);

      const queryEmbeddingForSource =
        source === 'curia' ? userEmbeddingSimple : userEmbeddingChunked;

      const scored = docs.map((doc: any) => {
        const esScoreRaw = esScoreMap.get(String(doc._id)) || 0;
        const similarityRaw = cosineSimilarity(queryEmbeddingForSource, doc.embedding || []);

        return {
          sourceResolved: source,
          raw: doc,
          title: makeTitle(source, doc),
          description: doc.description || null,
          esScoreRaw,
          similarityRaw,
          esScore: 0,
          similarity: 0,
          finalScore: 0,
          summary: null,
        } as RankedDoc;
      });

      allRanked.push(...scored);
    }

    if (!allRanked.length) {
      return res.json({
        query,
        returned: 0,
        results: [],
      });
    }

    const esNormalized = minMaxNormalize(allRanked.map((x) => x.esScoreRaw));
    const simNormalized = minMaxNormalize(allRanked.map((x) => x.similarityRaw));

    for (let i = 0; i < allRanked.length; i++) {
      allRanked[i].esScore = esNormalized[i];
      allRanked[i].similarity = simNormalized[i];
      allRanked[i].finalScore =
        allRanked[i].esScore * TEXT_WEIGHT +
        allRanked[i].similarity * SIMILARITY_WEIGHT;
    }

    const deduped = deduplicateResults(allRanked)
      .sort((a, b) => b.finalScore - a.finalScore)
      .slice(0, topN);

    if (aiSummary) {
      for (const item of deduped) {
        const metadata = buildPublicMetadata(item.sourceResolved, item.raw);
        item.summary = await generateSummaryWithGemini(
          item.sourceResolved,
          item.title,
          item.description,
          query,
          metadata
        );
      }
    }

    const results = deduped.map((item, index) => ({
      rank: index + 1,
      source: item.sourceResolved,
      score: item.finalScore,
      esScore: item.esScore,
      similarity: item.similarity,
      title: item.title,
      description: item.description,
      summary: item.summary,
      metadata: buildPublicMetadata(item.sourceResolved, item.raw),
      fullDocument: item.raw,
    }));

    return res.json({
      query,
      returned: results.length,
      results,
    });
  } catch (error: any) {
    console.error('SEARCH ERROR:', error);
    return res.status(500).json({
      error: error?.message || 'Search failed',
    });
  }
});

/* =========================
   SYNC ENDPOINT
========================= */

app.post('/sync', async (req: Request, res: Response) => {
  try {
    const resetIndex = Boolean(req.body?.resetIndex);
    await syncMongoToElastic(resetIndex);
    return res.json({ ok: true, message: 'Mongo synced to Elasticsearch' });
  } catch (error: any) {
    console.error('SYNC ERROR:', error);
    return res.status(500).json({
      error: error?.message || 'Sync failed',
    });
  }
});

/* =========================
   HEALTH
========================= */

app.get('/health', async (_req: Request, res: Response) => {
  try {
    await mongoose.connection.db.admin().ping();
    await es.ping();

    return res.json({
      ok: true,
      mongo: 'connected',
      elastic: 'connected',
    });
  } catch (error: any) {
    return res.status(500).json({
      ok: false,
      error: error?.message || 'Health failed',
    });
  }
});

/* =========================
   START
========================= */

async function start() {
  await mongoose.connect(MONGO_URI);
  log('Mongo connected');

  await ensureElasticIndex(false);
  log('Elasticsearch connected');

  await getEmbeddingPipeline();
  log('Embedding model preloaded');

  app.listen(PORT, () => {
    log(`Server running on http://localhost:${PORT}`);
  });
}

start().catch((error) => {
  console.error('Fatal server error:', error);
  process.exit(1);
});