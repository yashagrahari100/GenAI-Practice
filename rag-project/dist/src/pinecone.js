import { Pinecone } from "@pinecone-database/pinecone";
import { Document } from "@langchain/core/documents";
import { Embeddings } from "@langchain/core/embeddings";
import { VectorStore } from "@langchain/core/vectorstores";
import dotenv from "dotenv";
dotenv.config({ quiet: true });
const apiKey = process.env.PINECONE_API_KEY;
if (!apiKey) {
    throw new Error("PINECONE_API_KEY is missing");
}
const indexName = process.env.PINECONE_INDEX?.trim() || "product";
export const pc = new Pinecone({
    apiKey,
});
export class PineconeInferenceEmbeddings extends Embeddings {
    model;
    client;
    constructor(client, model = "llama-text-embed-v2") {
        super({});
        this.client = client;
        this.model = model;
    }
    async embedDocuments(texts) {
        if (texts.length === 0)
            return [];
        const res = await this.client.inference.embed({
            model: this.model,
            inputs: texts,
            parameters: { inputType: "passage", truncate: "END" },
        });
        return res.data.map((item) => ("values" in item && item.values ? item.values : []));
    }
    async embedQuery(text) {
        const res = await this.client.inference.embed({
            model: this.model,
            inputs: [text],
            parameters: { inputType: "query", truncate: "END" },
        });
        const first = res.data[0];
        return first && "values" in first && first.values ? first.values : [];
    }
}
export const embedding = new PineconeInferenceEmbeddings(pc, "llama-text-embed-v2");
export const namespace = "product-policy";
export const pineconeIndex = pc.index({ name: indexName, namespace });
function flattenMetadata(obj, prefix = "", out = {}) {
    for (const [key, value] of Object.entries(obj)) {
        if (value == null)
            continue;
        const fullKey = prefix ? `${prefix}.${key}` : key;
        if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") {
            out[fullKey] = value;
        }
        else if (Array.isArray(value) && value.every((item) => typeof item === "string")) {
            out[fullKey] = value;
        }
        else if (typeof value === "object" && !Array.isArray(value)) {
            flattenMetadata(value, fullKey, out);
        }
    }
    return out;
}
export class PineconeDocumentStore extends VectorStore {
    index;
    textKey;
    targetNamespace;
    _vectorstoreType() {
        return "pinecone-documents";
    }
    constructor(embeddings, config) {
        super(embeddings, config);
        this.targetNamespace = config.namespace ?? namespace;
        this.index = config.namespace ? config.pineconeIndex.namespace(config.namespace) : config.pineconeIndex;
        this.textKey = config.textKey ?? "chunk_text";
    }
    async addDocuments(documents, options) {
        if (documents.length === 0)
            return [];
        const ids = options?.ids ?? documents.map((_, i) => `doc-${Date.now()}-${i}`);
        const batchSize = options?.batchSize ?? 50;
        for (let i = 0; i < documents.length; i += batchSize) {
            const batchDocs = documents.slice(i, i + batchSize);
            const records = batchDocs.map((doc, idx) => {
                const id = ids[i + idx];
                const flatMeta = flattenMetadata(doc.metadata ?? {});
                const title = typeof flatMeta.title === "string"
                    ? flatMeta.title
                    : typeof flatMeta.source === "string"
                        ? flatMeta.source
                        : "Product Catalog";
                const { [this.textKey]: _ignoredText, _id: _ignoredId, ...restMeta } = flatMeta;
                return {
                    ...restMeta,
                    _id: id,
                    [this.textKey]: doc.pageContent,
                    chunk_text: doc.pageContent,
                    title,
                };
            });
            await this.index.documents.upsert({ documents: records });
        }
        return ids;
    }
    async addVectors(_vectors, documents, options) {
        return this.addDocuments(documents, options);
    }
    async delete(params) {
        if (!params) {
            throw new Error("Delete params must specify ids, filter, or deleteAll.");
        }
        if (params.deleteAll) {
            await this.index.documents.delete({ deleteAll: true });
        }
        else if (params.ids && params.ids.length > 0) {
            await this.index.documents.delete({ ids: params.ids });
        }
        else if (params.filter) {
            await this.index.documents.delete({ filter: params.filter });
        }
    }
    async similaritySearchVectorWithScore(query, k = 4, filter) {
        const res = await this.index.documents.search({
            scoreBy: [{ type: "dense_vector", field: this.textKey, values: query }],
            topK: k,
            includeFields: ["*"],
            ...(filter && Object.keys(filter).length > 0 ? { filter } : {}),
        });
        return this.mapMatches(res.matches);
    }
    async similaritySearchWithScore(query, k = 4, filter) {
        const res = await this.index.documents.search({
            scoreBy: [{ type: "embed", field: this.textKey, query }],
            topK: k,
            includeFields: ["*"],
            ...(filter && Object.keys(filter).length > 0 ? { filter } : {}),
        });
        return this.mapMatches(res.matches);
    }
    async similaritySearch(query, k = 4, filter) {
        const results = await this.similaritySearchWithScore(query, k, filter);
        return results.map(([doc]) => doc);
    }
    mapMatches(matches) {
        return matches.map((match) => {
            const { _id, _score, [this.textKey]: content, ...metadata } = match;
            return [
                new Document({
                    id: _id,
                    pageContent: typeof content === "string" ? content : "",
                    metadata,
                }),
                _score ?? 0,
            ];
        });
    }
    static async fromDocuments(docs, embeddings, dbConfig) {
        const store = new PineconeDocumentStore(embeddings, dbConfig);
        await store.addDocuments(docs, { ids: dbConfig.ids });
        return store;
    }
}
export const getvectorStore = async () => {
    return new PineconeDocumentStore(embedding, { pineconeIndex, namespace });
};
