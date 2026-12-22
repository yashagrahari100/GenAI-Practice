// 1. load pdf
// 2. Chunks them
// 3. embeddings
// 4. store in vector db

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { PineconeDocumentStore, embedding, namespace, pineconeIndex } from "./pinecone.js";

function resolvePdfPath(): string {
    const cwdPath = path.resolve("data/dummy_product_catalog_rag.pdf");
    if (fs.existsSync(cwdPath)) {
        return cwdPath;
    }
    const moduleDir = path.dirname(fileURLToPath(import.meta.url));
    return path.resolve(moduleDir, "../../data/dummy_product_catalog_rag.pdf");
}

export async function ingestDocuments(): Promise<number> {
    const pdfPath = resolvePdfPath();
    const loader = new PDFLoader(pdfPath);
    const docs = await loader.load();

    console.log(`Loaded ${docs.length} pages from ${pdfPath}`);

    // Normalize page headers and ensure blank lines between self-contained sections
    // so RecursiveCharacterTextSplitter keeps each product record intact.
    const normalizedDocs = docs.map((doc) => ({
        ...doc,
        pageContent: doc.pageContent
            .replace(/^Dummy Product Catalog[^\n]*Page \d+\n?/gm, "")
            .replace(/\n([^\n]+\nCategory:)/g, "\n\n$1")
            .trim(),
    }));

    const splitter = new RecursiveCharacterTextSplitter({
        chunkSize: 900,
        chunkOverlap: 80,
    });

    const chunks = await splitter.splitDocuments(normalizedDocs);
    console.log(`Chunks created: ${chunks.length}`);

    const store = new PineconeDocumentStore(embedding, {
        pineconeIndex,
        namespace,
    });

    // Clear existing chunks in this namespace so re-ingesting stays clean and idempotent
    try {
        await store.delete({ deleteAll: true });
    } catch {
        // Namespace may not exist yet on first run
    }

    const ids = chunks.map((_, index) => `product-catalog-chunk-${index}`);
    await store.addDocuments(chunks, { ids });

    console.log(`All ${chunks.length} chunks stored in Pinecone namespace "${namespace}"`);
    return chunks.length;
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
    await ingestDocuments();
}

