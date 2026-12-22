import { ChatGroq } from "@langchain/groq";
import { HumanMessage, SystemMessage } from "@langchain/core/messages";
import dotenv from "dotenv";
import { getvectorStore } from "./pinecone.js";

dotenv.config({ quiet: true });

const groqApiKey = process.env.GROQ_API_KEY;
if (!groqApiKey) {
    throw new Error("GROQ_API_KEY is missing");
}

const ragLlm = new ChatGroq({
    model: "openai/gpt-oss-120b",
    temperature: 0,
    apiKey: groqApiKey,
});

export interface RagSource {
    id?: string;
    score: number;
    page?: unknown;
    snippet: string;
}

export interface RagResult {
    answer: string;
    sources: RagSource[];
}

export async function askRag(question: string, options?: { k?: number }): Promise<RagResult> {
    const trimmed = question.trim();
    if (!trimmed) {
        throw new Error("Question cannot be empty.");
    }

    const k = options?.k ?? 12;
    const vectorStore = await getvectorStore();
    const matches = await vectorStore.similaritySearchWithScore(trimmed, k);

    if (matches.length === 0) {
        return {
            answer: "No matching documents were found in the knowledge base. Please run ingestion first.",
            sources: [],
        };
    }

    const context = matches
        .map(([doc, score], idx) => {
            const page = doc.metadata?.["loc.pageNumber"] ?? doc.metadata?.pageNumber ?? "?";
            return `[Source ${idx + 1} | Page ${page} | Score ${score.toFixed(4)}]\n${doc.pageContent}`;
        })
        .join("\n\n---\n\n");

    const response = await ragLlm.invoke([
        new SystemMessage(
            [
                "You are a helpful product catalog assistant.",
                "Answer the user's question using ONLY the provided product catalog context.",
                "Note: Prices in the extracted PDF text may appear prefixed with 'n' (e.g., n3,499) due to PDF font extraction of the Indian Rupee symbol (₹ / INR); interpret those amounts as INR (₹).",
                "If the provided context does not contain enough information to answer, clearly state that it is not available in the catalog.",
                "Be concise, accurate, and cite exact numbers, policies, and product names from the context.",
            ].join(" ")
        ),
        new HumanMessage(`Context:\n${context}\n\nQuestion: ${trimmed}`),
    ]);

    const answer =
        typeof response.content === "string"
            ? response.content
            : JSON.stringify(response.content);

    return {
        answer,
        sources: matches.map(([doc, score]) => ({
            id: doc.id,
            score,
            page: doc.metadata?.["loc.pageNumber"],
            snippet: doc.pageContent.slice(0, 140).replace(/\s+/g, " "),
        })),
    };
}
