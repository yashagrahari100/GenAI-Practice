import readline from "node:readline/promises";
import { stdin as input, stdout as output } from "node:process";
import { askRag } from "./src/rag.js";

const cliQuestion = process.argv.slice(2).join(" ").trim();

if (cliQuestion) {
    const result = await askRag(cliQuestion);
    console.log(result.answer);
    process.exit(0);
}

const rl = readline.createInterface({ input, output });
let closed = false;
rl.on("close", () => {
    closed = true;
});

console.log("Product Catalog RAG Assistant ready. Type 'exit' to quit.");

while (!closed) {
    let question: string;
    try {
        question = await rl.question("\nAsk a question: ");
    } catch {
        break;
    }

    const trimmed = question.trim();
    if (!trimmed) continue;
    if (trimmed.toLowerCase() === "exit" || trimmed.toLowerCase() === "quit") {
        break;
    }

    try {
        const result = await askRag(trimmed);
        console.log(`\nAnswer:\n${result.answer}`);
    } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        console.error(`\nError: ${message}`);
    }
}

rl.close();

