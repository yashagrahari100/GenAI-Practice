import { ChatGroq } from "@langchain/groq";
import dotenv from "dotenv";
import rl from "readline/promises";
import { stdin, stdout } from "process";
import { log } from "console";
dotenv.config();
const apiKey = process.env.GROQ_API_KEY;
if (!apiKey) {
    throw new Error("GROQ_API_KEY is missing");
}
const readLine = rl.createInterface({
    input: stdin,
    output: stdout
});
const llm = new ChatGroq({
    model: "openai/gpt-oss-120b",
    apiKey,
});
while (true) {
    let userInput = await readLine.question("Enter you message: ");
    const response = await llm.stream([
        {
            role: "user",
            content: userInput
        }
    ]);
    for await (const chunk of response) {
        // @ts-ignore
        process.stdout.write(chunk.content);
    }
    process.stdout.write("/n");
}
//# sourceMappingURL=index.js.map