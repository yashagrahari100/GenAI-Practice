import { ChatGroq } from "@langchain/groq"
import dotenv from "dotenv";
dotenv.config();

 const llm = new ChatGroq({
    model: "openai/gpt-oss-120b",
    temperature: 0,
    apiKey:process.env.GROQ_API_KEY,
    // other params...
})

let getLlmResponse = async (prompt:string) =>{
    const aiMsg = await llm.invoke(prompt);
    return aiMsg.content;
}

export default getLlmResponse;

