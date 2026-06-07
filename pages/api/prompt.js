import OpenAI from 'openai';
import { Pinecone } from '@pinecone-database/pinecone';

const EMBEDDING_MODEL = '4UHRUIN-text-embedding-3-small';
const CHAT_MODEL = '4UHRUIN-gpt-5-mini';

const SYSTEM_PROMPT =
  'You are a Medium-article assistant that answers questions strictly and only ' +
  'based on the Medium articles dataset context provided to you (metadata and article passages). ' +
  'You must not use any external knowledge, the open internet, or information that is not ' +
  'explicitly contained in the retrieved context. If the answer cannot be determined from the ' +
  'provided context, respond: "I don\'t know based on the provided Medium articles data." ' +
  'Always explain your answer using the given context, quoting or paraphrasing the relevant ' +
  'article passage or metadata when helpful.';

export default async function handler(req, res) {
  if (req.method !== 'POST') {
    return res.status(405).json({ error: 'Method not allowed' });
  }

  const { question } = req.body ?? {};
  if (!question || typeof question !== 'string') {
    return res.status(400).json({ error: 'Missing or invalid "question" field' });
  }

  const topK = parseInt(process.env.TOP_K ?? '10');
  const indexName = process.env.PINECONE_INDEX_NAME ?? 'medium-articles';

  const openai = new OpenAI({
    apiKey: process.env.OPENAI_API_KEY,
    ...(process.env.OPENAI_BASE_URL ? { baseURL: process.env.OPENAI_BASE_URL } : {}),
  });

  const pinecone = new Pinecone({ apiKey: process.env.PINECONE_API_KEY });
  const index = pinecone.index(indexName);

  // Embed the question
  const embeddingRes = await openai.embeddings.create({
    model: EMBEDDING_MODEL,
    input: question,
  });
  const queryVector = embeddingRes.data[0].embedding;

  // Retrieve top-k chunks from Pinecone
  const queryRes = await index.query({
    vector: queryVector,
    topK,
    includeMetadata: true,
  });

  const context = queryRes.matches.map((match) => ({
    article_id: String(match.metadata?.article_id ?? match.id),
    title: String(match.metadata?.title ?? ''),
    chunk: String(match.metadata?.chunk_text ?? ''),
    score: match.score,
  }));

  // Build augmented user prompt
  const contextBlock = context
    .map((c, i) => `[${i + 1}] Title: ${c.title}\n${c.chunk}`)
    .join('\n\n---\n\n');

  const userPrompt = `Context from Medium articles:\n\n${contextBlock}\n\nQuestion: ${question}`;

  // Call the chat model
  const chatRes = await openai.chat.completions.create({
    model: CHAT_MODEL,
    messages: [
      { role: 'system', content: SYSTEM_PROMPT },
      { role: 'user', content: userPrompt },
    ],
  });

  const answer = chatRes.choices[0].message.content;

  return res.status(200).json({
    response: answer,
    context,
    Augmented_prompt: {
      System: SYSTEM_PROMPT,
      User: userPrompt,
    },
  });
}
