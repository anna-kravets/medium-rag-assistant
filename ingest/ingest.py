"""
Embeds CSV articles and upserts them into Pinecone.

Usage:
  python ingest.py <path-to-csv> [--limit N]

Examples:
  python ingest.py ../medium-english-50mb.csv --limit 100   # test with 100 articles
  python ingest.py ../medium-english-50mb.csv               # full corpus
"""
import os
import time
import argparse
import pandas as pd
import tiktoken
from typing import List
from openai import OpenAI
from pinecone import Pinecone
from dotenv import load_dotenv

load_dotenv('../.env')

OPENAI_API_KEY  = os.getenv('OPENAI_API_KEY')
OPENAI_BASE_URL = os.getenv('OPENAI_BASE_URL')
PINECONE_API_KEY = os.getenv('PINECONE_API_KEY')
INDEX_NAME      = os.getenv('PINECONE_INDEX_NAME', 'medium-articles')
EMBEDDING_MODEL = '4UHRUIN-text-embedding-3-small'

CHUNK_SIZE  = int(os.getenv('CHUNK_SIZE', '512'))   # tokens
OVERLAP     = int(CHUNK_SIZE * float(os.getenv('OVERLAP_RATIO', '0.2')))  # ~102 tokens
BATCH_SIZE  = 100   # vectors per upsert call


def chunk_tokens(text: str, enc, chunk_size: int, overlap: int) -> List[str]:
    tokens = enc.encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunks.append(enc.decode(tokens[start:end]))
        if end == len(tokens):
            break
        start += chunk_size - overlap
    return chunks


def embed_and_upsert(openai_client: OpenAI, index, records: List[dict]):
    texts = [r['chunk_text'] for r in records]
    resp = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    vectors = [
        {
            'id': r['id'],
            'values': resp.data[i].embedding,
            'metadata': {
                'article_id': r['article_id'],
                'title':      r['title'],
                'authors':    r['authors'],
                'tags':       r['tags'],
                'timestamp':  r['timestamp'],
                'url':        r['url'],
                'chunk_text': r['chunk_text'],
                'chunk_index': r['chunk_index'],
            },
        }
        for i, r in enumerate(records)
    ]
    index.upsert(vectors=vectors)
    time.sleep(0.05)  # avoid hitting rate limits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('csv_path')
    parser.add_argument('--limit', type=int, default=None, help='Only process this many articles')
    args = parser.parse_args()

    openai_kwargs = {'api_key': OPENAI_API_KEY}
    if OPENAI_BASE_URL:
        openai_kwargs['base_url'] = OPENAI_BASE_URL
    openai_client = OpenAI(**openai_kwargs)

    pc    = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(INDEX_NAME)
    enc   = tiktoken.get_encoding('cl100k_base')

    print(f"Loading {args.csv_path} ...")
    df = pd.read_csv(args.csv_path)
    if args.limit:
        df = df.head(args.limit)
    print(f"Loaded {len(df)} articles. chunk_size={CHUNK_SIZE}, overlap={OVERLAP}")

    pending: list[dict] = []
    total_chunks = 0

    for row_idx, row in df.iterrows():
        article_id = str(row_idx)
        title      = str(row.get('title', '') or '')
        text       = str(row.get('text', '') or '')
        authors    = str(row.get('authors', '') or '')
        tags       = str(row.get('tags', '') or '')
        timestamp  = str(row.get('timestamp', '') or '')
        url        = str(row.get('url', '') or '')

        # Include metadata in the embedded text so semantic search picks up on it
        full_text = f"Title: {title}\nAuthors: {authors}\nTags: {tags}\n\n{text}"
        chunks = chunk_tokens(full_text, enc, CHUNK_SIZE, OVERLAP)

        for chunk_idx, chunk in enumerate(chunks):
            pending.append({
                'id':          f"{article_id}_c{chunk_idx}",
                'article_id':  article_id,
                'title':       title[:500],   # Pinecone metadata string limit
                'authors':     authors[:300],
                'tags':        tags[:300],
                'timestamp':   timestamp[:50],
                'url':         url[:500],
                'chunk_text':  chunk,
                'chunk_index': chunk_idx,
            })

        if len(pending) >= BATCH_SIZE:
            embed_and_upsert(openai_client, index, pending)
            total_chunks += len(pending)
            pending = []
            print(f"  ... {total_chunks} chunks upserted (last article_id={article_id})")

    if pending:
        embed_and_upsert(openai_client, index, pending)
        total_chunks += len(pending)

    print(f"Done. Total chunks upserted: {total_chunks}")


if __name__ == '__main__':
    main()
