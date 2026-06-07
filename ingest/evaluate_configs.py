"""
Compare RAG hyperparameter configurations on a small sample.

Ingests 200 articles into 4 separate Pinecone namespaces (one per config),
runs representative test queries against each, and prints a comparison table
with a composite winner.

Usage:
  cd ingest
  python evaluate_configs.py ../medium-english-50mb.csv
  python evaluate_configs.py ../medium-english-50mb.csv --keep-namespaces
"""

import os
import time
import argparse
import pandas as pd
import tiktoken
from collections import defaultdict
from typing import Dict, List
from openai import OpenAI
from pinecone import Pinecone
from dotenv import load_dotenv

load_dotenv('../.env')

OPENAI_API_KEY   = os.getenv('OPENAI_API_KEY')
OPENAI_BASE_URL  = os.getenv('OPENAI_BASE_URL')
PINECONE_API_KEY = os.getenv('PINECONE_API_KEY')
INDEX_NAME       = os.getenv('PINECONE_INDEX_NAME', 'medium-articles')
EMBEDDING_MODEL  = '4UHRUIN-text-embedding-3-small'

SAMPLE_SIZE = 200
TOP_K       = 10
BATCH_SIZE  = 50

# (chunk_size_tokens, overlap_ratio)
CONFIGS = {
    'A-256-0.30': (256, 0.30),  # user preference
    'B-512-0.20': (512, 0.20),  # medium baseline
    'C-768-0.25': (768, 0.25),  # large chunks
    'D-256-0.15': (256, 0.15),  # small, low overlap
}

# One representative query per assignment query type
TEST_QUERIES = [
    ('precise_fact',    'Find an article that reframes marketing as a conversation with readers aimed at writers who find self-promotion uncomfortable'),
    ('multi_result',    'articles about education learning schools teaching students'),
    ('summary',         'historical pandemics like the bubonic plague spurring innovation and economic recovery'),
    ('recommendation',  'beginner practical advice on building and maintaining daily habits that stick'),
]


# ── helpers ────────────────────────────────────────────────────────────────────

def chunk_tokens(text: str, enc, chunk_size: int, overlap: int) -> List[str]:
    tokens = enc.encode(text)
    if not tokens:
        return []
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunks.append(enc.decode(tokens[start:end]))
        if end == len(tokens):
            break
        start += chunk_size - overlap
    return chunks


def embed(client: OpenAI, texts: List[str]) -> List[List[float]]:
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in resp.data]


# ── ingestion ──────────────────────────────────────────────────────────────────

def ingest_config(client: OpenAI, index, df: pd.DataFrame, namespace: str,
                  chunk_size: int, overlap_ratio: float, enc) -> int:
    overlap = int(chunk_size * overlap_ratio)
    ids, texts, metas = [], [], []
    total = 0

    for row_idx, row in df.iterrows():
        article_id = str(row_idx)
        title   = str(row.get('title', '') or '')
        text    = str(row.get('text', '') or '')
        authors = str(row.get('authors', '') or '')
        tags    = str(row.get('tags', '') or '')

        full = f"Title: {title}\nAuthors: {authors}\nTags: {tags}\n\n{text}"
        for ci, chunk in enumerate(chunk_tokens(full, enc, chunk_size, overlap)):
            ids.append(f"{article_id}_c{ci}")
            texts.append(chunk)
            metas.append({'article_id': article_id, 'title': title[:400], 'chunk_text': chunk})

            if len(ids) >= BATCH_SIZE:
                vecs = [{'id': i, 'values': e, 'metadata': m}
                        for i, e, m in zip(ids, embed(client, texts), metas)]
                index.upsert(vectors=vecs, namespace=namespace)
                total += len(vecs)
                ids, texts, metas = [], [], []
                time.sleep(0.05)

    if ids:
        vecs = [{'id': i, 'values': e, 'metadata': m}
                for i, e, m in zip(ids, embed(client, texts), metas)]
        index.upsert(vectors=vecs, namespace=namespace)
        total += len(vecs)

    return total


# ── evaluation ─────────────────────────────────────────────────────────────────

def run_queries(client: OpenAI, index, namespace: str) -> dict:
    results = {}
    for q_type, query in TEST_QUERIES:
        q_vec = embed(client, [query])[0]
        resp  = index.query(vector=q_vec, top_k=TOP_K, include_metadata=True, namespace=namespace)
        matches = resp.matches

        scores    = [m.score for m in matches]
        avg_score = sum(scores) / len(scores) if scores else 0.0
        top1      = scores[0] if scores else 0.0
        diversity = len({m.metadata.get('article_id') for m in matches if m.metadata})
        top3      = [m.metadata.get('title', '(no title)') for m in matches[:3] if m.metadata]

        results[q_type] = {
            'avg_score':  round(avg_score, 4),
            'top1_score': round(top1, 4),
            'diversity':  diversity,
            'top3_titles': top3,
        }
        time.sleep(0.1)
    return results


# ── reporting ──────────────────────────────────────────────────────────────────

def print_report(all_results: dict):
    q_types = [q[0] for q in TEST_QUERIES]

    print('\n' + '='*90)
    print('EVALUATION RESULTS')
    print('='*90)
    print(f"{'Config':<18} {'Query type':<18} {'avg_score':>10} {'top1_score':>11} {'diversity':>10}")
    print('-'*70)

    for cfg, results in all_results.items():
        for q_type in q_types:
            r = results[q_type]
            print(f"{cfg:<18} {q_type:<18} {r['avg_score']:>10.4f} {r['top1_score']:>11.4f} {r['diversity']:>10}")
        print()

    # Print top-3 retrieved titles per config so you can sanity-check
    print('\n--- TOP-3 RETRIEVED TITLES (qualitative check) ---')
    for cfg, results in all_results.items():
        print(f'\n  [{cfg}]')
        for q_type in q_types:
            titles = results[q_type]['top3_titles']
            print(f'    {q_type}:')
            for t in titles:
                print(f'      • {t[:80]}')

    # Best config per query type
    print('\n--- BEST CONFIG PER QUERY TYPE ---')
    for q_type in q_types:
        if q_type == 'multi_result':
            # diversity matters most here
            best = max(all_results.items(), key=lambda x: (x[1][q_type]['diversity'], x[1][q_type]['avg_score']))
            metric = f"diversity={best[1][q_type]['diversity']}, avg={best[1][q_type]['avg_score']:.4f}"
        elif q_type == 'precise_fact':
            # top1 score matters most
            best = max(all_results.items(), key=lambda x: x[1][q_type]['top1_score'])
            metric = f"top1={best[1][q_type]['top1_score']:.4f}"
        else:
            # avg score matters most for summary and recommendation
            best = max(all_results.items(), key=lambda x: x[1][q_type]['avg_score'])
            metric = f"avg={best[1][q_type]['avg_score']:.4f}"
        print(f'  {q_type:<18}: {best[0]:<18} ({metric})')

    # Composite: normalized avg_score (main signal) across all query types
    print('\n--- COMPOSITE SCORE (normalised avg_score across all query types) ---')
    composite: Dict[str, float] = defaultdict(float)
    for q_type in q_types:
        vals = {cfg: r[q_type]['avg_score'] for cfg, r in all_results.items()}
        max_v = max(vals.values()) or 1.0
        for cfg, v in vals.items():
            composite[cfg] += v / max_v   # 0–1 per query type, sum = 0–4

    winner = max(composite, key=composite.__getitem__)
    print(f"  {'Config':<18} {'Score (max=4.0)':>16}")
    print(f"  {'-'*35}")
    for cfg, score in sorted(composite.items(), key=lambda x: -x[1]):
        marker = '  <-- WINNER' if cfg == winner else ''
        print(f"  {cfg:<18} {score:>16.3f}{marker}")

    print(f'\nRecommendation: use config {winner} for full ingestion.')
    chunk_size, overlap_ratio = CONFIGS[winner]
    top_k = TOP_K
    print(f'  CHUNK_SIZE={chunk_size}  OVERLAP_RATIO={overlap_ratio}  TOP_K={top_k}')


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('csv_path')
    parser.add_argument('--keep-namespaces', action='store_true',
                        help='Skip deleting eval namespaces after the run')
    parser.add_argument('--skip-ingest', action='store_true',
                        help='Skip ingestion, only run queries on existing namespaces')
    args = parser.parse_args()

    client = OpenAI(
        api_key=OPENAI_API_KEY,
        **({"base_url": OPENAI_BASE_URL} if OPENAI_BASE_URL else {}),
    )
    pc    = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(INDEX_NAME)
    enc   = tiktoken.get_encoding('cl100k_base')

    print(f"Loading first {SAMPLE_SIZE} articles from {args.csv_path} ...")
    df = pd.read_csv(args.csv_path, nrows=SAMPLE_SIZE)
    print(f"Loaded {len(df)} articles.\n")

    all_results = {}

    for cfg_name, (chunk_size, overlap_ratio) in CONFIGS.items():
        ns = f"eval-{cfg_name}"
        overlap = int(chunk_size * overlap_ratio)
        if not args.skip_ingest:
            print(f"[{cfg_name}] namespace={ns}  chunk={chunk_size}  overlap={overlap} tokens")
            n = ingest_config(client, index, df, ns, chunk_size, overlap_ratio, enc)
            print(f"  -> {n} chunks upserted. Waiting 8 s for index to settle ...")
            time.sleep(8)
        else:
            print(f"[{cfg_name}] Skipping ingest, querying existing namespace '{ns}' ...")

        print(f"  Running {len(TEST_QUERIES)} queries ...")
        all_results[cfg_name] = run_queries(client, index, ns)
        print(f"  Done.\n")

    print_report(all_results)

    if not args.keep_namespaces:
        print('\nCleaning up eval namespaces ...')
        for cfg_name in CONFIGS:
            ns = f"eval-{cfg_name}"
            try:
                index.delete(delete_all=True, namespace=ns)
                print(f"  Deleted '{ns}'")
            except Exception as e:
                print(f"  Could not delete '{ns}': {e}")
    else:
        print('\nNamespaces kept. Clean them up manually when done.')


if __name__ == '__main__':
    main()
