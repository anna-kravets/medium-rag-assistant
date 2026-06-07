"""
Run once to create the Pinecone index.
Usage: python create_index.py
"""
import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv('../.env')

PINECONE_API_KEY = os.getenv('PINECONE_API_KEY')
INDEX_NAME = os.getenv('PINECONE_INDEX_NAME', 'medium-articles')
DIMENSION = 1536  # text-embedding-3-small default

pc = Pinecone(api_key=PINECONE_API_KEY)

existing = [idx.name for idx in pc.list_indexes()]
if INDEX_NAME in existing:
    print(f"Index '{INDEX_NAME}' already exists — nothing to do.")
else:
    pc.create_index(
        name=INDEX_NAME,
        dimension=DIMENSION,
        metric='cosine',
        spec=ServerlessSpec(cloud='aws', region='us-east-1'),
    )
    print(f"Index '{INDEX_NAME}' created (dim={DIMENSION}, metric=cosine).")
