""" Goal here is to chunk text and also embed them as embeddings."""

""" We need to use a common embedding model in order to do so."""

import numpy as np
from sentence_transformers import SentenceTransformer

def chunk(file):
    """ a basic chunk could be splitting with just new lines."""
    chunks = file.split('\n')
    return chunks


def embed(chunks):
    model = SentenceTransformer("BAAI/bge-m3")
    embeddings = model.encode(chunks, batch_size=32, normalize_embeddings=True)
    np.save("embeddings.npy", embeddings)
    return embeddings

def main():
    files = {""}