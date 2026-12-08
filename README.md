# apollo-RAG

Ask questions about NASA's Apollo 13 mission and get answers drawn from the actual air-to-ground radio transcript, with citations.

This is a small Retrieval Augmented Generation (RAG) project built without a RAG framework or vector database: the chunking, embedding, and search are plain Python and NumPy.

## How it works

1. **Parse:** read `AS13_TEC.txt` and drop blank lines and "Download MP3" lines.
2. **Chunk:** split the text into 150-word chunks that overlap by 30 words.
3. **Embed:** encode each chunk locally with [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) and cache the vectors in `embeddings.npy`.
4. **Retrieve:** embed the question and take the 10 most similar chunks by cosine similarity.
5. **Generate:** send those chunks and the question to Gemini (`gemini-3.5-flash-lite`), which is told to use only that context, cite chunk numbers and timestamps, and say so if the answer isn't there.

## Setup

You need Python 3 and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install sentence-transformers numpy google-genai streamlit
export GEMINI_API_KEY="your-key"
```

The embedding model is downloaded the first time you run the project.

## Usage

Run these from the project folder, since the file paths are relative.

Web app:

```bash
streamlit run app.py
```

Command line:

```bash
python pipeline.py
```

Example question: *What did Lovell say about the MAIN B BUS UNDERVOLT?*

## Files

| File | Purpose |
| --- | --- |
| `pipeline.py` | The RAG pipeline and command-line interface |
| `app.py` | Streamlit front end |
| `AS13_TEC.txt` | Apollo 13 technical air-to-ground voice transcription (NASA, April 1970) |
| `embeddings.npy` | Cached chunk embeddings |

## Changing the pipeline

Delete `embeddings.npy` after changing the transcript, parsing, chunk size or overlap, or embedding model. It is rebuilt on the next question. Otherwise the old vectors are reused and won't match the new chunks.

## Limitations

- The transcript contains scanning errors and garbled passages, which can affect retrieval and quotes.
- Chunks are split by word count, so one can start or end mid-conversation, separating a line from its timestamp or speaker.
- Each question is answered independently, with no memory of earlier ones.
