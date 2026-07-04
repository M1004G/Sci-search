import json
from chunker import split_into_sentences, chunk_text
from datasets import load_dataset

# Load the SciFact corpus: 5183 scientific abstracts, each with _id, title, text.
docs = load_dataset("BeIR/scifact", "corpus")["corpus"]

# .jsonl = one JSON object per line. Preferred over one giant JSON array
# because it can be read/written line-by-line without loading everything
# into memory at once — matters once corpora get large.
with open("data/processed/chunks.jsonl", "w", encoding="utf-8") as f: #text files need to be saved using some character encoding (a rule for how letters/symbols map to bytes on disk). UTF-8 is the standard, safe choice that can represent virtually any character (accented letters, symbols, non-English text) without errors.
    for doc in docs: # doc is a dict: {'_id': ..., 'title': ..., 'text': ...}
        sentences=split_into_sentences(doc["text"])
        chunks=chunk_text(sentences)
        # enumerate gives us both the chunk's position (i) and its content,
        # so we can build a unique chunk_id like "4983_0", "4983_1", ...
        for i, chunk in enumerate(chunks):
            record = {
                "doc_id": doc["_id"],
                "chunk_id": f'{doc["_id"]}_{i}',
                "text": " ".join(chunk) # re-join the chunk's sentences into one string
            }
            f.write(json.dumps(record)+"\n")

print("Done. Chunks saved to data/processed/chunks.jsonl")
