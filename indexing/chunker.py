import nltk #nlp toolkit : ; we only need its sentence-splitting model here


# One-time download of the pretrained sentence-boundary model.
# Safe to call every run — it skips re-downloading if already cached locally.
nltk.download('punkt_tab')  # a small pretrained model that had to learn patterns like "a period after 'Dr' usually isn't a sentence end." 

from nltk.tokenize import sent_tokenize #the sentence-splitter
def split_into_sentences(text):
    return sent_tokenize(text)

#Truncation — sentence-transformers have a hard token limit; text beyond it gets cut off entirely, not summarized.
#even text that fits under the limit still gets squashed into one fixed-size vector, so if the abstract covers 4 distinct findings, that one vector is a blurry average of all 4, and matches specific queries less precisely than a vector representing just 1 focused idea.
#instead of cutting cleanly at sentence 3/4, you let chunk B start a sentence or two earlier than where chunk A ended — so chunks share a bit of boundary context instead of hard-cutting.
#Bigger chunks = more context per chunk but more dilution; more overlap = better boundary continuity but more redundant vectors (slower search, more storage).
def chunk_text(sentences, chunk_size=3, overlap=1):
    """
    Groups a list of sentences into overlapping chunks.

    Why chunk at all: embedding a whole abstract as one vector dilutes distinct
    findings together, hurting precision for specific queries. Chunking keeps
    each vector focused on a smaller, more specific idea.

    Why overlap: hard cuts between chunks can sever meaning that spans a
    boundary (e.g. a contrast between two adjacent sentences). Overlap=1 lets
    consecutive chunks share a boundary sentence for continuity.

    chunk_size=3, overlap=1 -> step_size=2, meaning each new chunk starts
    2 sentences after the previous one started.
    """
    step_size=chunk_size-overlap 
    chunks=[] # empty list to collect results
    for i in range(0, len(sentences), step_size):
        # Slice grabs up to chunk_size sentences starting at position i.
        # If fewer than chunk_size sentences remain, Python slicing just
        # returns whatever's left (our "trailing short chunk" case) —
        # no extra bounds-checking needed.
        chunk=sentences[i: i+chunk_size] # grab chunk_size sentences starting at i
        chunks.append(chunk)
    return chunks
if __name__=="__main__":
    sample_text="Alterations of the architecture of cerebral white matter can affect cortical development and result in functional disabilities. A line scan diffusion-weighted magnetic resonance imaging (MRI) sequence with diffusion tensor analysis was applied to measure the apparent diffusion coefficient, to calculate relative anisotropy, and to delineate three-dimensional fiber architecture in cerebral white matter in preterm (n = 17) and full-term infants (n = 7)."
    sentences=split_into_sentences(sample_text)
    print(sentences)
    print(chunk_text(sentences))

