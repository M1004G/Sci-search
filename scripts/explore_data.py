from datasets import load_dataset

docs = load_dataset("BeIR/scifact", "corpus")
print(docs)
print(docs["corpus"][0])