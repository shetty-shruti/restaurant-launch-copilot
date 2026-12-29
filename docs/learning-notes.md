# Learning notes

Write down what you learn as you build: what surprised you, what failed, and why.
These notes become your interview stories.
1. Removing ADA guidance 170 page data which is mainly repeading the ADA standards.
2. Removing the 21 CFR Part 101, Food labelling and limiting it to 101.10 and 101.11 for testing the limitations of the 
restaurant co-pilot
3. Can add stricter local rules later on ADA

https://dev.to/kennedyraju55/building-rag-pipelines-that-actually-work-lessons-from-microsoft-copilot-1fnn

## Chunking
Ours is structure-aware (document-based) chunking plus a fixed token size. We split on the document's own structure, its legal sections, 
and then cut long sections into windows of about 450 tokens with overlap. 
Ypu call it "section-aware recursive chunking with overlap."
It's a good fit for legal text because the sections are already meaningful units.

A long section is cut into several windows of about 450 tokens, each overlapping the one before by about 50 tokens,
and each window is embedded as its own vector and stored as its own row. For example, §81.09 is about 2,360 tokens, 
so it becomes about 6 chunks. Every chunk keeps its section number, heading and pages, so any one of them can be found
and cited on its own. Short sections stay as a single chunk, and a chunk never spans two sections.

## Embeddings

Why bge-small (BAAI bge-small-en-v1.5):

It's free and runs locally on your CPU, with no API key and no per-call cost. That matters because we'll re-embed often while experimenting.
It's small (about 33M parameters), so embedding about 15k chunks takes minutes.
It produces 384-dimension vectors, which keeps pgvector storage and search light.
It scores well on retrieval benchmarks for its size, so it's a solid baseline.

CONS

512-token limit: this is what forces the small chunks.
Lower accuracy than bigger models.
English only.

Alternatives:

bge-base or bge-large: more accurate, but slower, with 768 or 1024 dimensions and still 512 tokens.
bge-m3: reads up to about 8k tokens and is multilingual, but heavier.
Hosted APIs (OpenAI text-embedding-3, Voyage, Cohere, Bedrock Titan): long inputs and strong quality, but they cost money, send your data out and add network latency.

## Retrieval and reranking

How the 5 chunks are picked, by closeness in meaning
Why the closest chunk isn't always the one with the answer (frying oil, §81.08)
Small-to-big retrieval and its trade-off
What hybrid search did and didn't improve

## Evaluation
Search scores vs answer scores
What the LLM judge compares, and why it's a different model
Checking the judge against your own grades
The 0.76 baseline, what caused the failures, and the 0.85 target

## Agents

## Tracing

## Safety

## Deployment
