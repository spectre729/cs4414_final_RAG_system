# RAG System in C++

A local Retrieval-Augmented Generation (RAG) pipeline written in C++17. It embeds a document corpus, indexes it for fast similarity search, and answers questions by retrieving the most relevant passages and feeding them to a small local language model. Everything runs on CPU with no external services.

Originally built as a course project for Cornell CS 4414 (Fall 2025), this repository was cleaned up for public viewing in October 2026. It includes the CPU-only pipeline, a Docker demonstration, and a vector-search benchmark.

**Status:** a working demo, not production software. The pipeline runs end to end and returns relevant passages on the sample queries, but answer quality is limited, and several production concerns are unaddressed. See [Limitations](#limitations).

## Historical benchmark results (Fall 2025)

The original CS 4414 experiments used MS MARCO passage data on Cornell's `ugclinux` cluster. The figures below are historical course-project measurements, summarized from the original HW3 report (pp. 1–3) and the [original implementation](https://github.com/spectre729/cs4414_final_RAG_system/tree/98ab38aae25d124467a2f664cc1a0a7cd8d71d96). They have not been rerun against the cleaned-up public demo.

### Single-query vector retrieval

| Index | Mean search latency (five plotted queries, top-k = 3) |
|---|---:|
| FAISS IndexFlatL2 (exact) | 21.29 ms |
| FAISS IndexIVFFlat (approximate) | 0.43 ms |

Switching from exact flat search to approximate IVF search reduced mean **vector-search latency by approximately 50×** on the evaluated queries. This is a comparison of the retrieval stage, not end-to-end answer generation latency. Retrieval recall was not quantified, so this is not a claim of equivalent retrieval accuracy. The original implementation used 100 IVF clusters and left `nprobe` at the FAISS default of 1; the current CLI defaults to `--nprobe 10`, which searches more clusters per query.

### Batched vector retrieval

The original batch experiment expanded 100 queries to 512 query instances, evaluated batch sizes from 1 to 128, and retrieved one result per query (`k = 1`). Encoding was performed outside the timed region; language generation was not part of the benchmark.

| Configuration | Approximate vector-search throughput |
|---|---:|
| IVFFlat, batch size 1 | 1,900 searches/s |
| IVFFlat, batch size 64 | 9,000 searches/s |

The peak corresponds to approximately 0.11 ms amortized **search time per query** (not individual end-to-end query latency). These rounded values are drawn from the historical report charts. Throughput decreased at batch size 128; the report hypothesized cache pressure, but did not measure the cause.

### End-to-end bottleneck

The baseline used BGE embeddings, FlatL2 retrieval at top-k = 3, and quantized TinyLlama 1.1B generation. Across the five plotted queries, encoding took approximately 24–32 ms, flat vector search approximately 21–22 ms, and generation approximately 18–49 seconds. LLM generation dominated the measured response time.

The experiment also explored different retrieval depths, local quantized language models and context sizes. Response quality observations were qualitative; no quantitative recall or answer-quality improvement was established.

**Reproducibility note:** the public repository includes a 12-document sample corpus for functional demonstration. Its benchmark exercises the same timing approach but is not intended to reproduce the historical results. Use a larger, appropriately licensed corpus and record the hardware, software versions, corpus size, query set, index parameters and accuracy metrics for a new performance comparison.

## How it works

```
                 offline                                    online
 documents.json ──► data_preprocess ──► preprocessed_documents.json
                    (BGE embeddings)              │
                                                  ▼
 question ──► QueryEncoder ──► VectorDatabase (FAISS) ──► top-k passages ──► LLMGenerator ──► answer
              (BGE, 768-d)     flat or IVF index           prompt template    (TinyLlama)
```

| Component | Source | Role |
|---|---|---|
| Document embedding | [src/data_preprocess.cpp](src/data_preprocess.cpp) | One-off step that embeds every document with `bge-base-en-v1.5` (via llama.cpp) |
| Query encoder | [src/encode.cpp](src/encode.cpp) | Embeds a question with the same model |
| Vector database | [src/vector_db.cpp](src/vector_db.cpp) | FAISS index (exact flat or approximate IVF), single and batched search |
| Generator | [src/llm_generation.cpp](src/llm_generation.cpp) | Greedy decoding with a GGUF chat model, streamed to the terminal |
| CLI | [src/main.cpp](src/main.cpp) | Interactive Q&A and a batched-search benchmark |

## Requirements

- A C++17 compiler and CMake 3.16+
- [llama.cpp](https://github.com/ggml-org/llama.cpp), installed to a prefix (default `~/opt_dev`)
- [FAISS](https://github.com/facebookresearch/faiss), a BLAS library (e.g. OpenBLAS), and [nlohmann/json](https://github.com/nlohmann/json)

Typical setup on Debian 13 or Ubuntu 25.10 or newer (older Ubuntu releases, including 24.04, do not package FAISS, so build it from source or use Docker below):

```bash
sudo apt install build-essential cmake libfaiss-dev libopenblas-dev libomp-dev nlohmann-json3-dev

git clone https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_INSTALL_PREFIX=$HOME/opt_dev
cmake --build llama.cpp/build -j
cmake --install llama.cpp/build
```

Or skip the setup entirely and use [Docker](#docker).

## Build

```bash
cmake -S . -B build                 # add -DLLAMA_PREFIX=/path if llama.cpp is not in ~/opt_dev
cmake --build build -j
```

This produces `build/rag_system`, `build/data_preprocess`, and three smoke-test programs (`test_encode`, `test_llm`, `test_pipeline`; disable with `-DRAG_BUILD_TESTS=OFF`).

## Quickstart

Run these from the repository root. A small sample corpus is included in [data/sample/](data/sample/).

```bash
# 1. Download the embedding model (~440 MB) and the chat model (~670 MB)
./scripts/download_models.sh

# 2. Embed the sample documents
./build/data_preprocess data/sample/documents.json preprocessed_documents.json

# 3. Ask questions (--flat: exact search, the better fit for only 12 documents)
./build/rag_system --flat
```

At the prompt, try `What is a quarterback?`. Each answer is preceded by the retrieved document ids and distances, and followed by encoding, search and generation times. Type `exit` to quit.

## Docker

The [Dockerfile](Dockerfile) builds llama.cpp and this project on Debian 13 into a self-contained image, so no other dependencies are needed. You need Docker running, and about 1.5 GB of disk for the image (333 MB) and models (1.1 GB), plus extra build cache while building. It was tested with 8 GB of memory available to Docker. The build takes a few minutes.

```bash
git clone https://github.com/spectre729/cs4414_final_RAG_system.git
cd cs4414_final_RAG_system
docker build -t rag-system .

mkdir -p models && cd models
docker run --rm -v "$PWD:/m" -w /m rag-system /app/scripts/download_models.sh
docker run --rm -v "$PWD:/m" -w /m rag-system \
    data_preprocess /app/data/sample/documents.json preprocessed_documents.json bge-base-en-v1.5-f32.gguf
docker run --rm -it -v "$PWD:/m" -w /m rag-system rag_system --flat
```

The models are downloaded into `models/` on your machine (the directory is mounted at `/m`), so they are reused across runs. Type a question at the prompt, or `exit` to quit. The sample data is baked into the image at `/app/data/sample`.

To run the search benchmark instead (from the same `models/` directory); the CSV is written there too:

```bash
docker run --rm -v "$PWD:/m" -w /m rag-system rag_system --benchmark --queries /app/data/sample/queries.json
```

The image has been built and run on arm64 (Apple silicon). It is built without CPU-specific optimizations, so it should also build on x86-64, but that has not been tested.

## Usage

```
rag_system [options]

  --benchmark           Benchmark batched vector search (does not load the LLM)
  --docs PATH           Embedded documents (default: preprocessed_documents.json)
  --queries PATH        Queries used by --benchmark (default: queries.json)
  --embed-model PATH    BGE embedding model (default: bge-base-en-v1.5-f32.gguf)
  --llm PATH            Chat model (default: tinyllama-1.1b-chat-v0.3.Q4_K_M.gguf)
  --ctx N               LLM context size in tokens (default: 2048)
  --top-k N             Documents retrieved per question (default: 3)
  --flat                Use an exact flat index instead of IVF
  --nprobe N            IVF clusters searched per query (default: 10)
  --output PATH         CSV written by --benchmark (default: batch_benchmark_results.csv)
```

Benchmark the search stage on the sample queries:

```bash
./build/rag_system --benchmark --queries data/sample/queries.json
```

This builds a pool of 512 query instances, encodes them outside the measured search interval, and times vector search at batch sizes 1 through 128 with a fixed k = 1. It prints latency and searches/second and writes results to a CSV. To compare flat and IVF on the same locally embedded corpus without overwriting results:

```bash
./build/rag_system --benchmark --flat --queries data/sample/queries.json --output flat_results.csv
./build/rag_system --benchmark --queries data/sample/queries.json --output ivf_results.csv
```

The tiny bundled corpus is for a functional smoke test. Use a larger corpus for meaningful index comparisons.

## Using your own data

`data_preprocess` expects a JSON array of passages (the original project used [MS MARCO](https://microsoft.github.io/msmarco/)):

```json
[{"id": 0, "text": "First passage..."}, {"id": 1, "text": "Second passage..."}]
```

Passages longer than 512 tokens are truncated, which is the BGE model's limit. The output file adds a 768-dimensional `embedding` to each entry. The queries file for `--benchmark` uses the same `{"id", "text"}` format.

## Design notes

- **Index choice.** `IndexFlatL2` gives exact results; `IndexIVFFlat` (up to 100 clusters, `--nprobe` of them searched per query) trades some recall for faster search on large corpora; raise `--nprobe` for better recall. IVF is the default; use `--flat` for exact search. On very small corpora, such as the 12-document sample, IVF's clusters hold about one document each, so a low `--nprobe` can retrieve fewer than `--top-k` passages (`--nprobe 1` returns just one). Approximate search has no benefit at that size, so `--flat` is the better choice.
- **Prompt format.** The prompt template in `create_prompt` ([src/main.cpp](src/main.cpp)) follows TinyLlama's chat format. Other models need their own template.
- **Vectors are not normalized** and search uses L2 distance.

## Limitations

This was good enough for the class project and works as a quick demo, but it is not something to push toward production as it stands. The known issues are listed below so they are not a surprise.

**Answer quality**
- The default chat model, TinyLlama-1.1B at 4-bit quantization, is small. In testing, its answers often start out relevant and then drift: it may repeat the retrieved passage instead of answering, continue with invented follow-up questions, or mix in unrelated context.
- Generation is greedy with a fixed 256-token limit and no repetition penalty, and the model does not reliably emit an end-of-answer token. Output is cut off by a hard limit and by a few stop strings in [src/llm_generation.cpp](src/llm_generation.cpp), so a stray fragment such as `Question` can appear at the end of an answer.
- The prompt does not tell the model what to do when the context lacks the answer, so it can answer from its own (unreliable) knowledge. Questions outside the corpus can produce confident but wrong answers.
- The prompt template is hard-coded for TinyLlama. An attempt to switch to the ChatML format did not improve results with this model. Other models need their own template, and `--llm` only swaps the model file.
- A stronger instruction-following model (for example Qwen2-1.5B-Instruct or Llama-3.2-3B) may improve the current public demo. Those models were explored in the original course experiments, but have not been re-evaluated in this public version.

**Retrieval**
- Embeddings are not normalized and search uses L2 distance, although BGE models are trained for cosine similarity. Rankings may be better with normalization or an inner-product metric; this has not been tested.
- Exactly `--top-k` passages are always returned, however distant. On a small corpus this pads the prompt with irrelevant text. There is no distance cutoff.
- Documents are embedded as given, with no chunking, and are truncated at 512 tokens (the BGE limit).
- With IVF, results depend on `--nprobe`. FAISS defaults to 1, which on a tiny corpus returns fewer passages than `--top-k`; this project defaults to 10 and the quickstart uses `--flat`.

**Engineering**
- The public demo has no quantitative evaluation of retrieval or answer quality and no automated tests. The original course report contains qualitative answer comparisons and historical timing experiments. The programs in `tests/` are smoke tests that print output for a human to check, and need the models and data.
- All embeddings are loaded from one JSON file into memory at startup, and the index is rebuilt (and, for IVF, retrained) on every run. This does not scale to large corpora.
- It is a single-process command-line program: no server, concurrency, request limits, logging or monitoring. The benchmark measures only the search stage, and on the 12-document sample its numbers are not meaningful.
- Only the Docker build on arm64 (Apple silicon) has been run. The native Linux build instructions and x86-64 are untested.

## Repository layout

```
src/        library and executable sources
tests/      smoke tests that exercise each component (require models and data)
data/sample sample documents and queries
scripts/    model download helper
```

`cs4414_final.md` is the original course assignment handout.
