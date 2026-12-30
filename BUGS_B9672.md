# llama.cpp b9672 Compatibility Bugs

## Overview

This document describes three bugs discovered when upgrading from llama.cpp b6099
(which this project originally targeted) to b9672 (Alpine APK `llama.cpp-libs`).

The bugs were identified by comparing the b9672 header (`llama.h`) against b6099
and testing with Python ctypes and Go FFI.

Both SPM models (e.g. `tokenizer.ggml.model = llama`) and BPE models (e.g. `qwen2.5`,
`tokenizer.ggml.model = gpt2`) were affected.

---

## Bug 1: `llama_tokenize` API Change

### Symptom

`Segmentation fault` or `std::out_of_range: vector::_M_range_check` when
calling `llama_tokenize`, `llama_token_to_piece`, or `llama_vocab_*` functions.

The crash is deterministic — identical values appear in both Go FFI and Python
ctypes:
```
what(): vector::_M_range_check: __n >= this->size()
size: 7378697629483820370  (0x6666666666666672)
```

### Root Cause

In **b6099**, the function signatures were:

```c
int32_t llama_tokenize(
    const struct llama_model * model,          // <-- model*
    const char * text, int32_t text_len,
    llama_token * tokens, int32_t n_tokens_max,
    bool add_special, bool parse_special);
```

In **b9672**, the first argument changed to `vocab*`:

```c
int32_t llama_tokenize(
    const struct llama_vocab * vocab,          // <-- vocab*, not model*
    const char * text, int32_t text_len,
    llama_token * tokens, int32_t n_tokens_max,
    bool add_special, bool parse_special);
```

The same change applies to:
- `llama_token_to_piece` — now takes `vocab*` instead of `model*`
- `llama_vocab_bos` / `llama_vocab_eos` / `llama_vocab_nl` etc. — now take `vocab*`
- `llama_token_bos` / `llama_token_eos` (deprecated aliases) — same

When passing a `model*` where `vocab*` is expected, the function reads garbage
off the model struct, treating model internal fields as vector metadata. This
produces the `0x6666...` garbage `size()` value.

### Fix

1. **Register `llama_model_get_vocab`** from the shared library:

   ```go
   LlamaModelGetVocab func(model uintptr) uintptr
   tryRegister(handle, &LlamaModelGetVocab, "llama_model_get_vocab")
   ```

2. **Cache the vocab handle** on `Model` load and use it for all vocab-based
   API calls:

   ```go
   type Model struct {
       handle uintptr
       vocab  uintptr // cached vocab handle (b9672+)
   }

   func (m *Model) LoadModel(path string) (*Model, error) {
       // ... load model ...
       m := &Model{handle: handle}
       if LlamaModelGetVocab != nil {
           m.vocab = LlamaModelGetVocab(handle)
       }
       return m, nil
   }

   func (m *Model) vocabHandle() uintptr {
       if m.vocab != 0 { return m.vocab }
       return m.handle // fallback for old library
   }
   ```

3. **Replace all `m.handle` with `m.vocabHandle()`** in:
   - `Tokenize()` — first arg to `LlamaTokenize`
   - `TokenToPiece()` — first arg to `LlamaTokenToPiece`
   - `TokenBOS()` / `TokenEOS()` / `TokenNL()` / etc. — arg to special token funcs

4. **Non-vocab functions remain unchanged** — these still take `model*`:
   - `llama_model_desc`, `llama_model_size`, `llama_model_n_vocab`
   - `llama_init_from_model`, `llama_get_model`
   - `llama_decode`, `llama_encode`

---

## Bug 2: CPU Backend Not Loaded

### Symptom

```
llama_model_load_from_file: no backends are loaded.
hint: use ggml_backend_load() or ggml_backend_load_all() to load a backend
```

Model loading fails immediately with this error. Earlier (wrong-struct) tests
bypassed this because struct misalignment caused `devices` field to point to
garbage that the backend check treated as "already configured".

### Root Cause

In **b9672**, `llama_backend_init()` calls `ggml_backend_load_all()` which scans
`/usr/lib/llama.cpp/` for backend `.so` plugins and loads them. If no backends
are found, any attempt to load a model fails.

The APK packages backends in a subdirectory of the library path:
```
/usr/lib/llama.cpp/libggml-cpu-x64.so  (Alpine APK layout)
```

The existing `loadBackendPlugins()` function tried:
1. `ggml_backend_load_all_from_path(libDir)` — **does not exist in b9672**
2. Fallback: `ggml_backend_load(libDir + "/libggml-cpu-x64.so")` — **wrong path**
   for APK installs

### Fix

In `loadBackendPlugins()`:

1. **Set `GGML_BACKEND_PATH` env var** — b9672 natively reads this env var
   during `llama_backend_init()` to load a specific backend `.so`:

   ```go
   // Search common paths including APK subdirectory
   func backendCandidates(libDir string) []string {
       backends := []string{"libggml-cpu-x64.so", "libggml-cpu-haswell.so", ...}
       for _, name := range backends {
           paths = append(paths,
               filepath.Join(libDir, name),
               filepath.Join(libDir, "usr", "lib", "llama.cpp", name),
           )
       }
       return paths
   }

   func loadBackendPlugins() {
       if env := os.Getenv("GGML_BACKEND_PATH"); env == "" {
           for _, candidate := range backendCandidates(libDir) {
               if _, err := os.Stat(candidate); err == nil {
                   os.Setenv("GGML_BACKEND_PATH", candidate)
                   break
               }
           }
       }
       // ... existing fallback for older libraries ...
   }
   ```

2. **Keep existing fallbacks** — `ggml_backend_load_all_from_path` (for older
   library versions) and `ggml_backend_load` (direct .so load).

---

## Bug 3: `llama_free_model` Deprecated Namespace

### Symptom

```
Segmentation fault (core dumped)
```

at `llama_free_model()` call, though model load and tokenize succeeded.

### Root Cause

In **b9672**, `llama_free_model` is deprecated in favor of `llama_model_free`:

```c
// Deprecated:
DEPRECATED(LLAMA_API void llama_free_model(struct llama_model * model),
           "use llama_model_free instead");

// New:
LLAMA_API void llama_model_free(struct llama_model * model);
```

The deprecated wrapper forwards to `llama_model_free`, but internal state
differences can cause segfaults when the deprecated name is used.

### Fix

The codebase already handles this correctly — `tryRegister` tries
`llama_model_free` first, falling back to `llama_free_model`:

```go
tryRegister(handle, &LlamaModelFree, "llama_model_free", "llama_free_model")
```

No change was needed, but this is documented for awareness.

---

## Bonus: `CContextParams` Field Mismatch

The original `CContextParams` struct was missing the `KvUnified` field,
making it 156 bytes instead of the required 160. This caused `llama_init_from_model`
to read garbage for the last few fields. This was already fixed in the codebase
to match the b9672 layout:

```go
type CContextParams struct {
    // ... first 33 fields ...
    SwaFull        bool      // 1 byte
    KvUnified      bool      // 1 byte  ← was missing
    Samplers       uintptr   // 8 bytes
    NSamplers      uintptr   // 8 bytes
    CtxOther       uintptr   // 8 bytes
} // Total: 160 bytes
```

---

## Bug 4: Param Struct Layout Drift (b9564 → 1.1.x)

### Symptom

`SIGSEGV` inside `llama_model_load_from_file` when called via libffi with a
hand-mirrored `llama_model_params` (72-byte b9564 layout) against Alpine
`llama.cpp-libs 1.1.0`. Fault address looked like packed int32s
(`0x10000000104`) being dereferenced as a pointer.

### Root Cause

`llama_model_params` and `llama_context_params` layouts drift between
releases: `load_mode`/`lazy_mode` enums were inserted before `main_gpu`,
the `use_mmap`/`use_mlock`/`use_direct_io` bools were removed (80 bytes in
1.1.x), and context params gained `n_outputs_max_per_seq`, `type_act`, MoE
cache fields, etc. (160 bytes in b9672 → 176+ in 1.1.x; sizes verified with
guard-page probes against `llama_*_default_params`).

### Fix

Do not mirror these structs in Go. Obtain instances from the library's own
`llama_model_default_params()` / `llama_context_default_params()` into
oversized opaque buffers (256 B / 512 B), pass by value through libffi with
a gap-free `uint64`-array `ffi_type` (byte-identical copy for any struct
size ≤ buffer), and patch only offsets that are stable across releases:
`n_gpu_layers` (model params @16), `n_ctx`/`n_batch`/`n_ubatch` (context
params @0/@4/@8).

---

## Bug 5: `n_seq_id` Must Be a Per-Token Array

### Symptom

`SIGSEGV`/`SIGBUS` in `llama_batch_compat::init` during the first
`llama_decode` (prefill), after model load, context creation, and
tokenization all succeeded. Reproduced identically from Python ctypes,
proving it was not a Go FFI issue.

### Root Cause

`buildBatch` supplied `n_seq_id` as a pointer to a single shared `int32 = 1`.
The legacy `llama_batch` API expects an array with **one entry per token**;
the batch conversion reads `n_seq_id[i]` for every token `i`, reading
out-of-bounds garbage (→ garbage seq counts → crash) for multi-token
prefills. Single-token batches were unaffected.

### Fix

Allocate a per-token `[]int32` initialized to 1 in `buildBatch`. Also read
prefill logits at the last prompt token's index
(`llama_get_logits_ith(ctx, len(prompt)-1)`) instead of index 0; subsequent
single-token batches flag token 0.

**Verified end-to-end** after these fixes (Alpine 3.25, `llama.cpp-libs
1.1.0` + `libggml-cpu 1.1.1`, `SmolLM2-135M-Instruct-Q4_K_M.gguf`):
`gguf-run run -p "The capital of France is"` generates coherent text
(“ Paris.\n- The capital of France is Paris, …”). Note that a raw
non-chat-templated prompt to an instruct model can legitimately predict
EOS (`<|im_end|>`) as the first token — the CLI currently sends the prompt
as-is with no chat template applied.

---

## Testing Methodology

All bugs were isolated and verified using Python `ctypes` calling the same
`libllama.so` directly (without Go), confirming the crashes were not caused
by the Go FFI bridge:

```python
# Reproduced identical crash from pure Python:
lib.llama_tokenize(model, text, 5, tokens, 512, False, False)
# → std::out_of_range with same 0x6666... size value
```

This proved the bug was in the C library API usage, not in Go's FFI layer.

**Verified working** with both model types:

| Model | Size | Tokenizer | Result |
|-------|------|-----------|--------|
| `test-model-router-download-F16.gguf` | 2.7 MB | SPM (type 1) | ✅ |
| `qwen2.5-0.5b-instruct-q2_k.gguf` | 390 MB | BPE/gpt2 (type 2) | ✅ |
