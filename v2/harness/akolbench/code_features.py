"""Static code features of a judged version: diff against the starter, construct counts.

One regex table for every language. Every pattern is counted in every file
(a pattern that cannot occur in a language simply counts 0), so the table
has the same columns for every track and a new track needs no code.

Counts are taken after comments are removed (C-like `//` and `/* */` for
.cpp/.cc/.c/.h/.hpp/.cu/.cuh; `#` lines and `#= =#` blocks for .py and .jl).
The stripping is textual: a comment marker inside a string literal is
treated as a comment. These are crude counts for analysis, never a rule.
"""

from __future__ import annotations

import difflib
import re
from typing import Any

# name -> regex. Grouped by what they detect; the group is the name prefix.
FEATURES: dict[str, str] = {
    # threads and parallel runtimes (CPU)
    "omp_pragma": r"#\s*pragma\s+omp\b",
    "omp_parallel": r"#\s*pragma\s+omp\s+parallel\b",
    "omp_simd": r"#\s*pragma\s+omp\b[^\n]*\bsimd\b",
    "std_thread": r"\bstd::j?thread\b",
    "std_async": r"\bstd::async\b",
    "thread_pool_sync": r"\bstd::(mutex|condition_variable|barrier|latch|counting_semaphore)\b|\bpthread_\w+",
    "dispatch_apply": r"\bdispatch_apply\w*\b",
    # atomics
    "atomic_cpp": r"\bstd::atomic\w*\b|\b__atomic_\w+|\b_Atomic\b|\batomic_(load|store|fetch_\w+|exchange)\b",
    # SIMD
    "simd_neon_intrinsic": r"\bv(ld|st|add|sub|mul|fma|fms|dup|mov|max|min|abs|neg|div|sqrt|get|set|combine|bsl|cvt)\w*q?_[fsu]\d+\b|\b(float|int|uint)\d+x\d+(x\d)?_t\b",
    "simd_x86_intrinsic": r"\b_mm\d*_\w+|\b__m(128|256|512)[di]?\b",
    "simd_vector_extension": r"\bvector_size\s*\(|\bext_vector_type\s*\(|\bstd::(experimental::)?simd\b",
    "loop_pragma": r"#\s*pragma\s+(clang\s+loop|GCC\s+(ivdep|unroll)|unroll|ivdep|vector|loop)\b",
    # memory
    "memcpy": r"\b(std::)?memcpy\b|\bstd::copy(_n)?\b",
    "memset": r"\b(std::)?memset\b|\bstd::fill(_n)?\b",
    "restrict": r"\b__restrict(__)?\b|\brestrict\b",
    "aligned_alloc": r"\balignas\s*\(|\baligned_alloc\b|\bposix_memalign\b|__attribute__\s*\(\(\s*aligned",
    "prefetch": r"\b__builtin_prefetch\b|\b_mm_prefetch\b|\bprefetch\w*\(",
    "heap_alloc": r"\bnew\s+\w+\s*\[|\bmalloc\s*\(|\bstd::vector\s*<|\bnp\.(empty|zeros|ones)\w*\s*\(",
    # language constructs
    "template": r"\btemplate\s*<",
    "constexpr": r"\bconstexpr\b",
    "force_inline": r"__attribute__\s*\(\(\s*(always_inline|flatten)|\b__forceinline\b|\binline\b",
    "builtin_expect": r"\b__builtin_(expect|assume|unreachable)\b|\[\[(likely|unlikely|assume)",
    "lambda": r"\[[&=]?[\w\s,&=]*\]\s*\([^)]*\)\s*(mutable\s*)?(->\s*[\w:<>]+\s*)?\{|\blambda\b",
    "for_loop": r"\bfor\s*\(|\bfor\s+\w+(\s*,\s*\w+)*\s+in\b|\bfor\s+\w+\s*=",
    # Python / Numba
    "numba_jit": r"@\s*(numba\.)?(n?jit|njit|generated_jit|vectorize|guvectorize|stencil|cfunc)\b",
    "numba_parallel": r"\bparallel\s*=\s*True\b",
    "numba_prange": r"\bprange\s*\(",
    "fastmath": r"\bfastmath\s*=\s*True\b|@fastmath\b",
    "numpy_call": r"\bnp\.\w+\s*\(",
    # CUDA C++
    "cuda_shared": r"\b__shared__\b",
    "cuda_syncthreads": r"\b__syncthreads(_count|_and|_or)?\s*\(|\b__syncwarp\s*\(",
    "cuda_atomic": r"\batomic(Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)(_block|_system)?\s*\(",
    "cuda_warp_shuffle": r"\b__shfl(_up|_down|_xor)?_sync\s*\(|\bshfl_(up|down|xor)?_?sync\b",
    "cuda_ldg": r"\b__ldg\s*\(",
    "cuda_launch_bounds": r"\b__launch_bounds__\b",
    "cuda_launch": r"<<<",
    "cuda_streams_async": r"\bcuda(MemcpyAsync|Stream\w*|Event\w*|Graph\w*)\b",
    "cuda_cooperative_groups": r"\bcooperative_groups\b|\bcg::\w+",
    "cuda_tensor_core": r"\bwmma::\w+|\bmma\.sync\b|\bnvcuda::wmma\b",
    "cuda_half": r"\b__half2?\b|\b__nv_bfloat16\b",
    # Julia / CUDA.jl
    "julia_cuda_launch": r"@cuda\b",
    "julia_shared_array": r"\bCu(Dynamic|Static)SharedArray\b",
    "julia_sync_threads": r"\bsync_threads\s*\(|\bsync_warp\s*\(",
    "julia_atomic": r"\bCUDA\.@atomic\b|@atomic\b|\bCUDA\.atomic_\w+",
    "julia_shuffle": r"\bshfl_(up|down|xor)?_?sync\b",
    "julia_inbounds": r"@inbounds\b",
    "julia_simd": r"@simd\b|@turbo\b|@avx\b|\bLoopVectorization\b",
    "julia_threads": r"Threads\.@threads\b|@spawn\b",
    # Triton
    "triton_jit": r"@triton\.jit\b",
    "triton_autotune": r"@triton\.autotune\b",
    "triton_dot": r"\btl\.dot\s*\(",
    "triton_atomic": r"\btl\.atomic_\w+\s*\(",
    "triton_load_store": r"\btl\.(load|store)\s*\(",
    "triton_reduce": r"\btl\.(sum|max|min|reduce|cumsum|argmax|argmin)\s*\(",
    "triton_constexpr": r"\btl\.constexpr\b",
    "triton_num_warps_stages": r"\bnum_(warps|stages)\s*=",
}

_COMPILED = {name: re.compile(pattern) for name, pattern in FEATURES.items()}
C_LIKE = (".cpp", ".cc", ".cxx", ".c", ".h", ".hpp", ".hh", ".cu", ".cuh")
HASH_COMMENT = (".py", ".jl")


def strip_comments(name: str, text: str) -> str:
    lower = name.lower()
    if lower.endswith(C_LIKE):
        text = re.sub(r"/\*.*?\*/", " ", text, flags=re.DOTALL)
        return re.sub(r"//[^\n]*", "", text)
    if lower.endswith(HASH_COMMENT):
        text = re.sub(r"#=.*?=#", " ", text, flags=re.DOTALL) if lower.endswith(".jl") else text
        return re.sub(r"#[^\n]*", "", text)
    return text


def count_features(sources: dict[str, bytes]) -> dict[str, int]:
    counts = {name: 0 for name in FEATURES}
    for name, data in sources.items():
        text = strip_comments(name, data.decode("utf-8", "replace"))
        for feature, pattern in _COMPILED.items():
            counts[feature] += len(pattern.findall(text))
    return counts


# Why: how much of the starter the agent rewrote is a cheap proxy for the
# size of the change; per file and in total.
def diff_stats(sources: dict[str, bytes], starter: dict[str, bytes]) -> dict[str, Any]:
    files, added_total, removed_total = {}, 0, 0
    for name in sorted(set(sources) | set(starter)):
        new = sources.get(name, b"").decode("utf-8", "replace").splitlines()
        old = starter.get(name, b"").decode("utf-8", "replace").splitlines()
        added = removed = 0
        for line in difflib.unified_diff(old, new, lineterm="", n=0):
            if line.startswith("+") and not line.startswith("+++"):
                added += 1
            elif line.startswith("-") and not line.startswith("---"):
                removed += 1
        ratio = difflib.SequenceMatcher(None, old, new, autojunk=False).ratio() if old or new else 1.0
        files[name] = {"lines": len(new), "starter_lines": len(old), "added": added, "removed": removed,
                       "similarity_to_starter": round(ratio, 4), "unchanged": new == old}
        added_total += added
        removed_total += removed
    return {"files": files, "lines_added": added_total, "lines_removed": removed_total,
            "lines_changed": added_total + removed_total, "files_changed": sum(not f["unchanged"] for f in files.values())}


def code_features(sources: dict[str, bytes], starter: dict[str, bytes]) -> dict[str, Any]:
    """Everything this module measures for one judged version."""
    total_lines = sum(len(data.decode("utf-8", "replace").splitlines()) for data in sources.values())
    code_lines = sum(
        sum(1 for line in strip_comments(name, data.decode("utf-8", "replace")).splitlines() if line.strip())
        for name, data in sources.items()
    )
    return {
        "source": "akolbench/code_features.py regex table (comments stripped textually)",
        "total_lines": total_lines,
        "code_lines": code_lines,
        "bytes": sum(len(data) for data in sources.values()),
        "diff_vs_starter": diff_stats(sources, starter),
        "counts": count_features(sources),
        "starter_counts": count_features(starter),
    }
