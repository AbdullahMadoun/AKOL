// Judge-owned child-side runtime for C++ tracks. Not editable by the agent.
//
// The judge starts `./candidate` and talks to it over a pipe:
//
//   load <manifest> -> map the shared buffers it names      reply: loaded
//   warmup  -> run the kernel once on the warm-up inputs    reply: ready
//   empty   -> do nothing (measures protocol overhead)      reply: done
//   go      -> run the kernel on the inputs now in place    reply: done
//   fetch   -> make the outputs visible to the judge        reply: fetched
//   quit
//
// Inputs and outputs are POSIX shared memory mapped by both sides. The judge
// writes fresh inputs while this process is stopped and starts its timer as it
// resumes it, so nothing can be computed ahead of the timer.
#pragma once

#include <map>
#include <string>
#include <vector>

namespace akol {

struct Buffer {
    std::string dtype;            // f8 | i8 | i4
    std::vector<long long> shape; // as the oracle declares it
    void* data = nullptr;
    long long bytes = 0;
};

// What one call hands to the task glue: named arrays and named scalars.
struct Call {
    std::map<std::string, Buffer> inputs, outputs;
    std::map<std::string, double> fparams;
    std::map<std::string, long long> iparams;

    template <typename T> const T* in(const std::string& name) const {
        return static_cast<const T*>(inputs.at(name).data);
    }
    template <typename T> T* out(const std::string& name) const {
        return static_cast<T*>(outputs.at(name).data);
    }
    long long dim(const std::string& name, int axis) const { return inputs.at(name).shape.at(axis); }
    double f(const std::string& name) const { return fparams.at(name); }
    long long i(const std::string& name) const { return iparams.at(name); }
};

}  // namespace akol

// Defined in the track's judge/glue.cpp: unpack the call and run the kernel.
void akol_run(const akol::Call& call);
