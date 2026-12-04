// See akol_driver.hpp for the protocol. This file owns main().
#include "akol_driver.hpp"

#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

// Why: the manifest is plain text so this parser needs no JSON library.
//   in|out <name> <dtype> <ndim> <d0> ... <shared-memory name>
//   fparam <name> <value>      iparam <name> <value>
// Buffers are POSIX shared memory the judge created (the same transport in
// every language). Inputs are mapped read-only.
akol::Call read_manifest(const char* path) {
    akol::Call call;
    std::ifstream file(path);
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream row(line);
        std::string kind, name;
        row >> kind >> name;
        if (kind == "in" || kind == "out") {
            akol::Buffer buffer;
            int ndim = 0;
            std::string shm_name;
            row >> buffer.dtype >> ndim;
            buffer.shape.resize(ndim);
            long long count = 1;
            for (auto& d : buffer.shape) { row >> d; count *= d; }
            row >> shm_name;
            buffer.bytes = count * (buffer.dtype == "i4" ? 4 : 8);
            int fd = shm_open(shm_name.c_str(), kind == "in" ? O_RDONLY : O_RDWR, 0);
            if (fd < 0) std::exit(3);
            buffer.data = mmap(nullptr, buffer.bytes > 0 ? buffer.bytes : 1,
                               kind == "in" ? PROT_READ : PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (buffer.data == MAP_FAILED) std::exit(3);
            close(fd);
            (kind == "in" ? call.inputs : call.outputs)[name] = buffer;
        } else if (kind == "fparam") {
            row >> call.fparams[name];
        } else if (kind == "iparam") {
            row >> call.iparams[name];
        }
    }
    return call;
}

// Why: a new `load` replaces the previous case; its mappings are released so
// a long evaluation does not accumulate them.
void release(akol::Call& call) {
    for (auto* group : {&call.inputs, &call.outputs})
        for (auto& item : *group) munmap(item.second.data, item.second.bytes > 0 ? item.second.bytes : 1);
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    // Why: the kernel may print; keep the protocol on a private descriptor and
    // send the kernel's stdout to stderr so it cannot corrupt the replies.
    int reply_fd = dup(1);
    dup2(2, 1);
    FILE* reply = fdopen(reply_fd, "w");
    auto say = [&](const char* word) { std::fprintf(reply, "%s\n", word); std::fflush(reply); };

    akol::Call call;
    std::string command;
    while (std::getline(std::cin, command)) {
        if (command.rfind("load ", 0) == 0) {
            release(call);
            call = read_manifest(command.substr(5).c_str());
            say("loaded");
        } else if (command == "warmup") {
            akol_run(call);
            say("ready");
        } else if (command == "empty") {
            say("done");
        } else if (command == "go") {
            akol_run(call);
            say("done");
        } else if (command == "fetch") {
            // Shared memory is already visible to the judge: nothing to flush or
            // copy on a CPU (the same in every language).
            say("fetched");
        } else if (command == "quit") {
            break;
        }
    }
    return 0;
}
