#pragma once

#include "notebook.hpp"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

inline void cl_check(cl_int status, const char* operation) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
    }
}

struct OpenCLState {
    cl_context context = nullptr;
    cl_device_id device = nullptr;
    cl_command_queue queue = nullptr;

    static OpenCLState& instance() {
        static OpenCLState state;
        state.ensure();
        return state;
    }

    void ensure() {
        if (context != nullptr) {
            return;
        }
        cl_uint platforms_n = 0;
        cl_check(clGetPlatformIDs(0, nullptr, &platforms_n), "clGetPlatformIDs");
        if (platforms_n == 0) {
            throw std::runtime_error("no OpenCL platforms");
        }
        std::vector<cl_platform_id> platforms(platforms_n);
        cl_check(clGetPlatformIDs(platforms_n, platforms.data(), nullptr), "clGetPlatformIDs");
        cl_uint devices_n = 0;
        if (clGetDeviceIDs(platforms.front(), CL_DEVICE_TYPE_GPU, 0, nullptr, &devices_n) != CL_SUCCESS ||
            devices_n == 0) {
            throw std::runtime_error("no OpenCL GPU");
        }
        std::vector<cl_device_id> devices(devices_n);
        cl_check(
            clGetDeviceIDs(platforms.front(), CL_DEVICE_TYPE_GPU, devices_n, devices.data(), nullptr),
            "clGetDeviceIDs"
        );
        device = devices.front();
        cl_device_fp_config fp64 = 0;
        cl_check(
            clGetDeviceInfo(device, CL_DEVICE_DOUBLE_FP_CONFIG, sizeof(fp64), &fp64, nullptr),
            "fp64 config"
        );
        if (fp64 == 0) {
            throw std::runtime_error("OpenCL GPU has no double precision");
        }
        cl_int error = 0;
        context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &error);
        cl_check(error, "clCreateContext");
        queue = clCreateCommandQueue(context, device, 0, &error);
        cl_check(error, "clCreateCommandQueue");
    }
};

inline std::filesystem::path opencl_kernel_path(const std::string& name) {
    return std::filesystem::path(__FILE__).parent_path() / name;
}

inline cl_program build_program(const std::filesystem::path& path, const char* options = "") {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("failed to read " + path.string());
    }
    std::ostringstream buffer;
    buffer << input.rdbuf();
    const std::string source = buffer.str();
    const char* text = source.c_str();
    const std::size_t length = source.size();
    cl_int error = 0;
    OpenCLState& state = OpenCLState::instance();
    cl_program program = clCreateProgramWithSource(state.context, 1, &text, &length, &error);
    cl_check(error, "clCreateProgramWithSource");
    error = clBuildProgram(program, 1, &state.device, options, nullptr, nullptr);
    if (error != CL_SUCCESS) {
        std::size_t log_size = 0;
        clGetProgramBuildInfo(program, state.device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
        std::vector<char> log(log_size + 1, '\0');
        clGetProgramBuildInfo(program, state.device, CL_PROGRAM_BUILD_LOG, log_size, log.data(), nullptr);
        clReleaseProgram(program);
        throw std::runtime_error(std::string("OpenCL build failed:\n") + log.data());
    }
    return program;
}

template <typename Real>
inline cl_mem upload_typed(Real* host, std::size_t count) {
    cl_int error = 0;
    cl_mem buffer = clCreateBuffer(
        OpenCLState::instance().context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
        count * sizeof(Real), host, &error
    );
    cl_check(error, "clCreateBuffer");
    return buffer;
}

template <typename Real>
inline void download_typed(cl_mem buffer, Real* host, std::size_t count) {
    cl_check(
        clEnqueueReadBuffer(
            OpenCLState::instance().queue, buffer, CL_TRUE, 0, count * sizeof(Real),
            host, 0, nullptr, nullptr
        ),
        "clEnqueueReadBuffer"
    );
}

// block is the work-group edge. Global size rounds up so partial grids still launch.
// build_options is empty for Float64 and "-DGS_FLOAT" for Float32.
template <typename Real>
inline void run_opencl_typed(
    const std::filesystem::path& kernel_file, Real* u_host, Real* v_host, std::size_t count,
    int nx, int ny, int nz, const GrayScottParams& params, int steps, int block, const char* build_options
) {
    OpenCLState& state = OpenCLState::instance();
    cl_program program = build_program(kernel_file, build_options);
    cl_int error = 0;
    cl_kernel calculate = clCreateKernel(program, "calculate_gs", &error);
    cl_check(error, "calculate_gs");
    cl_kernel update = clCreateKernel(program, "update_gs", &error);
    cl_check(error, "update_gs");
    cl_mem u = upload_typed(u_host, count);
    cl_mem v = upload_typed(v_host, count);
    cl_mem du = clCreateBuffer(state.context, CL_MEM_READ_WRITE, count * sizeof(Real), nullptr, &error);
    cl_check(error, "du");
    cl_mem dv = clCreateBuffer(state.context, CL_MEM_READ_WRITE, count * sizeof(Real), nullptr, &error);
    cl_check(error, "dv");
    const Real d_u = static_cast<Real>(params.D_u);
    const Real d_v = static_cast<Real>(params.D_v);
    const Real feed = static_cast<Real>(params.F);
    const Real kill = static_cast<Real>(params.k);
    const Real dt = static_cast<Real>(params.dt);
    const Real dx = static_cast<Real>(params.dx);
    auto round_up = [block](int n) {
        return static_cast<std::size_t>(((n + block - 1) / block) * block);
    };
    const std::size_t global[3] = {round_up(nx), round_up(ny), round_up(nz)};
    const std::size_t local[3] = {
        static_cast<std::size_t>(block), static_cast<std::size_t>(block), static_cast<std::size_t>(block)
    };
    for (int step = 0; step < steps; ++step) {
        cl_uint arg = 0;
        cl_check(clSetKernelArg(calculate, arg++, sizeof(cl_mem), &du), "arg");
        cl_check(clSetKernelArg(calculate, arg++, sizeof(cl_mem), &dv), "arg");
        cl_check(clSetKernelArg(calculate, arg++, sizeof(cl_mem), &u), "arg");
        cl_check(clSetKernelArg(calculate, arg++, sizeof(cl_mem), &v), "arg");
        cl_check(clSetKernelArg(calculate, arg++, sizeof(Real), &d_u), "arg");
        cl_check(clSetKernelArg(calculate, arg++, sizeof(Real), &d_v), "arg");
        cl_check(clSetKernelArg(calculate, arg++, sizeof(Real), &feed), "arg");
        cl_check(clSetKernelArg(calculate, arg++, sizeof(Real), &kill), "arg");
        cl_check(clSetKernelArg(calculate, arg++, sizeof(Real), &dx), "arg");
        cl_check(clSetKernelArg(calculate, arg++, sizeof(int), &nx), "arg");
        cl_check(clSetKernelArg(calculate, arg++, sizeof(int), &ny), "arg");
        cl_check(clSetKernelArg(calculate, arg++, sizeof(int), &nz), "arg");
        cl_check(
            clEnqueueNDRangeKernel(state.queue, calculate, 3, nullptr, global, local, 0, nullptr, nullptr),
            "calculate launch"
        );
        arg = 0;
        cl_check(clSetKernelArg(update, arg++, sizeof(cl_mem), &u), "arg");
        cl_check(clSetKernelArg(update, arg++, sizeof(cl_mem), &v), "arg");
        cl_check(clSetKernelArg(update, arg++, sizeof(cl_mem), &du), "arg");
        cl_check(clSetKernelArg(update, arg++, sizeof(cl_mem), &dv), "arg");
        cl_check(clSetKernelArg(update, arg++, sizeof(Real), &dt), "arg");
        cl_check(clSetKernelArg(update, arg++, sizeof(int), &nx), "arg");
        cl_check(clSetKernelArg(update, arg++, sizeof(int), &ny), "arg");
        cl_check(clSetKernelArg(update, arg++, sizeof(int), &nz), "arg");
        cl_check(
            clEnqueueNDRangeKernel(state.queue, update, 3, nullptr, global, local, 0, nullptr, nullptr),
            "update launch"
        );
    }
    download_typed(u, u_host, count);
    download_typed(v, v_host, count);
    clReleaseMemObject(u);
    clReleaseMemObject(v);
    clReleaseMemObject(du);
    clReleaseMemObject(dv);
    clReleaseKernel(calculate);
    clReleaseKernel(update);
    clReleaseProgram(program);
}

inline void run_opencl(
    const std::filesystem::path& kernel_file, GrayScottFields& fields, const GrayScottParams& params,
    int steps, int block
) {
    run_opencl_typed<double>(
        kernel_file, fields.U.data(), fields.V.data(), fields.U.size(), fields.nx, fields.ny, fields.nz,
        params, steps, block, ""
    );
}
