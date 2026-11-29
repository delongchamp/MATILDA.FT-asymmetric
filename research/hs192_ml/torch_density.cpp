#include "scft_hsml_plugin.h"

#include <ATen/ATen.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/script.h>

#include <chrono>
#include <cstdio>
#include <exception>
#include <memory>
#include <stdexcept>

namespace {
using Clock = std::chrono::steady_clock;
struct Model {
    torch::jit::Module network;
    at::ScalarType dtype;
    double opened;
};

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

void synchronize() {
    const auto status = cudaStreamSynchronize(nullptr);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void report(char* error, std::size_t capacity, const std::exception& failure) {
    if (capacity) std::snprintf(error, capacity, "%s", failure.what());
}
}

extern "C" void* hsml_open_model(const char* path, int half, char* error, std::size_t capacity) {
    try {
        const auto started = Clock::now();
        c10::InferenceMode inference;
        const c10::cuda::CUDAGuard device_guard(0);
        const c10::cuda::CUDAStreamGuard stream_guard(c10::cuda::getDefaultCUDAStream(0));
        const auto dtype = half ? at::kHalf : at::kFloat;
        auto model = torch::jit::load(path, c10::Device(c10::kCPU));
        model.to(c10::Device(c10::kCUDA, 0), dtype);
        model.eval();
        synchronize();
        return new Model{std::move(model), dtype, elapsed(started)};
    } catch (const std::exception& failure) {
        report(error, capacity, failure);
        return nullptr;
    }
}

extern "C" int hsml_predict_density(void* opaque, HsmlDensityCall* call, char* error, std::size_t capacity) {
    try {
        auto& model = *static_cast<Model*>(opaque);
        c10::InferenceMode inference;
        const c10::cuda::CUDAGuard device_guard(0);
        // MATILDA's paired workers join their streams before returning to the default stream.
        const c10::cuda::CUDAStreamGuard stream_guard(c10::cuda::getDefaultCUDAStream(0));
        const std::vector<int64_t> shape{call->z, call->y, call->x};
        if (call->z % 4 || call->y % 4 || call->x % 4)
            throw std::runtime_error("Both pooling levels require four-voxel alignment");
        const auto complex = at::TensorOptions().device(at::kCUDA, 0).dtype(at::kComplexDouble);
        const auto wrap = [&](const void* pointer) { return at::from_blob(const_cast<void*>(pointer), shape, complex); };
        const auto a = wrap(call->potential_ps), b = wrap(call->potential_pmma);
        auto started = Clock::now();
        const auto mask = at::real(wrap(call->particle_density)).to(model.dtype) /
                          call->concentration_times_chain_length;
        const auto inputs = at::stack({at::real(a).to(model.dtype), at::imag(a).to(model.dtype),
                                      at::real(b).to(model.dtype), at::imag(b).to(model.dtype),
                                      mask, at::full_like(mask, call->total_ps_fraction),
                                      at::full_like(mask, call->total_pmma_fraction)}, 0).unsqueeze(0);
        synchronize();
        call->packing_seconds = elapsed(started);
        started = Clock::now();
        const auto product = model.network.forward({inputs}).toTensor().to(at::kFloat).squeeze(0);
        synchronize();
        call->inference_seconds = elapsed(started);
        if (product.sizes() != at::IntArrayRef({4, call->z, call->y, call->x}))
            throw std::runtime_error("Density model must return real and imaginary channels for both polymers");
        started = Clock::now();
        const auto write = [&](int start, double amount, void* target) {
            auto real = product.select(0, start);
            auto imag = product.select(0, start + 1);
            const auto rmean = real.mean(), imean = imag.mean();
            const auto denominator = rmean.square() + imean.square();
            if (!denominator.isfinite().item<bool>() || denominator.item<float>() <= 1e-12f)
                throw std::runtime_error("Density model has an unusable canonical complex integral");
            const auto scale = amount * call->concentration_times_chain_length / denominator;
            const auto normalized = at::complex(scale * (real * rmean + imag * imean),
                                                scale * (imag * rmean - real * imean));
            if (!at::isfinite(normalized).all().item<bool>())
                throw std::runtime_error("Density model returned nonfinite values");
            wrap(target).copy_(normalized);
        };
        write(0, call->total_ps_fraction, call->density_ps);
        write(2, call->total_pmma_fraction, call->density_pmma);
        synchronize();
        call->scatter_seconds = elapsed(started);
        call->cold_seconds = model.opened;
        model.opened = 0.0;
        return 0;
    } catch (const std::exception& failure) {
        report(error, capacity, failure);
        return 1;
    }
}

extern "C" void hsml_close_model(void* opaque) {
    delete static_cast<Model*>(opaque);
    // Return caching-allocator reservations to the native solver before its FP64 transition.
    try {
        c10::cuda::CUDACachingAllocator::emptyCache();
    } catch (...) {
        // The native caller records the measured free memory and can restart cleanly.
    }
}
