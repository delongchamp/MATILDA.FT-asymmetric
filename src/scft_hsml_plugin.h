#ifndef MATILDA_SCFT_HSML_PLUGIN_H
#define MATILDA_SCFT_HSML_PLUGIN_H

#include <cstddef>

struct HsmlDensityCall {
    const void* potential_ps;
    const void* potential_pmma;
    const void* particle_density;
    void* density_ps;
    void* density_pmma;
    int z, y, x;
    double concentration_times_chain_length;
    double total_ps_fraction;
    double total_pmma_fraction;
    double cold_seconds = 0.0;
    double packing_seconds = 0.0;
    double inference_seconds = 0.0;
    double scatter_seconds = 0.0;
};

extern "C" {
    void* hsml_open_model(const char* path, int half, char* error, std::size_t capacity);
    int hsml_predict_density(void* model, HsmlDensityCall* call, char* error, std::size_t capacity);
    void hsml_close_model(void* model);
}

#endif
