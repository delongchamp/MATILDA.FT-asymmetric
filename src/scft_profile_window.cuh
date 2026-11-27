class ScftProfileWindow {
    const int first, count;
    const bool capture;
    std::vector<cudaEvent_t> starts, stops;
    bool capturing = false;
    int used = 0;

    static void checked(cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }

public:
    ScftProfileWindow(int first_, int count_)
        : first(first_), count(count_),
          capture(std::getenv("SCFT_MATILDA_PROFILE_CAPTURE") != nullptr), starts(count), stops(count) {
        for (auto& event : starts) checked(cudaEventCreate(&event));
        for (auto& event : stops) checked(cudaEventCreate(&event));
    }

    ~ScftProfileWindow() {
        if (capturing) (void)cudaProfilerStop();
        for (auto event : starts) (void)cudaEventDestroy(event);
        for (auto event : stops) (void)cudaEventDestroy(event);
    }

    bool contains(int update) const { return count && update >= first && update - first < count; }

    void begin(int update) {
        if (update == first && capture) {
            checked(cudaDeviceSynchronize());
            checked(cudaProfilerStart());
            capturing = true;
        }
        checked(cudaEventRecord(starts[update - first]));
    }

    void end(int update) {
        checked(cudaEventRecord(stops[update - first]));
        used = update - first + 1;
        if (used == count && capturing) {
            checked(cudaEventSynchronize(stops.back()));
            checked(cudaProfilerStop());
            capturing = false;
        }
    }

    void exportTo(const Path& file) {
        if (used == 0) return;
        checked(cudaEventSynchronize(stops[used - 1]));
        auto stream = openOutput(file);
        stream << "iteration,device_elapsed_ms\n";
        for (int i = 0; i < used; ++i) {
            float ms = 0.0f;
            checked(cudaEventElapsedTime(&ms, starts[i], stops[i]));
            stream << first + i << ',' << ms << '\n';
        }
    }
};
