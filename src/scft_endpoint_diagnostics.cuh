struct PhaseResidualAt {
    PhysicalResidual maps;
    const double* oldA;
    const double* oldB;

    __host__ __device__ Sums operator()(int i) const {
        double closure, exchange, pore;
        maps(i, closure, exchange, pore);
        const double da = (maps.a[i].real() - oldA[i]) * maps.densityScale;
        const double db = (maps.b[i].real() - oldB[i]) * maps.densityScale;
        return {pore, closure * closure, pore * exchange * exchange, pore * da * da, pore * db * db};
    }
};

__global__ void savePhaseDensities(PhysicalResidual maps, int sites, double* a, double* b) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < sites) {
        a[i] = maps.a[i].real();
        b[i] = maps.b[i].real();
    }
}

class EndpointPhaseTrace {
    static constexpr int window = 40;
    struct Row {
        int update = 0;
        size_t evals = 0;
        bool fp64 = false;
        MixStepOutcome mix{};
        double closure = 0, exchange = 0, drift = 0;
    };
    thrust::device_vector<double> history;
    std::array<Row, window + 1> before{};
    std::ofstream stream;
    int endpoint = 0;

    void write(const Row& r) {
        stream << r.update << ',' << r.update - endpoint << ',' << r.evals << ',' << r.fp64 << ','
               << r.mix.fitPhase << ',' << r.mix.eligible << ',' << r.mix.attempted << ','
               << r.mix.accepted << ',' << r.mix.rejected << ',' << r.mix.rankReset << ','
               << r.mix.scheduledReset << ',' << r.closure << ',' << r.exchange << ',' << r.drift << '\n';
    }

public:
    explicit EndpointPhaseTrace(const Path& out, int sites)
        : history(size_t(2) * checkEvery * sites), stream(openOutput(out / "endpoint-phases.csv")) {
        stream << "updates,from_endpoint,field_evals,fp64,fit_phase,eligible,fit_attempted,fit_accepted,"
                  "raw_rejected,rank_reset,scheduled_reset,closure_rms,exchange_rms,drift_10_rms\n";
    }

    void record(const FTS_Box& box, const BinaryModel& model, int update, MixStepOutcome mix) {
        if (endpoint && update > endpoint + window) return;
        const auto maps = residualMaps(box, model);
        const int sites = box.M;
        auto* oldA = thrust::raw_pointer_cast(history.data()) + size_t(2) * (update % checkEvery) * sites;
        auto* oldB = oldA + sites;
        if (update > checkEvery) {
            const auto first = thrust::make_counting_iterator(0);
            const auto sums = thrust::transform_reduce(thrust::device, first, first + sites,
                PhaseResidualAt{maps, oldA, oldB}, Sums{}, AddSums{});
            const Row row{update, box.densityEvaluations, observedBondsInDouble(box), mix,
                          std::sqrt(sums.pressure / sites), std::sqrt(sums.exchange / sums.weight),
                          std::sqrt(std::max(sums.driftA, sums.driftB) / sums.weight)};
            if (endpoint) {
                write(row);
                stream.flush();
            } else {
                before[update % before.size()] = row;
            }
        }
        savePhaseDensities<<<(sites + mixThreads - 1) / mixThreads, mixThreads>>>(maps, sites, oldA, oldB);
    }

    void markEndpoint(int update) {
        endpoint = update;
        for (int i = std::max(update - window, checkEvery + 1); i <= update; ++i) {
            const auto& row = before[i % before.size()];
            if (row.update == i) write(row);
        }
        stream.flush();
    }

    void checkpoint(CheckpointIO& io) {
        io.values(before, endpoint);
        io.device(history);
    }
};

__device__ double localComposition(const PhysicalResidual& maps, int i) {
    const double a = maps.a[i].real() * maps.densityScale;
    const double b = maps.b[i].real() * maps.densityScale;
    return b / fmax(a + b, 1e-12);
}

struct CompositionChangeAt {
    PhysicalResidual maps;
    const double* previous;

    __device__ double operator()(int i) const {
        const double mask = maps.mask ? maps.mask[i].real() * maps.densityScale : 0.0;
        const double weight = fmin(fmax(1.0 - mask, 0.0), 1.0);
        const double delta = localComposition(maps, i) - previous[i];
        return weight >= 0.1 ? weight * delta * delta : 0.0;
    }
};

__global__ void saveComposition(PhysicalResidual maps, int sites, double* values) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < sites) values[i] = localComposition(maps, i);
}

class CompositionLagTrace {
    const int lagChecks;
    thrust::device_vector<double> history;
    std::vector<bool> fp64History;
    std::ofstream stream;

public:
    CompositionLagTrace(const Path& out, int sites, int lag)
        : lagChecks(lag / checkEvery), history(size_t(lagChecks) * sites), fp64History(lagChecks),
          stream(openOutput(out / "composition-lag.csv")) {
        stream << "updates,from_update,fp64,from_fp64,pore_composition_rms,native_check_pass\n";
    }

    void checkpoint(CheckpointIO& io) {
        io.device(history);
        for (int i = 0; i < lagChecks; ++i) {
            bool precision = fp64History[i];
            io.values(precision);
            fp64History[i] = precision;
        }
    }

    void record(const FTS_Box& box, const BinaryModel& model, int update, double poreWeight, bool pass) {
        const int sites = box.M;
        const int slot = (update / checkEvery) % lagChecks;
        auto* previous = thrust::raw_pointer_cast(history.data()) + size_t(slot) * sites;
        const bool fp64 = observedBondsInDouble(box);
        const auto maps = residualMaps(box, model);
        if (update > lagChecks * checkEvery) {
            const auto first = thrust::make_counting_iterator(0);
            const double square = thrust::transform_reduce(thrust::device, first, first + sites,
                CompositionChangeAt{maps, previous}, 0.0, thrust::plus<double>{});
            stream << update << ',' << update - lagChecks * checkEvery << ',' << fp64 << ','
                   << fp64History[slot] << ',' << std::sqrt(square / poreWeight) << ',' << pass << '\n';
        }
        saveComposition<<<(sites + mixThreads - 1) / mixThreads, mixThreads>>>(maps, sites, previous);
        fp64History[slot] = fp64;
    }
};

struct RegisteredCompositionAt {
    PhysicalResidual maps;
    const double* previous;

    __device__ Sums operator()(int i) const {
        const double mask = maps.mask ? maps.mask[i].real() * maps.densityScale : 0.0;
        const double weight = fmin(fmax(1.0 - mask, 0.0), 1.0);
        if (weight < 0.1) return {};
        const double before = previous[i], delta = localComposition(maps, i) - before;
        return {weight, weight * delta * delta, weight * before, weight * before * before, weight * delta};
    }
};

class RegisteredCompositionTrace {
    static constexpr int slots = 21;
    thrust::device_vector<double> history;
    std::array<int, slots> updates{};
    std::array<bool, slots> fp64{};
    std::ofstream stream;

public:
    RegisteredCompositionTrace(const Path& out, int sites)
        : history(size_t(slots) * sites), stream(openOutput(out / "registered-composition.csv")) {
        stream << "updates,from_update,seconds,field_evals,fp64,from_fp64,signed_mean,rms,relative,native_pass\n";
    }

    ScftCompositionLags record(const FTS_Box& box, const BinaryModel& model, int update, bool pass) {
        const int sites = box.M, check = update / checkEvery, slot = check % slots;
        const auto maps = residualMaps(box, model);
        auto* samples = thrust::raw_pointer_cast(history.data());
        const bool precision = observedBondsInDouble(box);
        const auto first = thrust::make_counting_iterator(0);
        ScftCompositionLags measured;
        for (const int lag : {5, 10, 20}) {
            if (check <= lag) continue;
            const int previous = (check - lag) % slots;
            if (updates[previous] != update - lag * checkEvery) continue;
            const auto totals = thrust::transform_reduce(thrust::device, first, first + sites,
                RegisteredCompositionAt{maps, samples + size_t(previous) * sites}, Sums{}, AddSums{});
            const double mean = totals.exchange / totals.weight;
            const double std = std::sqrt(std::max(0.0, totals.driftA / totals.weight - mean * mean));
            const double rms = std::sqrt(totals.pressure / totals.weight);
            const double relative = rms / std::max(0.1, std);
            if (precision && fp64[previous]) {
                if (lag == 5) measured.d50 = rms;
                if (lag == 10) measured.d100 = relative;
                if (lag == 20) measured.d200 = relative;
            }
            stream << update << ',' << updates[previous] << ',' << secondsSince(processStart) << ','
                   << box.densityEvaluations << ',' << precision << ',' << fp64[previous] << ','
                   << totals.driftB / totals.weight << ',' << rms << ',' << relative
                   << ',' << pass << '\n' << std::flush;
        }
        saveComposition<<<(sites + mixThreads - 1) / mixThreads, mixThreads>>>(
            maps, sites, samples + size_t(slot) * sites);
        updates[slot] = update;
        fp64[slot] = precision;
        return measured;
    }

    void checkpoint(CheckpointIO& io) {
        io.values(updates, fp64);
        io.device(history);
    }
};

int observeInteger(const char* name) {
    const char* setting = std::getenv(name);
    if (!setting) return 0;
    const std::string_view value(setting);
    int result = 0;
    const auto read = std::from_chars(value.data(), value.data() + value.size(), result);
    if (read.ec != std::errc{} || read.ptr != value.data() + value.size() || result < 1) {
        throw std::runtime_error(std::string(name) + " requires a positive integer");
    }
    return result;
}

void writeDensitySnapshot(const Path& destination, const FTS_Box& box, const BinaryModel& model,
                          int update, double closure, double exchange, double drift,
                          const AndersonMixer* mixer = nullptr) {
    std::filesystem::create_directories(destination);
    const double coldSeconds = secondsSince(processStart);
    const double scale = 1.0 / (box.C * box.Nr);
    writeNpy(destination / "phi_ps.npy", box, box.Species[model.a].d_density, scale);
    writeNpy(destination / "phi_pmma.npy", box, box.Species[model.b].d_density, scale);
    if (mixer) {
        writeNpy(destination / "w_pressure.npy", box, mixer->pressure.d_wpl, 1.0, true);
        writeNpy(destination / "w_flory_plus.npy", box, mixer->flory.d_wpl, 1.0, true);
        writeNpy(destination / "w_flory_minus.npy", box, mixer->flory.d_wmi, 1.0, true);
    }
    const Path temporary = destination / "state.tmp";
    {
        auto meta = openOutput(temporary);
        meta << "{\"updates\":" << update << ",\"field_evals\":" << box.densityEvaluations
             << ",\"seconds\":" << coldSeconds << ",\"fp64\":"
             << (observedBondsInDouble(box) ? "true" : "false") << ",\"closure_rms\":" << closure
             << ",\"exchange_rms\":" << exchange << ",\"drift_rms\":" << drift << "}\n";
    }
    std::filesystem::rename(temporary, destination / "state.json");
}
