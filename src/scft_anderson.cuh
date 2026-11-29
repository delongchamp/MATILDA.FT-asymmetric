constexpr int maxMixHistory = 10;
constexpr int mixThreads = 128;
constexpr int mixPartials = 12;
constexpr int parallelNormPartials = 96;

enum class GramLayout { Square, Ordered, Extend };
enum class MixTrial { Parent, Reset, Period2, Period4, RidgeFixed, RidgeAdaptive, Rpm1, Rpm2,
                      BlockDiag, Block2, Block4 };

struct AndersonMixer;
struct MixWindow;
struct MixIntervention {
    virtual bool attempt(AndersonMixer& mixer, MixWindow window, int update, int next) = 0;
    virtual void committed(AndersonMixer&, int, bool) {}
    virtual ~MixIntervention() = default;
};

MixTrial requestedTrial() {
    const char* option = std::getenv("SCFT_MATILDA_MIX_TRIAL");
    if (!option || std::string_view(option) == "parent") return MixTrial::Parent;
    const std::string_view name(option);
    if (name == "reset") return MixTrial::Reset;
    if (name == "period2") return MixTrial::Period2;
    if (name == "period4") return MixTrial::Period4;
    if (name == "ridge_fixed") return MixTrial::RidgeFixed;
    if (name == "ridge_adapt") return MixTrial::RidgeAdaptive;
    if (name == "rpm1") return MixTrial::Rpm1;
    if (name == "rpm2") return MixTrial::Rpm2;
    if (name == "block_diag") return MixTrial::BlockDiag;
    if (name == "block2") return MixTrial::Block2;
    if (name == "block4") return MixTrial::Block4;
    throw std::runtime_error("Unsupported Anderson experiment: " + std::string(name));
}

struct RidgeAgreement {
    static constexpr double initial = 1e-4;
    double lambda = initial;
    double currentSquare = 0.0;
    double prediction = 0.0;
    double actual = 0.0;

    void update(double nextSquare, bool rejected) {
        actual = currentSquare - nextSquare;
        if (rejected || !(prediction > 1e-12 * currentSquare) || actual / prediction < 0.25) {
            lambda = std::min(1.0, 4 * lambda);
        } else if (actual / prediction > 0.75) {
            lambda = std::max(1e-8, 0.5 * lambda);
        }
    }
};

struct MixFields {
    Complex* field[3];
    const Complex* force[3];
    double timestep[3];
};

enum class FieldCoordinates { Full, Projected, Reduced };

FieldCoordinates fieldCoordinates() {
    const char* name = std::getenv("SCFT_MATILDA_FIELD_COORDS");
    if (!name) return FieldCoordinates::Full;
    if (std::string_view(name) == "projected") return FieldCoordinates::Projected;
    if (std::string_view(name) == "reduced") return FieldCoordinates::Reduced;
    throw std::runtime_error("Field coordinates must be projected or reduced");
}

__global__ void projectBinaryFields(MixFields fields, const Complex* particle,
                                    double scale, double chi, int sites) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= sites) return;
    const Complex mobile = particle ? Complex{1.0} - scale * particle[i] : Complex{1.0};
    const Complex plus = Complex{0.0, -0.5 * chi} * mobile;
    fields.field[0][i] = (fields.field[0][i] + fields.field[1][i]) - plus;
    fields.field[1][i] = plus;
}

struct MixWindow {
    int history;
    int slot[maxMixHistory + 1];
    double gamma[maxMixHistory];
};

void checkMixCuda(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

thrust::device_vector<double> pressureMultiplier(FTS_Box& box, const char* option) {
    if (!option) return {};
    char* end = nullptr;
    const double cap = std::strtod(option, &end);
    if (end == option || *end || !std::isfinite(cap) || cap < 1.0 || cap > 4.0) {
        throw std::runtime_error("Anderson pressure multiplier requires a cap from 1 to 4");
    }
    if (cap == 1.0) return {};
    std::vector<const LinearMolec*> chains;
    double zeroResponse = 0.0;
    for (const auto* molecule : box.Molecs) {
        if (molecule->molec_type == "HParticle") continue;
        const auto* chain = dynamic_cast<const LinearMolec*>(molecule);
        if (!chain || chain->doSmear || chain->Ntot < 1 || chain->activity > 0 || chain->phi <= 0) {
            throw std::runtime_error("Pressure response requires canonical, unsmeared linear chains");
        }
        chains.push_back(chain);
        zeroResponse += chain->phi * chain->Ntot;
    }
    if (chains.empty() || box.Nr <= 1) throw std::runtime_error("Missing pressure response model");
    const double inverseSites = 1.0 / box.M;
    thrust::host_vector<double> multiplier(box.M, inverseSites);
    std::vector<double> wavevector(box.returnDimension());
    const auto gain = [&](double squaredWave) {
        const double bond = std::exp(-squaredWave / (box.Nr - 1.0));
        double response = 0.0;
        for (const auto* chain : chains) {
            const int sites = chain->Ntot;
            double sum = sites;
            double power = bond;
            for (int distance = 1; distance < sites; ++distance, power *= bond) {
                sum += 2 * (sites - distance) * power;
            }
            response += chain->phi * sum / sites;
        }
        return std::clamp(zeroResponse / response, 1.0, cap);
    };
    scftRaceStage("pressure_symbol_begin", 0, box.densityEvaluations);
    double saturated = std::numeric_limits<double>::infinity();
    if (std::getenv("SCFT_MATILDA_PRESSURE_CLIPPED_SETUP") && gain(1024 * (box.Nr - 1.0)) == cap) {
        // The response is a polynomial in exp(-k²/(Nr-1)) with nonnegative
        // coefficients. Only skip modes beyond a point confirmed to clip.
        double lower = 0;
        saturated = 1024 * (box.Nr - 1.0);
        for (int i = 0; i < 48; ++i) {
            const double middle = (lower + saturated) * 0.5;
            if (gain(middle) == cap) saturated = middle;
            else lower = middle;
        }
    }
    for (int i = 1; i < box.M; ++i) {
        const double squaredWave = box.get_kD(i, wavevector.data());
        multiplier[i] = inverseSites * (squaredWave >= saturated ? cap : gain(squaredWave));
    }
    scftRaceStage("pressure_symbol_ready", 0, box.densityEvaluations);
    std::cout << "Anderson pressure response cap " << cap << ", uniform multiplier 1\n";
    return thrust::device_vector<double>(multiplier);
}

__global__ void multiplyPressure(Complex* values, const double* multiplier, int sites) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < sites) values[i] *= multiplier[i];
}

#include "scft_sparse_pressure.cuh"

__global__ void captureMixState(MixFields fields, int sites, Complex* x, Complex* r) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= sites) return;
    for (int component = 0; component < 3; ++component) {
        const int offset = component * sites + i;
        x[offset] = fields.field[component][i];
        r[offset] = -fields.timestep[component] * fields.force[component][i];
    }
}

__global__ void captureReducedState(MixFields fields, int sites, Complex* x, Complex* r,
                                    Complex* raw) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= sites) return;
    for (int c = 0; c < 3; ++c) raw[c * sites + i] = -fields.timestep[c] * fields.force[c][i];
    x[i] = fields.field[0][i] + fields.field[1][i];
    x[sites + i] = fields.field[2][i];
    r[i] = raw[i];
    r[sites + i] = raw[2 * sites + i];
}

__global__ void addFloryPlusToPressure(Complex* pressure, const Complex* plus, int sites) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < sites) pressure[i] += plus[i];
}

__global__ void shiftMixResidual(MixFields fields, Complex* residual, const Complex* shift, int sites) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= sites) return;
    for (int c = 0; c < 3; ++c)
        residual[c * sites + i] += fields.timestep[c] * shift[c * sites + i];
}

__device__ Complex residualColumn(const Complex* r, int width, int i, MixWindow window, int column) {
    if (column == window.history) return r[window.slot[column] * width + i];
    return r[window.slot[column + 1] * width + i] - r[window.slot[column] * width + i];
}

struct MixGramEntry {
    int row;
    int column;
};

template<GramLayout layout>
__host__ __device__ MixGramEntry mixGramEntry(int index, int history) {
    if constexpr (layout == GramLayout::Extend) {
        if (index < history) return {history - 1, index};
        return {index - history, history};
    }
    if constexpr (layout == GramLayout::Ordered) {
        const int triangle = history * (history + 1) / 2;
        if (index >= triangle) return {index - triangle, history};
        int row = 0;
        while (index > row) index -= ++row;
        return {row, index};
    }
    const int dimensions = history + 1;
    return {index / dimensions, index % dimensions};
}

template<GramLayout layout, int channels = 3>
__global__ void mixGram(const Complex* r, int sites, MixWindow window, double* parts) {
    __shared__ double totals[mixThreads];
    const int width = channels * sites;
    const auto [row, column] = mixGramEntry<layout>(blockIdx.x, window.history);
    double sum = 0.0;
    for (int i = blockIdx.y * blockDim.x + threadIdx.x; i < width; i += blockDim.x * gridDim.y) {
        const Complex a = residualColumn(r, width, i, window, row);
        const Complex b = residualColumn(r, width, i, window, column);
        // Compensate for the smaller exchange EM step in the fit.
        const double weight = i / sites == channels - 1 ? 4.0 : 1.0;
        sum += weight * (a.real() * b.real() + a.imag() * b.imag());
    }
    totals[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = mixThreads / 2; stride; stride /= 2) {
        if (threadIdx.x < stride) totals[threadIdx.x] += totals[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) parts[blockIdx.x * gridDim.y + blockIdx.y] = totals[0] / sites;
}

constexpr int maxOrderedGramEntries = maxMixHistory * (maxMixHistory + 3) / 2;
struct GramTile {
    int row, first, second;
};
struct GramTiles {
    GramTile values[maxOrderedGramEntries];
};

__global__ void tiledMixGram(const Complex* r, int sites, MixWindow window, GramTiles tiles, double* parts) {
    __shared__ double totals[2][mixThreads];
    const auto [row, first, second] = tiles.values[blockIdx.x];
    const int width = 3 * sites;
    double a = 0.0, b = 0.0;
    for (int i = blockIdx.y * blockDim.x + threadIdx.x; i < width; i += blockDim.x * gridDim.y) {
        const Complex lhs = residualColumn(r, width, i, window, row);
        const Complex rhs = residualColumn(r, width, i, window, first);
        const double weight = i / sites == 2 ? 4.0 : 1.0;
        a += weight * (lhs.real() * rhs.real() + lhs.imag() * rhs.imag());
        if (second >= 0) {
            const Complex rhs2 = residualColumn(r, width, i, window, second);
            b += weight * (lhs.real() * rhs2.real() + lhs.imag() * rhs2.imag());
        }
    }
    totals[0][threadIdx.x] = a;
    totals[1][threadIdx.x] = b;
    __syncthreads();
    for (int stride = mixThreads / 2; stride; stride /= 2) {
        if (threadIdx.x < stride) {
            totals[0][threadIdx.x] += totals[0][threadIdx.x + stride];
            if (second >= 0) totals[1][threadIdx.x] += totals[1][threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        parts[(2 * blockIdx.x) * gridDim.y + blockIdx.y] = totals[0][0] / sites;
        parts[(2 * blockIdx.x + 1) * gridDim.y + blockIdx.y] = totals[1][0] / sites;
    }
}

template<int channels = 3>
__global__ void applyMix(MixFields fields, int sites, const Complex* x, const Complex* r, MixWindow window) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= sites) return;
    for (int component = 0; component < channels; ++component) {
        const auto index = [&](int j) { return (channels * window.slot[j] + component) * sites + i; };
        int current = index(window.history);
        Complex next = x[current] + r[current];
        for (int h = 0; h < window.history; ++h) {
            const int a = index(h), b = index(h + 1);
            next -= window.gamma[h] * ((x[b] - x[a]) + (r[b] - r[a]));
        }
        if constexpr (channels == 2) {
            if (component == 0) fields.field[0][i] = next - fields.field[1][i];
            else fields.field[2][i] = next;
        } else {
            fields.field[component][i] = next;
        }
    }
}

#include "scft_tier2_mixer.cuh"
#include "scft_tier2_regional.cuh"

struct MixStepOutcome {
    bool fitPhase = false;
    bool eligible = false;
    bool attempted = false;
    bool accepted = false;
    bool rejected = false;
    bool rankReset = false;
    bool scheduledReset = false;
};

struct AndersonMixer {
#ifdef SCFT_HSML_CORPUS
    std::function<void(int)> hsmlRejected;
#endif
    FTS_Box& box;
    PotentialIncompress& pressure;
    PotentialFlory& flory;
    const int history;
    const bool orderedGram;
    const bool cacheGram;
    const bool parallelNorm;
    const MixTrial trial;
    const int cadence;
    const bool ridgeEnabled;
    const bool cadenceGram = std::getenv("SCFT_MATILDA_GRAM_CADENCE_CACHE") != nullptr;
    const bool tiledGram = std::getenv("SCFT_MATILDA_GRAM_TILED") != nullptr;
    const bool verifyCache = std::getenv("SCFT_MATILDA_MIX_VERIFY_CACHE") != nullptr;
    const FieldCoordinates coordinates;
    const int channels, particleSpecies;
    DeviceField x, r;
    DeviceField rawResidual;
    DeviceField forceShift;
    thrust::device_vector<double> partials;
    const ResearchMethod method;
    const PressurePhase pressurePhase;
    thrust::device_vector<double> pressureWeights, accessibility;
    std::unique_ptr<SparsePressurePlan> sparsePressure;
    DeviceField pressureScratch, pressureSums;
    thrust::device_vector<unsigned char> pressureReduceScratch;
    size_t pressureReduceBytes = 0;
    thrust::device_vector<double> nearWall;
    double nearWeight = 0;
    bool regionalApplied = false;
    std::string regionalDetail;
    std::ofstream researchTrace;
    int researchAttempts = 0, researchAccepted = 0, researchExtraEvals = 0;
    int pressureFilterExecutions = 0;
    bool bbReady = false;
    using GramMatrix = std::array<double, (maxMixHistory + 1) * (maxMixHistory + 1)>;
    MixWindow cachedWindow{};
    GramMatrix cachedMatrix{};
    std::array<uint64_t, maxMixHistory + 1> generations{}, cachedGenerations{};
    uint64_t generation = 0;
    int reusedGramEntries = 0, computedGramEntries = 0;
    int head = 0;
    int retained = 1;
    int mixedSteps = 0;
    int rejections = 0;
    int rankRestarts = 0;
    int evictions = 0;
    int clippedSteps = 0;
    int fitAttempts = 0;
    int explicitResets = 0;
    int skippedFits = 0;
    int corrections = 0;
    RidgeAgreement agreement;
    std::ofstream trialTrace;
    std::ofstream fitOracle;
    double norm = 0.0;

    AndersonMixer(FTS_Box& box_, PotentialIncompress& pressure_, PotentialFlory& flory_,
                  int history_, bool orderedGram_, bool cacheGram_, bool parallelNorm_, MixTrial trial_,
                  ResearchMethod method_, int particle, FieldCoordinates coordinates_)
        : box(box_), pressure(pressure_), flory(flory_), history(history_), orderedGram(orderedGram_),
          cacheGram(cacheGram_), parallelNorm(parallelNorm_),
          trial(trial_), cadence(trial == MixTrial::Period4 ? 4 : trial == MixTrial::Period2 ? 2 : 1),
          ridgeEnabled(trial == MixTrial::RidgeFixed || trial == MixTrial::RidgeAdaptive),
          coordinates(coordinates_), channels(coordinates == FieldCoordinates::Reduced ? 2 : 3),
          particleSpecies(particle), x(size_t(history + 1) * channels * box.M), r(x.size()),
          rawResidual(channels == 2 ? 3 * box.M : 0),
          partials(std::max((cadenceGram || tiledGram ? 2 : 1) * gramEntryCount(history) * mixPartials,
                            parallelNorm ? parallelNormPartials : 0)),
          method(method_), pressurePhase(requestedPressurePhase(localizedPressure(method))),
          pressureWeights(pressureMultiplier(box, pressureCap(method))) {
        if ((cadenceGram || tiledGram) && !orderedGram)
            throw std::runtime_error("Cadence and tiled Gram require the ordered backend");
        if (coordinates != FieldCoordinates::Full &&
            (method != ResearchMethod::Direct || trial != MixTrial::Period2 || cadenceGram || tiledGram ||
             std::getenv("SCFT_MATILDA_GMRES_FP64") || std::getenv("SCFT_MATILDA_MIX_LAG_WINDOWS")))
            throw std::runtime_error("Binary coordinates require the direct period-two parent");
        if (cadenceGram) std::cout << "Anderson Gram generation cache enabled\n";
        if (tiledGram) std::cout << "Anderson Gram two-output tiles enabled\n";
        if (std::getenv("SCFT_MATILDA_PRESSURE_SPARSE") && !localizedPressure(method) && !pressureWeights.empty()) {
            auto trial = std::make_unique<SparsePressurePlan>(box, std::strtod(pressureCap(method), nullptr), pressureWeights);
            std::cout << "Sparse pressure modes " << trial->modes.size() << '\n';
            if (trial->active()) sparsePressure = std::move(trial);
        }
        if (localizedPressure(method)) {
            std::cout << "SCFT localized pressure "
                      << (method == ResearchMethod::ParticlePressure ? "particle" : "pore")
                      << " phase "
                      << (pressurePhase == PressurePhase::Both ? "both" :
                          pressurePhase == PressurePhase::AfterPolish ? "fp64" : "fp32") << std::endl;
            if (particle < 0) throw std::runtime_error("Masked pressure needs an NP field");
            accessibility.resize(box.M);
            pressureScratch.resize(box.M);
            if (std::getenv("SCFT_MATILDA_PRESSURE_DEVICE_MEAN")) {
                pressureSums.resize(2);
                auto* dst = thrust::raw_pointer_cast(pressureSums.data());
                const auto* scratch = thrust::raw_pointer_cast(pressureScratch.data());
                const auto* weight = thrust::raw_pointer_cast(accessibility.data());
                const auto weighted = thrust::make_transform_iterator(thrust::make_counting_iterator(0),
                                                                       WeightedPressureAt{scratch, weight});
                size_t directBytes = 0, weightedBytes = 0;
                checkMixCuda(cub::DeviceReduce::Sum(nullptr, directBytes, scratch, dst, box.M));
                checkMixCuda(cub::DeviceReduce::Sum(nullptr, weightedBytes, weighted, dst + 1, box.M));
                pressureReduceBytes = std::max(directBytes, weightedBytes);
                pressureReduceScratch.resize(pressureReduceBytes);
                std::cout << "Masked pressure device reduction scratch bytes " << pressureReduceBytes << std::endl;
            }
            const auto* mask = thrust::raw_pointer_cast(box.Species[particle].d_density.data());
            auto* weights = thrust::raw_pointer_cast(accessibility.data());
            const double scale = 1.0 / (box.C * box.Nr);
            if (method == ResearchMethod::ParticlePressure) {
                pressureParticleWeight<<<blocks(), mixThreads>>>(mask, scale, weights, box.M);
            } else {
                pressureAccessibility<<<blocks(), mixThreads>>>(mask, scale, weights, box.M);
            }
            const double inverseSites = 1.0 / box.M;
            offsetPressureSymbol<<<blocks(), mixThreads>>>(
                thrust::raw_pointer_cast(pressureWeights.data()), inverseSites, box.M);
        }
        if (method == ResearchMethod::Regional) {
            const char* path = std::getenv("SCFT_MATILDA_REGIONAL_WALL");
            if (!path || !orderedGram) throw std::runtime_error("Regional fitting needs a registered wall and ordered Gram");
            std::ifstream stream(path, std::ios::binary);
            thrust::host_vector<double> weights(box.M);
            if (!stream.read(reinterpret_cast<char*>(weights.data()), box.M * sizeof(double)) ||
                stream.peek() != std::ifstream::traits_type::eof()) {
                throw std::runtime_error("Regional wall field has incorrect size");
            }
            for (auto& weight : weights) {
                if (!std::isfinite(weight)) throw std::runtime_error("Nonfinite wall distance");
                const double t = std::clamp((weight - 0.4) / 2.0, 0.0, 1.0);
                weight = 1 - t * t * (3 - 2 * t);
                nearWeight += weight;
            }
            nearWall = weights;
            pressureScratch.resize(box.M);
        }
        if (method != ResearchMethod::Direct && std::getenv("SCFT_MATILDA_RESIDUAL_TRACE")) {
            researchTrace = openOutput(Path(std::getenv("SCFT_RUN_DIR")) / "method-events.csv");
            researchTrace << "update,seconds,event,attempted,accepted,extra_evals,detail\n";
        }
        const char* requestedTrace = std::getenv("SCFT_MATILDA_MIX_TRACE");
        if (requestedTrace && std::string_view(requestedTrace) == "1") {
            trialTrace = openOutput(Path(std::getenv("SCFT_RUN_DIR")) / "mix-trial.csv");
            trialTrace << "updates,evals,fp64,eligible,fit_attempted,fit_accepted,raw_rejected,"
                          "scheduled_reset,rank_reset,lambda,next_lambda,prediction,actual,"
                          "raw_norm,fitted_norm,coefficient_s,fit_norm_s,subspace_accepted\n";
        }
        if (ridgeEnabled && verifyCache) {
            fitOracle = openOutput(Path(std::getenv("SCFT_RUN_DIR")) / "ridge-oracle.log");
        }
        resetFromCurrentState();
    }

    static const char* pressureCap(ResearchMethod choice) {
        const char* native = std::getenv("SCFT_MATILDA_MIX_PRESSURE_CAP");
        if (localizedPressure(choice)) return "1.5";
        if (choice == ResearchMethod::OtherPressure) return native ? nullptr : "1.5";
        return native;
    }

    void researchEvent(int update, const char* event, bool accepted, int extra, const std::string& detail) {
        ++researchAttempts;
        researchAccepted += accepted;
        researchExtraEvals += extra;
        if (researchTrace.is_open()) {
            researchTrace << update << ',' << secondsSince(processStart) << ',' << event << ",1,"
                          << accepted << ',' << extra << ',' << detail << '\n' << std::flush;
        }
    }

    void resetFromCurrentState() {
        bbReady = false;
        head = 0;
        retained = 1;
        cachedWindow.history = 0;
        capture(0);
        norm = rawNorm(0);
        if (!std::isfinite(norm)) throw std::runtime_error("Nonfinite residual at mixing restart");
        preconditionAcceptedPressure(0);
        generations[0] = ++generation;
        if (ridgeEnabled) {
            agreement = {};
            const double fitted = pressureFilterActive() ? residualNorm(0) : norm;
            agreement.currentSquare = fitted * fitted;
        }
    }

    MixFields fields() const {
        return {{thrust::raw_pointer_cast(pressure.d_wpl.data()),
                 thrust::raw_pointer_cast(flory.d_wpl.data()),
                 thrust::raw_pointer_cast(flory.d_wmi.data())},
                {thrust::raw_pointer_cast(pressure.d_dHdw.data()),
                 thrust::raw_pointer_cast(flory.d_dHdwpl.data()),
                 thrust::raw_pointer_cast(flory.d_dHdwmi.data())},
                {pressure.delt, flory.deltPlus, flory.deltMinus}};
    }

    int blocks() const { return (box.M + mixThreads - 1) / mixThreads; }

    bool pressureFilterActive() const {
        if (pressureWeights.empty()) return false;
        if (pressurePhase == PressurePhase::Both) return true;
        return observedBondsInDouble(box) == (pressurePhase == PressurePhase::AfterPolish);
    }

    void preconditionAcceptedPressure(int slot) {
        auto* values = thrust::raw_pointer_cast(r.data()) + size_t(slot) * channels * box.M;
        filterPressure(values);
        if (channels == 2) {
            addFloryPlusToPressure<<<blocks(), mixThreads>>>(
                values, thrust::raw_pointer_cast(rawResidual.data()) + box.M, box.M);
        }
    }

    void filterPressure(Complex* values) {
        if (!pressureFilterActive()) return;
        ScftProfileRange range("pressure filter");
        ++pressureFilterExecutions;
        // The current residual is raw through the growth test. Only accepted
        // states enter the preconditioned fit and update.
        if (localizedPressure(method)) {
            auto* scratch = thrust::raw_pointer_cast(pressureScratch.data());
            const auto* weight = thrust::raw_pointer_cast(accessibility.data());
            auto* sums = pressureSums.empty() ? nullptr : thrust::raw_pointer_cast(pressureSums.data());
            auto* workspace = thrust::raw_pointer_cast(pressureReduceScratch.data());
            const double sites = box.M;
            if (sums) {
                checkMixCuda(cub::DeviceReduce::Sum(workspace, pressureReduceBytes, values, sums, box.M));
                pressureDeviceWindow<<<blocks(), mixThreads>>>(scratch, values, weight, sums, box.M);
            } else {
                const auto first = thrust::device_pointer_cast(values);
                const Complex mean = thrust::reduce(thrust::device, first, first + box.M, Complex{}) / sites;
                pressureWindow<<<blocks(), mixThreads>>>(scratch, values, weight, mean, box.M);
            }
            box.cufftTransformDouble(scratch, scratch, 1, false);
            multiplyPressure<<<blocks(), mixThreads>>>(scratch, thrust::raw_pointer_cast(pressureWeights.data()), box.M);
            box.cufftTransformDouble(scratch, scratch, -1, false);
            if (sums) {
                const auto weighted = thrust::make_transform_iterator(thrust::make_counting_iterator(0),
                                                                       WeightedPressureAt{scratch, weight});
                checkMixCuda(cub::DeviceReduce::Sum(workspace, pressureReduceBytes, weighted, sums + 1, box.M));
                applyDevicePressureCorrection<<<blocks(), mixThreads>>>(values, scratch, weight, sums + 1, box.M);
            } else {
                pressureWindow<<<blocks(), mixThreads>>>(scratch, scratch, weight, Complex{}, box.M);
                const auto delta = pressureScratch.begin();
                const Complex center = thrust::reduce(thrust::device, delta, delta + box.M, Complex{}) / sites;
                applyPressureCorrection<<<blocks(), mixThreads>>>(values, scratch, center, box.M);
            }
            return;
        }
        if (sparsePressure) {
            sparsePressure->apply(values);
            return;
        }
        box.cufftTransformDouble(values, values, 1, false);
        multiplyPressure<<<blocks(), mixThreads>>>(
            values, thrust::raw_pointer_cast(pressureWeights.data()), box.M);
        box.cufftTransformDouble(values, values, -1, false);
    }

    void capture(int slot) {
        ScftProfileRange range("force and history capture");
        pressure.computeForce();
        flory.computeForce();
        const size_t offset = size_t(slot) * channels * box.M;
        auto* state = thrust::raw_pointer_cast(x.data() + offset);
        auto* residual = thrust::raw_pointer_cast(r.data() + offset);
        if (channels == 2) {
            captureReducedState<<<blocks(), mixThreads>>>(fields(), box.M, state, residual,
                                                         thrust::raw_pointer_cast(rawResidual.data()));
        } else {
            captureMixState<<<blocks(), mixThreads>>>(fields(), box.M, state, residual);
            if (!forceShift.empty())
                shiftMixResidual<<<blocks(), mixThreads>>>(
                    fields(), residual, thrust::raw_pointer_cast(forceShift.data()), box.M);
        }
    }

    int gramEntryCount(int differences) const {
        if (orderedGram && differences > 0) {
            return differences * (differences + 1) / 2 + differences;
        }
        return (differences + 1) * (differences + 1);
    }

    template<GramLayout layout>
    void gramWithLayout(MixWindow window, double* result) {
        const int elements = layout == GramLayout::Extend ? 2 * window.history : gramEntryCount(window.history);
        std::array<double, (maxMixHistory + 1) * (maxMixHistory + 1) * mixPartials> host{};
        auto* scratch = thrust::raw_pointer_cast(partials.data());
        const auto* residual = thrust::raw_pointer_cast(r.data());
        if (channels == 2) {
            mixGram<layout, 2><<<dim3(elements, mixPartials), mixThreads>>>(residual, box.M, window, scratch);
        } else {
            mixGram<layout><<<dim3(elements, mixPartials), mixThreads>>>(residual, box.M, window, scratch);
        }
        checkMixCuda(cudaMemcpy(host.data(), scratch, elements * mixPartials * sizeof(double), cudaMemcpyDeviceToHost));
        for (int element = 0; element < elements; ++element) {
            // Retain the published operand order and host reduction for every consumed entry.
            const auto [row, column] = mixGramEntry<layout>(element, window.history);
            double& value = result[row * (window.history + 1) + column];
            value = 0.0;
            for (int i = 0; i < mixPartials; ++i) value += host[element * mixPartials + i];
        }
    }

    void gram(MixWindow window, double* result) {
        if (orderedGram) gramWithLayout<GramLayout::Ordered>(window, result);
        else gramWithLayout<GramLayout::Square>(window, result);
    }

    void selectedGram(MixWindow window, GramMatrix& result) {
        const int n = window.history, stride = n + 1;
        std::array<int, maxMixHistory> previous{};
        previous.fill(-1);
        if (cadenceGram) {
            for (int col = 0; col < n; ++col) {
                for (int old = 0; old < cachedWindow.history; ++old) {
                    if (generations[window.slot[col]] == cachedGenerations[old] &&
                        generations[window.slot[col + 1]] == cachedGenerations[old + 1]) {
                        previous[col] = old;
                        break;
                    }
                }
            }
        }
        GramTiles tiles{};
        int count = 0;
        const auto add = [&](int row, int col) {
            ++computedGramEntries;
            if (tiledGram && count && tiles.values[count - 1].row == row &&
                tiles.values[count - 1].second < 0) {
                tiles.values[count - 1].second = col;
            } else {
                tiles.values[count++] = {row, col, -1};
            }
        };
        for (int row = 0; row < n; ++row) {
            for (int col = 0; col <= row; ++col) {
                if (previous[row] >= 0 && previous[col] >= 0) {
                    result[row * stride + col] = cachedMatrix[
                        previous[row] * (cachedWindow.history + 1) + previous[col]];
                    ++reusedGramEntries;
                } else {
                    add(row, col);
                }
            }
            add(row, n);
        }
        auto* scratch = thrust::raw_pointer_cast(partials.data());
        tiledMixGram<<<dim3(count, mixPartials), mixThreads>>>(
            thrust::raw_pointer_cast(r.data()), box.M, window, tiles, scratch);
        std::array<double, 2 * maxOrderedGramEntries * mixPartials> host{};
        checkMixCuda(cudaMemcpy(host.data(), scratch, 2 * count * mixPartials * sizeof(double),
                                cudaMemcpyDeviceToHost));
        for (int i = 0; i < count; ++i) {
            const auto [row, first, second] = tiles.values[i];
            for (int j = 0; j < mixPartials; ++j) {
                result[row * stride + first] += host[(2 * i) * mixPartials + j];
                if (second >= 0) result[row * stride + second] += host[(2 * i + 1) * mixPartials + j];
            }
        }
        if (cadenceGram) {
            cachedWindow = window;
            cachedMatrix = result;
            for (int col = 0; col <= n; ++col) cachedGenerations[col] = generations[window.slot[col]];
        }
    }

    void coefficientGram(MixWindow window, GramMatrix& result) {
        ScftProfileRange range("Anderson Gram and host transfer");
        const int n = window.history;
        if (cadenceGram || tiledGram) {
            selectedGram(window, result);
        } else if (!cacheGram) {
            gram(window, result.data());
            return;
        } else {
            const int offset = cachedWindow.history - n + 1;
            // Each coefficient fit is followed by one accepted state. A matching
            // suffix contains unchanged residual differences, even through wrap.
            if (n == 1 || (cachedWindow.history > 0 && offset >= 0 &&
                           std::equal(window.slot, window.slot + n, cachedWindow.slot + offset))) {
                const int oldWidth = cachedWindow.history + 1;
                for (int row = 0; row < n - 1; ++row) {
                    for (int column = 0; column <= row; ++column) {
                        result[row * (n + 1) + column] =
                            cachedMatrix[(offset + row) * oldWidth + offset + column];
                    }
                }
                reusedGramEntries += n * (n - 1) / 2;
                gramWithLayout<GramLayout::Extend>(window, result.data());
            } else {
                gram(window, result.data());
            }
            cachedWindow = window;
            cachedMatrix = result;
        }
        if (verifyCache) {
            GramMatrix full{};
            gram(window, full.data());
            for (int row = 0; row < n; ++row) {
                for (int column = 0; column <= row; ++column) {
                    if (result[row * (n + 1) + column] != full[row * (n + 1) + column]) {
                        throw std::runtime_error("Anderson cached Gram differs from full rebuild");
                    }
                }
                if (result[row * (n + 1) + n] != full[row * (n + 1) + n]) {
                    throw std::runtime_error("Anderson cached right-hand side differs from full rebuild");
                }
            }
        }
    }

    double residualNorm(int slot, const Complex* values = nullptr) {
        ScftProfileRange range("Anderson norm");
        double square = 0.0;
        const bool scratchState = values != nullptr;
        if (!values) values = thrust::raw_pointer_cast(r.data());
        const MixWindow window{0, {slot}, {}};
        if (parallelNorm) {
            std::array<double, parallelNormPartials> host{};
            auto* scratch = thrust::raw_pointer_cast(partials.data());
            if (channels == 2 && !scratchState) {
                mixGram<GramLayout::Ordered, 2><<<dim3(1, parallelNormPartials), mixThreads>>>(
                    values, box.M, window, scratch);
            } else {
                mixGram<GramLayout::Ordered><<<dim3(1, parallelNormPartials), mixThreads>>>(
                    values, box.M, window, scratch);
            }
            checkMixCuda(cudaMemcpy(host.data(), scratch, sizeof(host), cudaMemcpyDeviceToHost));
            for (double part : host) square += part;
        } else if (!scratchState) {
            gram(window, &square);
        } else {
            std::array<double, mixPartials> host{};
            auto* scratch = thrust::raw_pointer_cast(partials.data());
            mixGram<GramLayout::Ordered><<<dim3(1, mixPartials), mixThreads>>>(values, box.M, window, scratch);
            checkMixCuda(cudaMemcpy(host.data(), scratch, sizeof(host), cudaMemcpyDeviceToHost));
            for (double part : host) square += part;
        }
        return std::sqrt(square);
    }

    double rawNorm(int slot) {
        if (channels == 2) return residualNorm(0, thrust::raw_pointer_cast(rawResidual.data()));
        return residualNorm(slot);
    }

    bool solveCoefficients(MixWindow& window, const GramMatrix& gramMatrix, bool native) {
        ScftProfileRange range("Anderson solve");
        const int n = window.history;
        const int width = n + 1;
        double lower[maxMixHistory][maxMixHistory]{};
        double scale = 0.0;
        for (int i = 0; i < n; ++i) scale = std::max(scale, gramMatrix[i * width + i]);
        if (!std::isfinite(scale) || scale == 0) return false;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                double value = gramMatrix[i * width + j];
                for (int k = 0; k < j; ++k) value -= lower[i][k] * lower[j][k];
                if (i == j) {
                    if (ridgeEnabled) value += agreement.lambda * scale;
                    if (!(value > scale * 1e-12)) return false;
                    lower[i][j] = std::sqrt(value);
                } else {
                    lower[i][j] = value / lower[j][j];
                }
            }
            double value = gramMatrix[i * width + n];
            for (int j = 0; j < i; ++j) value -= lower[i][j] * window.gamma[j];
            window.gamma[i] = value / lower[i][i];
        }
        double magnitude = 0.0;
        for (int i = n - 1; i >= 0; --i) {
            double value = window.gamma[i];
            for (int j = i + 1; j < n; ++j) value -= lower[j][i] * window.gamma[j];
            window.gamma[i] = value / lower[i][i];
            magnitude += std::abs(window.gamma[i]);
        }
        if (!std::isfinite(magnitude)) return false;
        if (magnitude > 60.0) {
            const double scale = 60.0 / magnitude;
            for (int i = 0; i < n; ++i) window.gamma[i] *= scale;
            if (native) ++clippedSteps;
        }
        if (ridgeEnabled) {
            agreement.prediction = 0.0;
            for (int i = 0; i < n; ++i) {
                agreement.prediction += 2 * gramMatrix[i * width + n] * window.gamma[i];
                for (int j = 0; j <= i; ++j) {
                    agreement.prediction -= (i == j ? 1.0 : 2.0) *
                        gramMatrix[i * width + j] * window.gamma[i] * window.gamma[j];
                }
            }
            if (fitOracle.is_open()) {
                fitOracle << n << ' ' << agreement.lambda << ' ' << agreement.currentSquare << ' '
                          << agreement.prediction;
                for (int i = 0; i < n; ++i) {
                    for (int j = 0; j <= i; ++j) fitOracle << ' ' << gramMatrix[i * width + j];
                    fitOracle << ' ' << gramMatrix[i * width + n] << ' ' << window.gamma[i];
                }
                fitOracle << '\n';
            }
        }
        return true;
    }

    bool coefficients(MixWindow& window) {
        GramMatrix matrix{};
        coefficientGram(window, matrix);
        return solveCoefficients(window, matrix, true);
    }

    bool regionalCoefficients(MixWindow& window, bool near) {
        const double totalWeight = near ? nearWeight : box.M - nearWeight;
        if (totalWeight <= 1e-10 * box.M) return false;
        const int n = window.history, elements = gramEntryCount(n);
        auto* parts = thrust::raw_pointer_cast(partials.data());
        regionalGram<<<dim3(elements, mixPartials), mixThreads>>>(
            thrust::raw_pointer_cast(r.data()), box.M, window,
            thrust::raw_pointer_cast(nearWall.data()), near, totalWeight, parts);
        std::array<double, (maxMixHistory + 1) * (maxMixHistory + 1) * mixPartials> host{};
        checkMixCuda(cudaMemcpy(host.data(), parts, elements * mixPartials * sizeof(double), cudaMemcpyDeviceToHost));
        GramMatrix matrix{};
        for (int j = 0; j < elements; ++j) {
            const auto [row, col] = mixGramEntry<GramLayout::Ordered>(j, n);
            for (int i = 0; i < mixPartials; ++i) matrix[row * (n + 1) + col] += host[j * mixPartials + i];
        }
        return solveCoefficients(window, matrix, false);
    }

    bool evaluateRegional(MixWindow global) {
        if (method != ResearchMethod::Regional || !global.history) return false;
        auto near = global, far = global;
        const bool nearFit = regionalCoefficients(near, true), farFit = regionalCoefficients(far, false);
        if (!nearFit) near = global;
        if (!farFit) far = global;
        double delta = 0;
        for (int i = 0; i < global.history; ++i) {
            delta += std::abs(near.gamma[i] - global.gamma[i]) + std::abs(far.gamma[i] - global.gamma[i]);
        }
        if (researchTrace.is_open()) {
            std::ostringstream detail;
            detail << "near=" << nearFit << " far=" << farFit << " near_weight=" << nearWeight
                   << " coefficient_l1_delta=" << delta;
            regionalDetail = detail.str();
        }
        if (delta == 0) return false;
        applyRegionalMix<<<blocks(), mixThreads>>>(fields(), box.M, thrust::raw_pointer_cast(x.data()),
            thrust::raw_pointer_cast(r.data()), global, near, far,
            thrust::raw_pointer_cast(nearWall.data()), thrust::raw_pointer_cast(pressureScratch.data()));
        const auto mean = thrust::reduce(thrust::device, pressureScratch.begin(), pressureScratch.end(), Complex{}) /
            static_cast<double>(box.M);
        centerRegionalPressure<<<blocks(), mixThreads>>>(fields().field[0], box.M, mean);
        return true;
    }

    double spectralGain(int slots) const {
        const int width = 3 * box.M;
        const size_t current = size_t(head) * width;
        const size_t prior = size_t((head + slots - 1) % slots) * width;
        const auto first = thrust::make_counting_iterator(0);
        const auto products = thrust::transform_reduce(thrust::device, first, first + width,
            SecantAt{thrust::raw_pointer_cast(x.data() + current), thrust::raw_pointer_cast(x.data() + prior),
                     thrust::raw_pointer_cast(r.data() + current), thrust::raw_pointer_cast(r.data() + prior),
                     box.M}, SecantProducts{}, AddSecant{});
        if (!std::isfinite(products.ss + products.yy + products.sy) ||
            products.ss <= 0 || products.yy <= 0 ||
            products.sy <= 1e-10 * std::sqrt(products.ss) * std::sqrt(products.yy)) return 1.0;
        return std::clamp(products.ss / products.sy, 0.5, 2.0);
    }

    void evaluate(MixWindow window, int next, double gain = 1.0) {
        ScftProfileRange range("mix candidate and density");
        if (channels == 2) {
            applyMix<2><<<blocks(), mixThreads>>>(fields(), box.M,
                thrust::raw_pointer_cast(x.data()), thrust::raw_pointer_cast(r.data()), window);
        } else if (gain == 1.0) {
            regionalApplied = evaluateRegional(window);
            if (!regionalApplied) applyMix<><<<blocks(), mixThreads>>>(fields(), box.M,
                thrust::raw_pointer_cast(x.data()), thrust::raw_pointer_cast(r.data()), window);
        } else {
            const size_t offset = size_t(window.slot[0]) * 3 * box.M;
            applyScaledPlain<<<blocks(), mixThreads>>>(fields(), box.M,
                thrust::raw_pointer_cast(x.data() + offset), thrust::raw_pointer_cast(r.data() + offset), gain);
        }
        if (coordinates == FieldCoordinates::Projected) {
            const auto* fixed = particleSpecies < 0 ? nullptr :
                thrust::raw_pointer_cast(box.Species[particleSpecies].d_density.data());
            projectBinaryFields<<<blocks(), mixThreads>>>(fields(), fixed, 1.0 / (box.C * box.Nr),
                                                        flory.chiN, box.M);
        }
        box.rebuildRaceDensities(true);
        capture(next);
    }

    MixStepOutcome advance(int step, MixIntervention* intervention) {
        const int slots = history + 1;
        const MixWindow damped{0, {head}, {}};
        auto window = damped;
        const bool scheduledReset = trial == MixTrial::Reset && step >= 79 && (step - 79) % 160 == 0;
        if (scheduledReset) {
            retained = 1;
            cachedWindow.history = 0;
            ++explicitResets;
        }
        const bool eligible = step >= 8 && retained > 1;
        const bool fitPhase = step >= 8 && (step - 8) % cadence == 0;
        const bool fit = eligible && fitPhase;
        bool rankReset = false;
        double coefficientSeconds = 0.0, normSeconds = 0.0;
        const double lambda = agreement.lambda;
        if (fit) {
            ++fitAttempts;
            window.history = retained - 1;
            for (int i = 0; i < retained; ++i) {
                window.slot[i] = (head + slots - window.history + i) % slots;
            }
            const auto begin = trialTrace.is_open() ? Clock::now() : Clock::time_point{};
            if (!coefficients(window)) {
                window = damped;
                retained = 1;
                cachedWindow.history = 0;
                ++rankRestarts;
                rankReset = true;
            }
            if (trialTrace.is_open()) coefficientSeconds = secondsSince(begin);
        } else if (eligible) {
            ++skippedFits;
            // The legacy cache expects consecutive fits. The generation cache checks each difference.
            if (!cadenceGram) cachedWindow.history = 0;
        }
        const int next = (head + 1) % slots;
        const bool corrected = intervention && intervention->attempt(*this, window, step + 1, next);
        const bool spectral = method == ResearchMethod::BB1 && bbReady && eligible && !fitPhase;
        const double gain = spectral ? spectralGain(slots) : 1.0;
        if (!corrected) evaluate(window, next, gain);
        double nextNorm = rawNorm(next);
        const bool rejected = !corrected && (window.history || gain != 1.0) &&
            (!std::isfinite(nextNorm) || nextNorm > 1.35 * norm);
        if (spectral) {
            researchEvent(step + 1, "bb1", !rejected && gain != 1.0, rejected,
                          "alpha=" + std::to_string(gain));
        }
        if (method == ResearchMethod::Regional && fit) {
            researchEvent(step + 1, "regional", regionalApplied && !rejected, rejected,
                          rankReset ? "global_rank_reset" : regionalDetail);
        }
        bbReady = !rankReset && !rejected && !corrected;
        if (corrected) {
            ++corrections;
            cachedWindow.history = 0;
        } else if (rejected) {
#ifdef SCFT_HSML_CORPUS
            if (hsmlRejected && std::isfinite(nextNorm)) hsmlRejected(step + 1);
#endif
            ++rejections;
            retained = 1;
            cachedWindow.history = 0;
            evaluate(damped, next);
            nextNorm = rawNorm(next);
        } else if (window.history) {
            ++mixedSteps;
        }
        if (!std::isfinite(nextNorm)) throw std::runtime_error("Nonfinite damped mixing residual");
        preconditionAcceptedPressure(next);
        generations[next] = ++generation;
        if (localizedPressure(method) || method == ResearchMethod::OtherPressure) {
            const char* applied = "identity";
            if (pressureFilterActive()) {
                applied = method == ResearchMethod::MaskedPressure ? "masked" :
                          method == ResearchMethod::ParticlePressure ? "particle" : "uniform";
            }
            researchEvent(step + 1, "pressure", pressureFilterActive(), 0, applied);
        }
        if (ridgeEnabled) {
            const auto begin = Clock::now();
            const double fitted = pressureFilterActive() ? residualNorm(next) : nextNorm;
            normSeconds = secondsSince(begin);
            const double nextSquare = fitted * fitted;
            if (window.history) {
                if (trial == MixTrial::RidgeAdaptive) agreement.update(nextSquare, rejected);
                else agreement.actual = agreement.currentSquare - nextSquare;
            }
            agreement.currentSquare = nextSquare;
        }
        if (trialTrace.is_open()) {
            trialTrace << step + 1 << ',' << box.densityEvaluations << ',' << observedBondsInDouble(box) << ','
                       << eligible << ',' << fit << ',' << (window.history && !rejected && !corrected) << ',' << rejected << ','
                       << scheduledReset << ',' << rankReset << ',';
            if (ridgeEnabled) {
                trialTrace << lambda << ',' << agreement.lambda << ',';
                if (window.history) {
                    trialTrace << agreement.prediction << ',';
                    if (!rejected) trialTrace << agreement.actual;
                } else {
                    trialTrace << ',';
                }
            } else {
                trialTrace << ",,,";
            }
            trialTrace << ',' << nextNorm << ',';
            if (ridgeEnabled) trialTrace << std::sqrt(agreement.currentSquare);
            else if (std::getenv("SCFT_MATILDA_RESIDUAL_TRACE")) {
                trialTrace << (pressureFilterActive() ? residualNorm(next) : nextNorm);
            }
            trialTrace << ',' << coefficientSeconds << ',' << normSeconds << ',' << corrected << '\n' << std::flush;
        }
        norm = nextNorm;
        if (intervention) intervention->committed(*this, next, corrected);
        if (history && retained == slots) ++evictions;
        retained = corrected ? 1 : std::min(slots, retained + 1);
        head = next;
#ifdef SCFT_HSML_INFERENCE
        // The proposal block owes a native partition before calling writeData.
        if (!box.learnedDensity && step % box.logFreq == 0) box.writeData(step);
#else
        if (step % box.logFreq == 0) box.writeData(step);
#endif
        return {fitPhase, eligible, fit, window.history && !rejected && !corrected, rejected,
                rankReset, scheduledReset};
    }
};

int andersonDepth(std::string_view mode) {
    if (mode == "damped") return 0;
    int history = 0;
    const auto result = std::from_chars(mode.data(), mode.data() + mode.size(), history);
    if (result.ec != std::errc{} || result.ptr != mode.data() + mode.size() ||
        history < 1 || history > maxMixHistory) return -1;
    return history;
}

std::unique_ptr<AndersonMixer> createAnderson(FTS_Box& box, const BinaryModel& model) {
    const auto trial = requestedTrial();
    const char* value = std::getenv("SCFT_MATILDA_ANDERSON");
    if (!value || !model.canonical || box.densityFieldFreq != 0 || box.chemFieldFreq != 0) return nullptr;
    const int history = andersonDepth(value);
    if (history < 0) return nullptr;
    PotentialIncompress* pressure = nullptr;
    PotentialFlory* flory = nullptr;
    for (auto* potential : box.Potentials) {
        if (potential->zeroMean) return nullptr;
        if (auto* candidate = dynamic_cast<PotentialIncompress*>(potential)) pressure = candidate;
        if (auto* candidate = dynamic_cast<PotentialFlory*>(potential)) flory = candidate;
    }
    if (!pressure || !flory) return nullptr;
    // The mixer evaluates forces directly. EMPC recreates these snapshots by
    // assignment if a later run selects the predictor/corrector iterator.
    for (auto* snapshot : {&pressure->d_wplo, &pressure->d_dHdwplo,
                           &flory->d_wplo, &flory->d_wmio, &flory->d_dHdwplo, &flory->d_dHdwmio}) {
        DeviceField{}.swap(*snapshot);
    }
    std::cout << "Single-evaluation controller, Anderson history " << history << '\n';
    const char* backend = std::getenv("SCFT_MATILDA_MIX_GRAM");
    const bool orderedGram = backend && std::string_view(backend) == "ordered";
    const char* reuse = std::getenv("SCFT_MATILDA_MIX_CACHE");
    const bool cacheGram = reuse && std::string_view(reuse) == "1";
    const char* normMode = std::getenv("SCFT_MATILDA_MIX_NORM");
    const bool parallelNorm = normMode && std::string_view(normMode) == "parallel";
    if (cacheGram && !orderedGram) throw std::runtime_error("Incremental Gram requires the ordered backend");
    std::cout << "Anderson Gram backend " << (orderedGram ? "ordered" : "original") << std::endl;
    if (cacheGram) std::cout << "Anderson Gram cache enabled\n";
    if (parallelNorm) std::cout << "Anderson norm uses 96 partials\n";
    const char* experiment = std::getenv("SCFT_MATILDA_MIX_TRIAL");
    std::cout << "Anderson experiment " << (experiment ? experiment : "parent") << std::endl;
    const auto method = requestedResearchMethod();
    if (method != ResearchMethod::Direct && trial != MixTrial::Period2) {
        throw std::runtime_error("Research methods require the period-two Anderson controller");
    }
    const char* research = std::getenv("SCFT_MATILDA_RESEARCH_METHOD");
    std::cout << "SCFT research method " << (research ? research : "direct") << std::endl;
    return std::make_unique<AndersonMixer>(box, *pressure, *flory, history, orderedGram, cacheGram,
                                           parallelNorm, trial, method, model.np, fieldCoordinates());
}
