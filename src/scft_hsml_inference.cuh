// Imported only by the optional research build.
struct HsmlForceError {
    double pressure = 0.0;
    double exchange = 0.0;

    __host__ __device__ HsmlForceError operator+(const HsmlForceError& other) const {
        return {pressure + other.pressure, exchange + other.exchange};
    }
};

struct HsmlDifference {
    const Complex *observedA, *observedB, *predictedA, *predictedB;
    double inverseDensity;

    __host__ __device__ HsmlForceError operator()(int i) const {
        const Complex a = (predictedA[i] - observedA[i]) * inverseDensity;
        const Complex b = (predictedB[i] - observedB[i]) * inverseDensity;
        const Complex pressure = a + b, exchange = b - a;
        return {pressure.real() * pressure.real() + pressure.imag() * pressure.imag(),
                exchange.real() * exchange.real() + exchange.imag() * exchange.imag()};
    }
};

class HsmlInference {
    FTS_Box& box;
    const BinaryModel& physics;
    Path output;
    LinearMolec *aChain = nullptr, *bChain = nullptr;
    void* library = nullptr;
    void* model = nullptr;
    decltype(&hsml_predict_density) predict = nullptr;
    decltype(&hsml_close_model) close = nullptr;
    std::ofstream trace;
    std::array<DeviceField, 3> anchor;
    DeviceField predictionA, predictionB;
    double tolerance = 0.0;
    int update = 0;
    int lastShadow = -1;
    int blockStart = 0;
    int blockEnd = 0;
    int lastAttempted = 0;
    int earlyUpdates = 0;
    int lateCadence = 0;
    int learnedPerBlock = 0;
    bool shadowMode = false;
    bool fault = false;
    bool inject = false;
    bool saveAudits = false;
    bool logOnAudit = false;

    template<class Function>
    Function symbol(const char* name) {
        auto* address = dlsym(library, name);
        if (!address) throw std::runtime_error(std::string("Missing HSML plugin symbol ") + name);
        return reinterpret_cast<Function>(address);
    }

    bool topology() {
        if (!physics.canonical || physics.np < 0 || box.fieldAssembly != 3 ||
            box.Nx.size() != 3 || box.Nr != 40 || std::abs(physics.chi - 3.9) > 1e-6 ||
            box.Molecs.size() != 3 || std::any_of(box.Nx.begin(), box.Nx.end(), [](int edge) {
                return edge < 32 || edge > 256 || edge % 4;
            })) return false;
        int particles = 0;
        for (auto* molecule : box.Molecs) {
            if (dynamic_cast<ParticleMolec*>(molecule)) {
                ++particles;
                continue;
            }
            auto* chain = dynamic_cast<LinearMolec*>(molecule);
            if (!chain || chain->numBlocks != 1 || chain->Ntot != 40 || chain->doSmear ||
                chain->activity > 0 || chain->d_density.size() != size_t(box.M)) return false;
            if (chain->intSpecies[0] == physics.a && !aChain) aChain = chain;
            else if (chain->intSpecies[0] == physics.b && !bChain) bChain = chain;
            else return false;
        }
        return particles == 1 && aChain && bChain;
    }

    void release() {
        box.learnedDensity = nullptr;
        if (model && close) close(model);
        model = nullptr;
        if (library) dlclose(library);
        library = nullptr;
        DeviceField{}.swap(predictionA);
        DeviceField{}.swap(predictionB);
        for (auto& field : anchor) DeviceField{}.swap(field);
    }

    bool evaluate(bool replace) {
        auto& a = box.Species[physics.a];
        auto& b = box.Species[physics.b];
        const auto& particle = box.Species[physics.np];
        const double accessible = box.Vfree / box.V;
        HsmlDensityCall inputs{
            deviceData(a.d_w), deviceData(b.d_w), deviceData(particle.d_density),
            thrust::raw_pointer_cast(predictionA.data()), thrust::raw_pointer_cast(predictionB.data()),
            box.Nx[2], box.Nx[1], box.Nx[0], box.C * box.Nr,
            accessible * physics.fractionA, accessible * physics.fractionB};
        std::array<char, 512> error{};
        if ((inject && replace) || predict(model, &inputs, error.data(), error.size())) {
            fault = true;
            std::cerr << "HSML fallback " << (inject && replace ? "injected inference failure" : error.data()) << '\n';
            trace << update << ',' << box.densityEvaluations << ",inference-failed,,,,,,\n" << std::flush;
            return false;
        }
        if (replace) {
            ++learnedPerBlock;
            a.d_density = predictionA;
            b.d_density = predictionB;
            aChain->d_density = predictionA;
            bChain->d_density = predictionB;
            const double missing = std::numeric_limits<double>::quiet_NaN();
            aChain->Q = bChain->Q = Complex(missing, missing);
        }
        trace << update << ',' << box.densityEvaluations << ',' << (replace ? "learned" : "same-field-shadow")
              << ',' << observedBondsInDouble(box) << ',' << inputs.cold_seconds << ',' << inputs.packing_seconds
              << ',' << inputs.inference_seconds << ',' << inputs.scatter_seconds << ",,\n" << std::flush;
        return true;
    }

    HsmlForceError compare() const {
        const auto first = thrust::make_counting_iterator(0);
        const auto& a = box.Species[physics.a];
        const auto& b = box.Species[physics.b];
        const auto errors = thrust::transform_reduce(thrust::device, first, first + box.M,
            HsmlDifference{deviceData(a.d_density), deviceData(b.d_density), deviceData(predictionA),
                           deviceData(predictionB), 1.0 / (box.C * box.Nr)}, HsmlForceError{}, thrust::plus<HsmlForceError>{});
        return {std::sqrt(errors.pressure / box.M), std::sqrt(errors.exchange / box.M)};
    }

    void logAudit(const char* event, const HsmlForceError& error) {
        trace << update << ',' << box.densityEvaluations << ',' << event << ',' << observedBondsInDouble(box)
              << ",,,,," << error.pressure << ',' << error.exchange << '\n' << std::flush;
    }

    void captureAnchor() {
        const auto fields = nativeAuxiliaryFields(box);
        for (size_t i = 0; i < fields.size(); ++i) anchor[i] = *fields[i];
        learnedPerBlock = 0;
    }

public:
    HsmlInference(FTS_Box& state, const BinaryModel& modelPhysics, const Path& output,
                  bool allowed, bool exploratoryLate)
        : box(state), physics(modelPhysics) {
        const char* weights = std::getenv("SCFT_MATILDA_HSML_WEIGHTS");
        if (!weights) return;
        trace = openOutput(output / "hsml-evaluations.csv");
        trace << "update,evaluation,event,fp64,model_load_s,packing_s,inference_s,scatter_s,"
                 "pressure_force_error_over_C,exchange_force_error_over_C\n";
        try {
            if (!allowed || !topology()) throw std::runtime_error("Unsupported research topology or solver mode");
            earlyUpdates = observeInteger("SCFT_MATILDA_HSML_EARLY_UPDATES");
            lateCadence = observeInteger("SCFT_MATILDA_HSML_LATE_CADENCE");
            shadowMode = std::getenv("SCFT_MATILDA_HSML_SHADOW") != nullptr;
            inject = std::getenv("SCFT_MATILDA_HSML_INJECT_FAILURE") != nullptr;
            saveAudits = std::getenv("SCFT_MATILDA_HSML_SAVE_AUDITS") != nullptr;
            if (saveAudits) this->output = output;
            if (lateCadence && (!exploratoryLate || earlyUpdates || (lateCadence != 2 && lateCadence != 8)))
                throw std::runtime_error("Late cadence requires bounded exploratory FP64 work without native stability events");
            if (earlyUpdates != 1 && earlyUpdates != 2 && earlyUpdates != 4 && earlyUpdates != 8 &&
                !(earlyUpdates == 0 && (shadowMode || lateCadence)))
                throw std::runtime_error("Supply a bounded learned block of 1, 2, 4 or 8 updates, or shadow mode");
            if (earlyUpdates || lateCadence) {
                const char* maximum = std::getenv("SCFT_MATILDA_HSML_MAX_FORCE_ERROR");
                char* end = nullptr;
                if (maximum) tolerance = std::strtod(maximum, &end);
                if (!(tolerance > 0.0 && std::isfinite(tolerance) && end && *end == '\0'))
                    throw std::runtime_error("A learned block requires an explicit validated force-error limit");
            }
            const char* path = std::getenv("SCFT_MATILDA_HSML_PLUGIN");
            if (!path) throw std::runtime_error("The optional inference library path is required");
            library = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
            if (!library) throw std::runtime_error(dlerror());
            const auto open = symbol<decltype(&hsml_open_model)>("hsml_open_model");
            predict = symbol<decltype(&hsml_predict_density)>("hsml_predict_density");
            close = symbol<decltype(&hsml_close_model)>("hsml_close_model");
            std::array<char, 512> error{};
            model = open(weights, std::getenv("SCFT_MATILDA_HSML_HALF") != nullptr, error.data(), error.size());
            if (!model) throw std::runtime_error(error.data());
            predictionA.resize(box.M);
            predictionB.resize(box.M);
            if (earlyUpdates || lateCadence) {
                box.tryLearnedDensity = [](void* opaque) { return static_cast<HsmlInference*>(opaque)->evaluate(true); };
            }
        } catch (const std::exception& error) {
            std::cerr << "HSML native fallback: " << error.what() << '\n';
            trace << "0," << box.densityEvaluations << ",setup-fallback,,,,,,,\n" << std::flush;
            release();
            earlyUpdates = 0;
            lateCadence = 0;
        }
    }

    ~HsmlInference() { release(); }

    bool begin(int step) {
        if (!blockStart && !fault && (earlyUpdates ||
            (lateCadence && step > lastAttempted && (step - 1) % checkEvery == 0))) {
            blockStart = step;
            lastAttempted = step;
            blockEnd = step + (lateCadence ? lateCadence : earlyUpdates) - 1;
            captureAnchor();
        }
        if (!blockStart) return false;
        update = step;
        if ((step - 1) % box.logFreq == 0) logOnAudit = true;
        box.learnedDensity = fault ? nullptr : this;
        return true;
    }

    bool inBlock() const { return blockStart != 0; }

    bool finish(int step, int& restartAt) {
        if (!blockStart || (step < blockEnd && !fault)) return false;
        box.learnedDensity = nullptr;
        bool restore = fault || learnedPerBlock == 0;
        if (!restore) {
            box.rebuildRaceDensities(false);
            const auto error = compare();
            restore = !(error.pressure <= tolerance && error.exchange <= tolerance);
            logAudit(restore ? "native-audit-rollback" : "native-audit-passed", error);
            if (saveAudits)
                exportFullForces(box, physics, output / "hsml-audit-states" / ("u" + std::to_string(step)));
        }
        if (restore) {
            const auto fields = nativeAuxiliaryFields(box);
            for (size_t i = 0; i < fields.size(); ++i) *fields[i] = anchor[i];
            box.rebuildRaceDensities(true);
            trace << update << ',' << box.densityEvaluations << ",anchor-restored,,,,,,,\n" << std::flush;
            restartAt = blockStart - 1;
        } else if (logOnAudit) {
            box.writeData(step - 1);
        }
        logOnAudit = false;
        if ((!shadowMode && !lateCadence) || fault) release();
        blockStart = 0;
        earlyUpdates = 0;
        return true;
    }

    void shadow(int step) {
        if (!model || !shadowMode || fault || step == lastShadow) return;
        lastShadow = step;
        update = step;
        if (evaluate(false)) logAudit("same-field-audit", compare());
        else release();
    }
};
