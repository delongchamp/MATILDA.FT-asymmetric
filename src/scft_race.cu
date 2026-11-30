// Copyright (c) 2023 University of Pennsylvania
// Part of MATILDA.FT, released under the GNU Public License version 2 (GPLv2).

#include "scft_race.h"
#include "scft_stability.h"
#include "FTS_Box.h"
#include "fts_moleculeHParticle.h"
#include "fts_molecule_linear.h"
#include "fts_potential_flory.h"
#include "fts_potential_incompress.h"
#include "fts_potentialParticle.h"
#include "fts_species.h"
#include "git-version.h"

#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform_reduce.h>
#include <thrust/reduce.h>
#include <thrust/copy.h>
#include <thrust/iterator/transform_iterator.h>
#include <cub/device/device_reduce.cuh>
#include <cub/block/block_reduce.cuh>

#include <algorithm>
#include <array>
#include "scft_profile.h"
#include <cuda_profiler_api.h>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>
#include <type_traits>
#include <unistd.h>

#ifdef SCFT_HSML_CORPUS
#include <functional>
#endif
#ifdef SCFT_HSML_INFERENCE
#include <dlfcn.h>
#include "scft_hsml_plugin.h"
#endif

void die(const char*);

namespace {
using Complex = thrust::complex<double>;
using DeviceField = thrust::device_vector<Complex>;
using Clock = std::chrono::steady_clock;
using Path = std::filesystem::path;

const auto processStart = Clock::now();
constexpr double maximumClosure = 0.002;
constexpr double maximumExchange = 0.002;
constexpr double maximumDrift = 0.001;
constexpr int checkEvery = 10;

double secondsSince(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

std::ofstream openOutput(const Path& filename) {
    std::ofstream out(filename, std::ios::binary | std::ios::out);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << std::setprecision(17);
    return out;
}

void writeNpyHeader(std::ofstream& out, const FTS_Box& box, bool complexValues) {
    // NumPy's v1 header uses a little-endian length. The Linux CUDA targets use
    // little-endian IEEE doubles. Reversing Nx preserves the x-fastest layout.
    std::string header = "{'descr': '" + std::string(complexValues ? "<c16" : "<f8") +
        "', 'fortran_order': False, 'shape': (";
    for (int i = static_cast<int>(box.Nx.size()) - 1; i >= 0; --i) {
        header += std::to_string(box.Nx[i]) + ", ";
    }
    header += "), }";
    header.resize(header.size() + (63 - (10 + header.size()) % 64), ' ');
    header += '\n';
    const char tag[10] = {'\x93', 'N', 'U', 'M', 'P', 'Y', 1, 0,
        static_cast<char>(header.size() & 255), static_cast<char>(header.size() >> 8)};
    out.write(tag, sizeof(tag));
    out.write(header.data(), header.size());
}

void writeNpy(const Path& filename, const FTS_Box& box,
              const thrust::host_vector<Complex>& field, double scale,
              bool complexValues = false) {
    auto out = openOutput(filename);
    writeNpyHeader(out, box, complexValues);
    std::vector<double> values;
    values.reserve(field.size() * (complexValues ? 2 : 1));
    for (const auto& value : field) {
        values.push_back(value.real() * scale);
        if (complexValues) values.push_back(value.imag() * scale);
    }
    out.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(double));
}

struct BinaryModel {
    int a = -1, b = -1, np = -1;
    double chi = 0.0;
    double deltaParticleChi = 0.0;
    double fractionA = 0.0;
    double fractionB = 0.0;
    bool canonical = false;

    explicit BinaryModel(FTS_Box& box) {
        for (std::size_t i = 0; i < box.Species.size(); ++i) {
            const auto& name = box.Species[i].fts_species;
            if (name == "A") a = i;
            else if (name == "B") b = i;
            else if (name == "NP") np = i;
            else throw std::runtime_error("The race adapter expects A, B and optional NP");
        }
        if (box.returnFTSstyle() != "scft" || a < 0 || b < 0 || box.C <= 0 || box.Nr <= 0) {
            throw std::runtime_error("The race adapter requires a binary SCFT model");
        }
        int floryCount = 0, incompressCount = 0;
        for (auto* potential : box.Potentials) {
            if (const auto* flory = dynamic_cast<const PotentialFlory*>(potential)) {
                const bool ab = flory->typeI == "A" && flory->typeJ == "B";
                const bool ba = flory->typeI == "B" && flory->typeJ == "A";
                if (!ab && !ba) throw std::runtime_error("Expected a single A/B Flory term");
                chi = flory->chiN;
                ++floryCount;
            } else if (const auto* particle = dynamic_cast<const PotentialParticle*>(potential)) {
                if (particle->typeJ != "NP" || (particle->typeI != "A" && particle->typeI != "B")) {
                    throw std::runtime_error("Expected NP affinity for A or B");
                }
                deltaParticleChi += particle->typeI == "A" ? particle->chi : -particle->chi;
            } else if (potential->printStyle() == "Incompress") {
                ++incompressCount;
            } else {
                throw std::runtime_error("Unsupported force in the race adapter");
            }
        }
        if (floryCount != 1 || incompressCount != 1) {
            throw std::runtime_error("Expected one strict pressure and one Flory term");
        }

        bool grand = false;
        for (const auto* molecule : box.Molecs) {
            if (molecule->molec_type == "HParticle") continue;
            const auto* chain = dynamic_cast<const LinearMolec*>(molecule);
            if (chain == nullptr || chain->doSmear) {
                throw std::runtime_error("The race adapter expects unsmeared linear polymers");
            }
            if (chain->activity > 0) {
                grand = true;
                continue;
            }
            if (chain->phi < 0) throw std::runtime_error("Supply a canonical molecular fraction");
            canonical = true;
            for (int block = 0; block < chain->numBlocks; ++block) {
                const double fraction = chain->phi * chain->N[block] / chain->Ntot;
                if (chain->intSpecies[block] == a) fractionA += fraction;
                else if (chain->intSpecies[block] == b) fractionB += fraction;
                else throw std::runtime_error("Expected a polymer block of A or B");
            }
        }
        if (canonical == grand || (canonical && std::abs(fractionA + fractionB - 1.0) > 1e-8)) {
            throw std::runtime_error("Expected one ensemble with a complete polymer composition");
        }
    }
};

bool observedBondsInDouble(const FTS_Box& box) {
    static const bool startsMixed = [] {
        const char* mode = std::getenv("SCFT_MATILDA_FP32_BOND");
        return mode && (std::string_view(mode) == "polish" || std::string_view(mode) == "1");
    }();
    return !startsMixed || box.fullPrecisionBonds;
}

#include "scft_anderson.cuh"

struct Sums {
    double weight = 0.0, pressure = 0.0, exchange = 0.0, driftA = 0.0, driftB = 0.0;
    double a = 0.0, b = 0.0, mask = 0.0, minFraction = 0.0;
    double fieldImag = 0.0, densityImag = 0.0;
    int invalid = 0;
};

struct AddSums {
    __host__ __device__ Sums operator()(const Sums& x, const Sums& y) const {
        return {x.weight + y.weight, x.pressure + y.pressure, x.exchange + y.exchange,
            x.driftA + y.driftA, x.driftB + y.driftB, x.a + y.a, x.b + y.b, x.mask + y.mask,
            fmin(x.minFraction, y.minFraction), fmax(x.fieldImag, y.fieldImag),
            fmax(x.densityImag, y.densityImag), x.invalid | y.invalid};
    }
};

struct ObserveNode {
    const Complex *a, *b, *mask, *wa, *wb, *oldA, *oldB;
    double invDensity, nr, chi, particleCoefficient;

    __host__ __device__ Sums operator()(int i) const {
        const auto x = a[i] * invDensity;
        const auto y = b[i] * invDensity;
        const auto m = mask ? mask[i] * invDensity : Complex(0.0);
        const auto u = wa[i] * nr;
        const auto v = wb[i] * nr;
        const double di = fmax(fmax(fabs(x.imag()), fabs(y.imag())), fabs(m.imag()));
        const double wi = fmax(fabs(u.imag()), fabs(v.imag()));
        if (!(isfinite(x.real()) && isfinite(y.real()) && isfinite(m.real()) &&
              isfinite(u.real()) && isfinite(v.real()) && isfinite(x.imag()) &&
              isfinite(y.imag()) && isfinite(m.imag()) && isfinite(u.imag()) &&
              isfinite(v.imag()))) {
            Sums result;
            result.invalid = 1;
            return result;
        }
        const double weight = fmin(fmax(1.0 - m.real(), 0.0), 1.0);
        const double pore = weight >= 0.1 ? weight : 0.0;
        const double pressure = x.real() + y.real() + m.real() - 1.0;
        const double exchange = (u.real() - v.real()) - chi * (y.real() - x.real()) -
                                particleCoefficient * m.real();
        const double da = x.real() - oldA[i].real() * invDensity;
        const double db = y.real() - oldB[i].real() * invDensity;
        return {pore, pressure * pressure, pore * exchange * exchange,
                pore * da * da, pore * db * db, x.real(), y.real(), m.real(),
                fmin(x.real(), y.real()), wi, di, 0};
    }
};

const Complex* deviceData(const DeviceField& field) {
    return thrust::raw_pointer_cast(field.data());
}

#include "scft_mix_diagnostics.cuh"
#include "scft_subspace.cuh"
#include "scft_checkpoint.cuh"
#include "scft_endpoint_diagnostics.cuh"
#include "scft_tier2_residuals.cuh"
#include "scft_tier2_gmres.cuh"

void writePartitions(const Path& path, const FTS_Box& box) {
    auto out = openOutput(path);
    out << "{\"single_chain_partition\":[";
    bool first = true;
    for (const auto* molecule : box.Molecs) {
        if (molecule->molec_type == "HParticle") continue;
        if (!first) out << ',';
        first = false;
        out << molecule->Q.real();
    }
    out << "],\"single_chain_partition_complex\":[";
    first = true;
    for (const auto* molecule : box.Molecs) {
        if (molecule->molec_type == "HParticle") continue;
        if (!first) out << ',';
        first = false;
        out << '[' << molecule->Q.real() << ',' << molecule->Q.imag() << ']';
    }
    out << "]}\n";
}

void readFrozenField(const Path& path, DeviceField& dest, bool complexField) {
    std::ifstream in(path, std::ios::binary);
    thrust::host_vector<Complex> values(dest.size());
    for (auto& value : values) {
        double real = 0.0, imaginary = 0.0;
        if (!in.read(reinterpret_cast<char*>(&real), sizeof(real)) || !std::isfinite(real)
            || (complexField && (!in.read(reinterpret_cast<char*>(&imaginary), sizeof(imaginary))
                                || !std::isfinite(imaginary)))) {
            throw std::runtime_error("Invalid frozen per-site field " + path.string());
        }
        value = Complex(real, imaginary);
    }
    if (in.peek() != std::ifstream::traits_type::eof()) {
        throw std::runtime_error("Unexpected trailing data in " + path.string());
    }
    dest = values;
}

const std::array<const char*, 3> auxiliaryNames = {"w_pressure", "w_flory_plus", "w_flory_minus"};

std::array<DeviceField*, 3> nativeAuxiliaryFields(FTS_Box& box) {
    PotentialIncompress* pressure = nullptr;
    PotentialFlory* flory = nullptr;
    for (auto* potential : box.Potentials) {
        if (auto* value = dynamic_cast<PotentialIncompress*>(potential)) pressure = value;
        if (auto* value = dynamic_cast<PotentialFlory*>(potential)) flory = value;
    }
    if (!pressure || !flory) throw std::runtime_error("Missing native auxiliary fields");
    return {&pressure->d_wpl, &flory->d_wpl, &flory->d_wmi};
}

void writeAuxiliaries(FTS_Box& box, const Path& out) {
    const auto fields = nativeAuxiliaryFields(box);
    std::filesystem::create_directories(out);
    for (size_t i = 0; i < fields.size(); ++i) {
        writeNpy(out / (std::string(auxiliaryNames[i]) + ".npy"), box, *fields[i], 1.0, true);
    }
}

void targetInput(FTS_Box& box, const char* input) {
    const auto fields = nativeAuxiliaryFields(box);
    for (size_t i = 0; i < fields.size(); ++i) {
        readFrozenField(Path(input) / (std::string(auxiliaryNames[i]) + ".raw"), *fields[i], true);
    }
    box.rebuildRaceDensities(true);
    scftRaceStage("transferred_density", 0, box.densityEvaluations);
}

std::pair<PotentialIncompress*, PotentialFlory*> binaryForces(FTS_Box& box) {
    PotentialIncompress* pressure = nullptr;
    PotentialFlory* flory = nullptr;
    for (auto* potential : box.Potentials) {
        if (auto* term = dynamic_cast<PotentialIncompress*>(potential)) pressure = term;
        if (auto* term = dynamic_cast<PotentialFlory*>(potential)) flory = term;
    }
    if (!pressure || !flory) throw std::runtime_error("Missing the two native force operators");
    return {pressure, flory};
}

void projectBinaryState(FTS_Box& box, const BinaryModel& model) {
    const auto [pressure, flory] = binaryForces(box);
    bool eligible = model.canonical && std::isfinite(box.C) && std::isfinite(box.Nr) &&
        std::isfinite(model.chi) && model.chi != 0 &&
        (flory->actsOn == std::vector<std::string>{"A", "B"} ||
         flory->actsOn == std::vector<std::string>{"B", "A"});
    for (auto* potential : box.Potentials) eligible = eligible && !potential->zeroMean;
    for (const auto* molecule : box.Molecs) {
        if (molecule->molec_type != "HParticle") continue;
        const auto* particle = dynamic_cast<const ParticleMolec*>(molecule);
        eligible = eligible && particle && model.np >= 0 && particle->particleSpecies == "NP";
    }
    if (!eligible) throw std::runtime_error("Model is ineligible for the binary projection");
    const auto fields = nativeAuxiliaryFields(box);
    MixFields view{};
    for (size_t i = 0; i < fields.size(); ++i) view.field[i] = thrust::raw_pointer_cast(fields[i]->data());
    const auto* fixed = model.np < 0 ? nullptr : deviceData(box.Species[model.np].d_density);
    projectBinaryFields<<<(box.M + mixThreads - 1) / mixThreads, mixThreads>>>(
        view, fixed, 1.0 / (box.C * box.Nr), model.chi, box.M);
    box.rebuildRaceDensities(true);
}

void exportFullForces(FTS_Box& box, const BinaryModel& model, const Path& dir) {
    std::filesystem::create_directories(dir);
    const auto [pressure, flory] = binaryForces(box);
    pressure->computeForce();
    flory->computeForce();
    const auto& a = box.Species[model.a];
    const auto& b = box.Species[model.b];
    writeNpy(dir / "force_pressure.npy", box, pressure->d_dHdw, 1.0, true);
    writeNpy(dir / "force_plus.npy", box, flory->d_dHdwpl, 1.0, true);
    writeNpy(dir / "force_minus.npy", box, flory->d_dHdwmi, 1.0, true);
    writeNpy(dir / "density_ps.npy", box, a.d_density, 1.0, true);
    writeNpy(dir / "density_pmma.npy", box, b.d_density, 1.0, true);
    writeNpy(dir / "w_ps.npy", box, a.d_w, 1.0, true);
    writeNpy(dir / "w_pmma.npy", box, b.d_w, 1.0, true);
    if (model.np >= 0)
        writeNpy(dir / "density_np.npy", box, box.Species[model.np].d_density, 1.0, true);
    writeAuxiliaries(box, dir);
    auto partitions = openOutput(dir / "partition.csv");
    partitions << "real,imag\n";
    for (const auto* molecule : box.Molecs)
        if (molecule->molec_type != "HParticle") partitions << molecule->Q.real() << ',' << molecule->Q.imag() << '\n';
    auto metadata = openOutput(dir / "force.json");
    metadata << "{\"C\":" << box.C << ",\"Nr\":" << box.Nr << ",\"chiN\":" << model.chi
             << ",\"fraction_a\":" << model.fractionA << ",\"fraction_b\":" << model.fractionB
             << ",\"timesteps\":[" << pressure->delt << ',' << flory->deltPlus << ',' << flory->deltMinus << ']'
             << ",\"density_evals\":" << box.densityEvaluations << ",\"seconds\":" << secondsSince(processStart)
             << ",\"fp64\":" << (observedBondsInDouble(box) ? "true" : "false") << "}\n";
}

#ifdef SCFT_HSML_RETRY
struct ForceNormSquares {
    double pressure = 0.0;
    double exchange = 0.0;

    __host__ __device__ ForceNormSquares operator+(const ForceNormSquares& other) const {
        return {pressure + other.pressure, exchange + other.exchange};
    }
};

struct ForceNormAt {
    const Complex* pressure;
    const Complex* exchange;

    __host__ __device__ ForceNormSquares operator()(int index) const {
        return {thrust::norm(pressure[index]), thrust::norm(exchange[index])};
    }
};

void exportScalarForces(FTS_Box& box, const Path& dir, double auxiliarySeconds) {
    if (!observedBondsInDouble(box)) throw std::runtime_error("Scalar force probe requires native FP64 bonds");
    const auto [pressure, flory] = binaryForces(box);
    auto check = [](cudaError_t result) {
        if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
    };
    cudaEvent_t begin, end;
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    check(cudaEventRecord(begin));
    pressure->computeForce();
    flory->computeForce();
    const auto first = thrust::make_counting_iterator(0);
    const auto squares = thrust::transform_reduce(thrust::device, first, first + box.M,
        ForceNormAt{deviceData(pressure->d_dHdw), deviceData(flory->d_dHdwmi)},
        ForceNormSquares{}, thrust::plus<ForceNormSquares>{});
    check(cudaEventRecord(end));
    check(cudaEventSynchronize(end));
    float milliseconds = 0.0f;
    check(cudaEventElapsedTime(&milliseconds, begin, end));
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(end));

    const double rmsPressure = std::sqrt(squares.pressure / box.M) / box.C;
    const double rmsExchange = std::sqrt(squares.exchange / box.M) / box.C;
    const bool finite = std::isfinite(rmsPressure) && std::isfinite(rmsExchange);
    std::filesystem::create_directories(dir);
    auto metadata = openOutput(dir / "force.json");
    metadata << "{\"fp64\":true,\"C\":" << box.C << ",\"Nr\":" << box.Nr
             << ",\"density_evals\":" << box.densityEvaluations
             << ",\"finite\":" << (finite ? "true" : "false") << ",\"pressure\":";
    if (std::isfinite(rmsPressure)) metadata << rmsPressure;
    else metadata << "null";
    metadata << ",\"exchange\":";
    if (std::isfinite(rmsExchange)) metadata << rmsExchange;
    else metadata << "null";
    metadata << ",\"auxiliary_load_and_density_s\":" << auxiliarySeconds
             << ",\"force_device_span_s\":" << milliseconds * 1e-3
             << ",\"seconds\":" << secondsSince(processStart) << "}\n";
}
#endif

#ifdef SCFT_HSML_CORPUS
#include "scft_hsml_corpus.cuh"
#endif
#ifdef SCFT_HSML_INFERENCE
#include "scft_hsml_inference.cuh"
#endif

void writeTier2Clock(const Path& out) {
    if (!std::getenv("SCFT_MATILDA_OUTER_CLOCK")) return;
    auto clock = openOutput(out / "native-clock.txt");
    clock << std::chrono::duration<double>(processStart.time_since_epoch()).count() << '\n';
}

#include "scft_profile_window.cuh"

void runPressureProbe(FTS_Box& box, const BinaryModel& model, const Path& out) {
    auto mixer = createAnderson(box, model);
    if (!mixer || mixer->pressureWeights.empty())
        throw std::runtime_error("The pressure probe requires an active pressure filter");
    if (mixer->accessibility.empty()) {
        thrust::host_vector<Complex> input(box.M);
        std::mt19937_64 random(6221);
        std::normal_distribution<double> normal;
        for (auto& value : input) value = Complex{0.17 + normal(random), -0.26 + normal(random)};
        writeNpy(out / "pressure-input.npy", box, input, 1.0, true);
        writeNpy(out / "pressure-weights.npy", box, thrust::host_vector<Complex>(mixer->pressureWeights), 1.0);
        const DeviceField replay = input;
        auto* field = thrust::raw_pointer_cast(mixer->r.data());
        for (int iteration = 0; iteration < 2; ++iteration) {
            thrust::copy(replay.begin(), replay.end(), mixer->r.begin());
            mixer->filterPressure(field);
        }
        constexpr int repeats = 64;
        ScftProfileWindow timing(1, repeats);
        for (int iteration = 1; iteration <= repeats; ++iteration) {
            thrust::copy(replay.begin(), replay.end(), mixer->r.begin());
            timing.begin(iteration);
            mixer->filterPressure(field);
            timing.end(iteration);
        }
        timing.exportTo(out / "pressure-events.csv");
        const thrust::host_vector<Complex> filtered(mixer->r.begin(), mixer->r.begin() + box.M);
        writeNpy(out / "pressure-output.npy", box, filtered, 1.0, true);
        return;
    }
    const auto registered = mixer->accessibility;
    thrust::host_vector<Complex> nonuniform(box.M);
    for (int i = 0; i < box.M; ++i) {
        const double x = 2 * std::acos(-1.0) * (i % box.Nx[0]) / box.Nx[0];
        const double y = 2 * std::acos(-1.0) * (i / box.Nx[0] % box.Nx[1]) / box.Nx[1];
        nonuniform[i] = Complex(0.17 + 0.03 * std::cos(x + y), -0.26 + 0.04 * std::sin(x - y));
    }
    writeNpy(out / "pressure-input.npy", box, nonuniform, 1.0, true);
    writeNpy(out / "pressure-multiplier.npy", box, thrust::host_vector<Complex>(mixer->pressureWeights), box.M);
    for (const std::string mode : {"zero", "one", "registered", "constant"}) {
        if (mode == "zero" || mode == "one") {
            thrust::fill(mixer->accessibility.begin(), mixer->accessibility.end(), mode == "zero" ? 0.0 : 1.0);
        } else {
            mixer->accessibility = registered;
        }
        writeNpy(out / ("pressure-weight-" + mode + ".npy"), box, thrust::host_vector<Complex>(mixer->accessibility), 1.0);
        if (mode == "constant") thrust::fill_n(mixer->r.begin(), box.M, Complex(0.17, -0.26));
        else thrust::copy(nonuniform.begin(), nonuniform.end(), mixer->r.begin());
        mixer->preconditionAcceptedPressure(0);
        const thrust::host_vector<Complex> values(mixer->r.begin(), mixer->r.begin() + box.M);
        writeNpy(out / ("pressure-output-" + mode + ".npy"), box, values, 1.0, true);
    }
}

void runFixed(FTS_Box& box, const BinaryModel& model, const Path& out) {
    const char* input = std::getenv("SCFT_MATILDA_FIXED_DIR");
    if (input == nullptr) throw std::runtime_error("Set SCFT_MATILDA_FIXED_DIR");
    const Path root(input);
    auto& a = box.Species[model.a];
    auto& b = box.Species[model.b];
    const char* complex = std::getenv("SCFT_MATILDA_FIXED_COMPLEX");
    const bool complexFields = complex && std::string_view(complex) == "1";
    readFrozenField(root / "w_ps.raw", a.d_w, complexFields);
    readFrozenField(root / "w_pmma.raw", b.d_w, complexFields);
    const int repeats = observeInteger("SCFT_MATILDA_FIXED_REPEATS");
    if (repeats > 300) throw std::runtime_error("Use at most 300 timed density evaluations");
    const auto evaluate = [&] {
        ScftProfileRange range("frozen density");
        box.rebuildRaceDensities(false);
    };
    evaluate();
    if (repeats) {
        ScftProfileWindow timing(1, repeats);
        const auto wall = Clock::now();
        auto q = openOutput(out / "fixed-partitions.csv");
        q << "iteration";
        int chain = 0;
        for (const auto* molecule : box.Molecs) {
            if (molecule->molec_type != "HParticle") {
                ++chain;
                q << ",Q" << chain << "_real,Q" << chain << "_imag";
            }
        }
        q << '\n';
        for (int i = 1; i <= repeats; ++i) {
            timing.begin(i);
            evaluate();
            timing.end(i);
            q << i;
            for (const auto* molecule : box.Molecs) {
                if (molecule->molec_type != "HParticle")
                    q << ',' << molecule->Q.real() << ',' << molecule->Q.imag();
            }
            q << '\n';
        }
        const auto ready = cudaDeviceSynchronize();
        if (ready != cudaSuccess) throw std::runtime_error(cudaGetErrorString(ready));
        auto summary = openOutput(out / "fixed-timing.json");
        summary << "{\"revision\":\"" << MY_GIT_VERSION << "\",\"repeats\":" << repeats
                << ",\"wall_s\":" << secondsSince(wall)
                << ",\"density_evals\":" << box.densityEvaluations
                << ",\"bond_precision\":\"" << (observedBondsInDouble(box) ? "fp64" : "fp32") << "\"}\n";
        timing.exportTo(out / "fixed-events.csv");
    }
    const double scale = 1.0 / (box.C * box.Nr);
    writeNpy(out / "phi_ps.npy", box, a.d_density, scale);
    writeNpy(out / "phi_pmma.npy", box, b.d_density, scale);
    writePartitions(out / "fixed.json", box);
#ifdef SCFT_HSML_CORPUS
    if (std::getenv("SCFT_MATILDA_HSML_FIXED_COMPLEX_DENSITY")) {
        writeNpy(out / "density_ps.npy", box, a.d_density, 1.0, true);
        writeNpy(out / "density_pmma.npy", box, b.d_density, 1.0, true);
    }
#endif
    if (std::getenv("SCFT_MATILDA_FIXED_CONTOUR_EXPORT")) {
        if (box.M > 32 * 32 * 32) throw std::runtime_error("Use the small contour export on at most 32³ sites");
        static_assert(sizeof(Complex) == 2 * sizeof(double));
        thrust::host_vector<Complex> level(box.M);
        const auto store = [](std::ofstream& file, const thrust::host_vector<Complex>& data) {
            file.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(Complex));
        };
        for (size_t i = 0; i < box.Molecs.size(); ++i) {
            const auto* chain = dynamic_cast<const LinearMolec*>(box.Molecs[i]);
            if (!chain) continue;
            const std::string prefix = "molecule-" + std::to_string(i);
            for (bool reverse : {false, true}) {
                auto file = openOutput(out / (prefix + (reverse ? "-reverse.raw" : "-forward.raw")));
                for (int site = 0; site < chain->Ntot; ++site) {
                    thrust::copy_n(chain->contourLevel(site, reverse), box.M, level.begin());
                    store(file, level);
                }
            }
            auto density = openOutput(out / (prefix + "-density.raw"));
            const thrust::host_vector<Complex> blocks = chain->d_density;
            store(density, blocks);
        }
    }
}

void runMask(FTS_Box& box, const Path& out) {
    const auto particle = std::find_if(box.Species.begin(), box.Species.end(),
        [](const auto& species) { return species.fts_species == "NP"; });
    if (particle == box.Species.end() || box.C <= 0 || box.Nr <= 0) {
        throw std::runtime_error("Mask export requires a normalized NP species");
    }
    const thrust::host_vector<Complex> mask = particle->d_density;
    const double timeToMask = secondsSince(processStart);
    writeNpy(out / "np_fraction.npy", box, mask, 1.0 / (box.C * box.Nr));
    auto meta = openOutput(out / "mask.json");
    meta << "{\"native_sites\":" << box.M << ",\"accessible_fraction\":" << box.Vfree / box.V
         << ",\"time_to_mask_s\":" << timeToMask << "}\n";
}

void runObserved(FTS_Box& box, const BinaryModel& model, const Path& out, int nsteps,
                 bool stopAtNative) {
    writeTier2Clock(out);
    const char* restorePath = std::getenv("SCFT_MATILDA_CHECKPOINT_RESTORE");
    const char* checkpointPath = std::getenv("SCFT_MATILDA_CHECKPOINT_SAVE");
    const int checkpointAt = observeInteger("SCFT_MATILDA_CHECKPOINT_AT");
    const int checkpointSeconds = observeInteger("SCFT_MATILDA_CHECKPOINT_SECONDS");
    const bool pause = std::getenv("SCFT_MATILDA_CHECKPOINT_STOP") != nullptr;
    if (bool(checkpointPath) != bool(checkpointAt || checkpointSeconds) || (pause && !checkpointPath) ||
        (checkpointAt && checkpointSeconds) || checkpointAt > nsteps)
        throw std::runtime_error("Supply a checkpoint path and either one accepted update or a time in seconds");
    if (const char* input = std::getenv("SCFT_MATILDA_AUX_INPUT")) {
        if (stopAtNative) throw std::runtime_error("An auxiliary transfer requires the observed solver");
        targetInput(box, input);
    }
    if (fieldCoordinates() != FieldCoordinates::Full) {
        if (stopAtNative) throw std::runtime_error("Binary solve requires the observed native restart path");
        projectBinaryState(box, model);
    }
    double imaginaryAlarmLimit = 0.0;
    if (const char* option = std::getenv("SCFT_MATILDA_DENSITY_IMAGINARY_ALARM")) {
        char* end = nullptr;
        imaginaryAlarmLimit = std::strtod(option, &end);
        if (end == option || *end || !std::isfinite(imaginaryAlarmLimit) || imaginaryAlarmLimit <= 0.0)
            throw std::runtime_error("The physical-density imaginary alarm needs a positive finite limit");
    }
    const bool prepare = std::getenv("SCFT_MATILDA_PREPARE_STAGE") != nullptr;
    const bool stopAtClosure = std::getenv("SCFT_MATILDA_STOP_ON_CLOSURE") != nullptr;
    const bool saveAux = std::getenv("SCFT_MATILDA_AUX_SAVE") != nullptr;
    const bool validationSnapshots = std::getenv("SCFT_MATILDA_VALIDATION_SNAPSHOTS") != nullptr;
    if (std::getenv("SCFT_MATILDA_EXPORT_INITIAL_FORCE")) exportFullForces(box, model, out / "initial-force");
    const auto& a = box.Species[model.a];
    const auto& b = box.Species[model.b];
    const auto* particle = model.np >= 0 ? &box.Species[model.np] : nullptr;
    const double scale = 1.0 / (box.C * box.Nr);
    scftRaceStage("observer_snapshots_begin", 0, box.densityEvaluations);
    DeviceField lastA = a.d_density, lastB = b.d_density;
    thrust::host_vector<Complex> startA = a.d_w, startB = b.d_w;
    auto trace = openOutput(out / "observer.csv");
    constexpr auto observerHeader = "updates,field_evals,closure_rms,exchange_rms,drift_rms,canonical_loading_error,"
                                    "phi_ps_mean,phi_pmma_mean,min_fraction,max_abs_imag_W,max_abs_imag_phi,check_pass\n";
    trace << observerHeader;
    std::ofstream tailTrace;
    int updates = 0, nativeStop = 0, passing = 0;
    double closure = 0.0, exchange = 0.0, drift = 0.0;
    bool converged = false;
    bool closureTargetMet = false;
    bool imaginaryAlarm = false;
    const auto solveStart = Clock::now();
    const char* requested = std::getenv("SCFT_MATILDA_ANDERSON");
    const bool requireMixer = std::getenv("SCFT_MATILDA_REQUIRE_ANDERSON") != nullptr;
    if (requireMixer && (stopAtNative || !requested || andersonDepth(requested) < 0)) {
        throw std::runtime_error("Required Anderson controller has an unsupported request");
    }
    scftRaceStage("controller_begin", 0, box.densityEvaluations);
    auto mixer = stopAtNative ? nullptr : createAnderson(box, model);
    std::cout << "Controller requested " << (requested ? requested : "auto") << " resolved "
              << (mixer ? std::to_string(mixer->history) : "EMPC") << std::endl;
    if (requireMixer && !mixer) {
        throw std::runtime_error("Required Anderson controller did not resolve");
    }
    if (const char* shift = std::getenv("SCFT_MATILDA_FORCE_SHIFT")) {
        if (!prepare || !mixer || fieldCoordinates() != FieldCoordinates::Full ||
            mixer->method != ResearchMethod::Direct || !observedBondsInDouble(box) ||
            restorePath || checkpointPath || nsteps > 16)
            throw std::runtime_error("A raw force shift requires a bounded full-coordinate FP64 preparatory solve");
        mixer->forceShift.resize(size_t(3) * box.M);
        DeviceField field(box.M);
        for (size_t c = 0; c < auxiliaryNames.size(); ++c) {
            readFrozenField(Path(shift) / (std::string(auxiliaryNames[c]) + ".raw"), field, true);
            thrust::copy(field.begin(), field.end(), mixer->forceShift.begin() + c * box.M);
        }
        mixer->resetFromCurrentState();
    }
    scftRaceStage("controller_ready", 0, box.densityEvaluations);
    const char* precisionMode = std::getenv("SCFT_MATILDA_FP32_BOND");
    const bool polish = precisionMode && std::string(precisionMode) == "polish" && !stopAtNative;
    const char* forcePolish = std::getenv("SCFT_MATILDA_DIAGNOSTIC_FP64_AT");
    const int forcedUpdate = forcePolish ? std::atoi(forcePolish) : 0;
    const int residualFactor = observeInteger("SCFT_MATILDA_FP64_RESIDUAL_FACTOR");
    if (residualFactor && (!polish || forcePolish))
        throw std::runtime_error("Residual-triggered FP64 requires natural polish mode");
    int nearEndpoint = 0;
    if (forcePolish && (!polish || forcedUpdate < checkEvery || forcedUpdate > nsteps ||
                        forcedUpdate % checkEvery || std::to_string(forcedUpdate) != forcePolish)) {
        throw std::runtime_error("Diagnostic FP64 handover requires polish at a common check");
    }
    std::unique_ptr<MixLagTrace> lagTrace;
    if (const char* windows = std::getenv("SCFT_MATILDA_MIX_LAG_WINDOWS")) {
        if (!mixer || mixer->history < 2) throw std::runtime_error("Lag windows require at least two differences");
        lagTrace = std::make_unique<MixLagTrace>(out, box.M, windows);
    }
    std::unique_ptr<MixIntervention> intervention;
    if (mixer && mixer->trial >= MixTrial::Rpm1) {
        intervention = std::make_unique<SubspaceExperiment>(model, *mixer, out);
    } else if (mixer && (mixer->method == ResearchMethod::GMRES ||
                        std::getenv("SCFT_MATILDA_GMRES_FP64"))) {
        intervention = std::make_unique<GmresExperiment>(model, *mixer);
    }
    int polishUpdate = 0;
    const int forcedReset = observeInteger("SCFT_MATILDA_DIAGNOSTIC_RESET_AT");
    if (forcedReset && (!mixer || forcedReset % checkEvery || forcedReset > nsteps || forcePolish)) {
        throw std::runtime_error("Diagnostic history reset requires an Anderson common check and no forced handover");
    }
    const int timeBudget = observeInteger("SCFT_MATILDA_OBSERVE_BUDGET_S");
    const int milestone = observeInteger("SCFT_MATILDA_OBSERVE_MILESTONE_S");
    int nextMilestone = milestone;
    const int tailUpdates = observeInteger("SCFT_MATILDA_ENDPOINT_TAIL");
    const bool stableStop = std::getenv("SCFT_MATILDA_STABLE_ENDPOINT") != nullptr;
    const bool saveHoldFields = std::getenv("SCFT_MATILDA_SAVE_HOLD_FIELDS") != nullptr;
#ifdef SCFT_HSML_INFERENCE
    const bool hsmlFixed = std::getenv("SCFT_MATILDA_HSML_FIXED_WORK") != nullptr;
    if (hsmlFixed && (stableStop || !mixer || tailUpdates || stopAtClosure || nsteps > 210 ||
                     !observedBondsInDouble(box)))
        throw std::runtime_error("Exploratory fixed work requires FP64, at most 210 updates and no stability stop");
#else
    constexpr bool hsmlFixed = false;
#endif
    if (stableStop && (!mixer || stopAtNative || stopAtClosure || prepare || tailUpdates)) {
        throw std::runtime_error("Stable stopping requires an ordinary observed solve without a native endpoint tail");
    }
    ScftStability stability;
    std::ofstream stableEvents;
    if (stableStop) {
        stableEvents = openOutput(out / "stability-events.csv");
        stableEvents << "event,update,candidate_update,field_evals,native_seconds,cumulative_native_seconds\n";
    }
    if (stopAtClosure && (stopAtNative || prepare || tailUpdates)) {
        throw std::runtime_error("Closure-only stopping requires an observed solve without an endpoint tail");
    }
    if (tailUpdates && (!mixer || stopAtNative || tailUpdates % checkEvery || forcePolish || forcedReset)) {
        throw std::runtime_error("Endpoint continuation requires ordinary Anderson convergence and a multiple of ten");
    }
    std::unique_ptr<EndpointPhaseTrace> phaseTrace;
    if (std::getenv("SCFT_MATILDA_ENDPOINT_PHASE_TRACE")) {
        if (tailUpdates < 40) throw std::runtime_error("Endpoint phase tracing requires at least 40 tail updates");
        phaseTrace = std::make_unique<EndpointPhaseTrace>(out, box.M);
    }
    const int compositionLag = observeInteger("SCFT_MATILDA_OBSERVE_COMPOSITION_LAG");
    std::unique_ptr<CompositionLagTrace> compositionTrace;
    if (compositionLag) {
        if (compositionLag % checkEvery || compositionLag >= nsteps) {
            throw std::runtime_error("Composition lag must span whole observer intervals and fit within the solve");
        }
        compositionTrace = std::make_unique<CompositionLagTrace>(out, box.M, compositionLag);
    }
    std::unique_ptr<RegisteredCompositionTrace> registeredTrace;
    if (stableStop || std::getenv("SCFT_MATILDA_LONG_LAGS"))
        registeredTrace = std::make_unique<RegisteredCompositionTrace>(out, box.M);
    std::unique_ptr<Tier2ResidualTrace> residualTrace;
    if (mixer && std::getenv("SCFT_MATILDA_RESIDUAL_TRACE")) {
        residualTrace = std::make_unique<Tier2ResidualTrace>(out, box.M, timeBudget, nsteps);
        if (std::getenv("SCFT_MATILDA_STAGE")) residualTrace->record(box, model, *mixer, 0, {}, false);
    }
    if (std::getenv("SCFT_MATILDA_STAGE")) {
        const auto laws = checkProbeState(box, model);
        auto initial = openOutput(out / "initial-state.json");
        initial << "{\"field_evals\":" << box.densityEvaluations << ",\"closure_rms\":"
                << std::sqrt(laws.pressure / box.M) << ",\"exchange_rms\":"
                << std::sqrt(laws.exchange / laws.weight) / std::max(1.0, std::abs(model.chi))
                << ",\"accessible_fraction\":" << box.Vfree / box.V
                << ",\"phi_ps_mean\":" << laws.a / box.M
                << ",\"phi_pmma_mean\":" << laws.b / box.M
                << ",\"native_silica_mean\":" << laws.mask / box.M
                << ",\"seconds\":" << secondsSince(processStart) << "}\n";
        writePartitions(out / "initial-partitions.json", box);
    }
    const int profileCount = observeInteger("SCFT_MATILDA_PROFILE_UPDATES");
    const int profileFirst = observeInteger("SCFT_MATILDA_PROFILE_FIRST");
    if (profileCount > 300 || (profileCount && (profileFirst < 1 || profileFirst > nsteps))) {
        throw std::runtime_error("The GPU capture window must start inside the solve and contain at most 300 updates");
    }
    ScftProfileWindow stepTiming(profileFirst, profileCount);
    int firstPass = 0;
    bool budgetReached = false;
    int restoredAt = 0;
    size_t replayEvaluations = 0;
    double elapsedPrefix = 0.0;
    if ((checkpointPath || restorePath) &&
        (!mixer || lagTrace || mixer->trial >= MixTrial::Rpm1 || prepare))
        throw std::runtime_error("Checkpoint requires a deterministic Anderson target controller");
    const auto transfer = [&](CheckpointIO& io) {
        io.require("MATILDA_OBSERVED_CHECKPOINT_1");
        io.require(checkpointIdentity(box));
        checkMixCuda(cudaDeviceSynchronize());
        int boxSteps = box.totSteps + 1;
        size_t evaluations = box.densityEvaluations;
        io.values(updates, nativeStop, passing, polishUpdate, nextMilestone, firstPass, converged,
                  closure, exchange, drift, boxSteps, evaluations, box.fullPrecisionBonds, box.Heff, box.Hold);
        io.host(box.oldValues);
        if (updates < 1 || updates > nsteps || boxSteps != updates || evaluations < size_t(updates))
            throw std::runtime_error("Invalid accepted update in native checkpoint");
        for (auto* field : nativeAuxiliaryFields(box)) io.device(*field);
        transferMixerCheckpoint(io, *mixer);
        io.device(lastA);
        io.device(lastB);
        if (compositionTrace) compositionTrace->checkpoint(io);
        if (registeredTrace) registeredTrace->checkpoint(io);
        if (phaseTrace) phaseTrace->checkpoint(io);
        if (residualTrace) residualTrace->checkpoint(io);
        if (auto* gmres = dynamic_cast<GmresExperiment*>(intervention.get())) gmres->checkpoint(io);
        if (!io.saving()) {
            box.totSteps = boxSteps;
            box.rebuildRaceDensities(true);
            replayEvaluations += box.densityEvaluations;
            box.densityEvaluations = evaluations;
            mixer->pressure.computeForce();
            mixer->flory.computeForce();
        }
        for (const auto& species : box.Species) {
            for (const auto* field : {&species.d_w, &species.d_density}) {
                const auto actual = checkpointDigest(*field);
                auto expected = actual;
                io.values(expected);
                if (expected != actual) throw std::runtime_error("Checkpoint density or potential rebuild differs");
            }
        }
        for (const auto* molecule : box.Molecs) {
            std::array<double, 2> expected{molecule->Q.real(), molecule->Q.imag()};
            io.values(expected);
            if (expected[0] != molecule->Q.real() || expected[1] != molecule->Q.imag())
                throw std::runtime_error("Checkpoint partition rebuild differs");
        }
        auto paidRestart = replayEvaluations;
        // Each restore rebuild is paid separately from the trajectory's original ordinal.
        if (!io.saving()) paidRestart = 0;
        io.values(paidRestart);
        if (!io.saving()) replayEvaluations += paidRestart;
        auto coldSeconds = elapsedPrefix + secondsSince(processStart);
        io.values(coldSeconds);
        if (!io.saving()) elapsedPrefix = coldSeconds;
        if (stableStop) io.values(stability.streak, stability.candidate, stability.verified);
        if (residualFactor) io.values(nearEndpoint);
    };
    if (restorePath) {
        CheckpointIO io(restorePath, false);
        transfer(io);
        io.finish();
        restoredAt = updates;
        if (firstPass) {
            tailTrace = openOutput(out / "diagnostic-observer.csv");
            tailTrace << observerHeader;
        }
        scftRaceStage("checkpoint_restored", updates, box.densityEvaluations);
    }
#ifdef SCFT_HSML_INFERENCE
    HsmlInference learned(box, model, out, mixer && !stopAtNative && !prepare &&
                          !restorePath && !checkpointPath && !forcedReset &&
                          !lagTrace && !phaseTrace && !residualTrace &&
                          !std::getenv("SCFT_MATILDA_HSML_CAPTURE") &&
                          mixer->method == ResearchMethod::Direct &&
                          fieldCoordinates() == FieldCoordinates::Full && nsteps >= 8,
                          hsmlFixed && !polish);
    const int hsmlAnchorStep = box.totSteps;
#endif
#ifdef SCFT_HSML_CORPUS
    HsmlCorpus corpus(out, box, model);
    if (!restorePath) corpus.capture("seed", 0);
    if (corpus.enabled && mixer && std::getenv("SCFT_MATILDA_HSML_CAPTURE_REJECTED")) {
        mixer->hsmlRejected = [&](int step) { corpus.capture("rejected", step, true, true); };
    }
#endif
    const auto publishCheckpoint = [&](const Path& path) {
        const auto temporary = path.string() + ".partial";
        CheckpointIO io(temporary, true);
        transfer(io);
        io.finish();
        std::filesystem::rename(temporary, path);
        scftRaceStage("checkpoint_published", updates, box.densityEvaluations);
    };
    bool savedTimedCheckpoint = false;
    const auto exportResult = [&](const Path& directory, bool fields = true) {
        const auto result = cudaDeviceSynchronize();
        if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
        const double solveSeconds = secondsSince(solveStart);
        double timeToFields = 0.0, exportSeconds = 0.0, timeToExport = 0.0;
        if (fields) {
            scftRaceStage("host_copy_begin", updates, box.densityEvaluations);
            const thrust::host_vector<Complex> finalA = a.d_density, finalB = b.d_density;
            timeToFields = secondsSince(processStart);
            scftRaceStage("fields_ready", updates, box.densityEvaluations);
            const auto exportStart = Clock::now();
            writeNpy(directory / "phi_ps.npy", box, finalA, scale);
            writeNpy(directory / "phi_pmma.npy", box, finalB, scale);
            writeNpy(directory / "initial_w_ps.npy", box, startA, 1.0, true);
            writeNpy(directory / "initial_w_pmma.npy", box, startB, 1.0, true);
            writeNpy(directory / "w_ps.npy", box, a.d_w, 1.0, true);
            writeNpy(directory / "w_pmma.npy", box, b.d_w, 1.0, true);
            if (particle) writeNpy(directory / "np_fraction.npy", box, particle->d_density, scale);
            writePartitions(directory / "fixed.json", box);
            if (saveAux) writeAuxiliaries(box, directory / "auxiliary");
            timeToExport = secondsSince(processStart);
            if (stableStop && (directory != out || stability.verified)) {
                const auto imaginary = [&](const thrust::host_vector<Complex>& density) {
                    double maximum = 0.0, square = 0.0;
                    for (const auto& value : density) {
                        const double component = std::abs(value.imag()) * scale;
                        maximum = std::max(maximum, component);
                        square += component * component;
                    }
                    return std::array<double, 2>{maximum, std::sqrt(square / density.size())};
                };
                const auto ps = imaginary(finalA), pmma = imaginary(finalB);
                auto audit = openOutput(directory / "imaginary-audit.json");
                audit << "{\"PS\":{\"max\":" << ps[0] << ",\"rms\":" << ps[1]
                      << "},\"PMMA\":{\"max\":" << pmma[0] << ",\"rms\":" << pmma[1] << "}}\n";
            }
            if (std::getenv("SCFT_MATILDA_EXPORT_RAW_FORCE"))
                exportFullForces(box, model, directory / "raw-force");
            scftRaceStage("export_done", updates, box.densityEvaluations);
            exportSeconds = secondsSince(exportStart);
        }
        const Path temporary = directory / "solver.tmp";
        auto meta = openOutput(temporary);
        meta << "{\n  \"revision\": \"" << MY_GIT_VERSION << "\",\n  \"converged\": " <<
            (converged && !forcePolish && !forcedReset && updates % checkEvery == 0 ? "true" : "false") <<
            ",\n  \"updates\": " << updates << ",\n  \"field_evals\": " <<
            box.densityEvaluations << ",\n  \"native_stop_update\": ";
        if (nativeStop) meta << nativeStop;
        else meta << "null";
        meta << ",\n  \"last_common_check_update\": " << updates / checkEvery * checkEvery <<
            ",\n  \"diagnostic_fp64_switch\": " << (forcePolish ? "true" : "false") <<
            ",\n  \"solve_s\": " << solveSeconds;
        if (fields) meta << ",\n  \"time_to_fields_s\": " << timeToFields
                         << ",\n  \"time_to_export_s\": " << timeToExport
                         << ",\n  \"export_s\": " << exportSeconds;
        if (stableStop) meta << ",\n  \"stable_candidate_update\": " << stability.candidate
                             << ",\n  \"stable_verified\": " << (stability.verified ? "true" : "false");
        if (updates >= checkEvery && std::isfinite(closure + exchange + drift)) {
            meta << ",\n  \"closure_rms\": " << closure << ",\n  \"exchange_rms\": " << exchange <<
                ",\n  \"drift_rms\": " << drift;
        }
        if (mixer) {
            meta << ",\n  \"anderson_history\": " << mixer->history
                 << ",\n  \"anderson_mixed_steps\": " << mixer->mixedSteps
                 << ",\n  \"anderson_rejections\": " << mixer->rejections
                 << ",\n  \"anderson_restarts\": " << mixer->rankRestarts + mixer->rejections
                 << ",\n  \"anderson_rank_restarts\": " << mixer->rankRestarts
                 << ",\n  \"anderson_evictions\": " << mixer->evictions
                 << ",\n  \"anderson_precision_resets\": " << (polishUpdate ? 1 : 0)
                 << ",\n  \"anderson_coefficient_clips\": " << mixer->clippedSteps
                 << ",\n  \"pressure_filter_executions\": " << mixer->pressureFilterExecutions;
            if (mixer->cacheGram || mixer->cadenceGram) meta << ",\n  \"anderson_gram_reused_entries\": " << mixer->reusedGramEntries;
            if (mixer->cadenceGram || mixer->tiledGram)
                meta << ",\n  \"anderson_gram_computed_entries\": " << mixer->computedGramEntries;
            if (mixer->method != ResearchMethod::Direct || intervention) {
                meta << ",\n  \"research_attempts\": " << mixer->researchAttempts
                     << ",\n  \"research_accepted\": " << mixer->researchAccepted
                     << ",\n  \"research_extra_evals\": " << mixer->researchExtraEvals;
            }
            if (mixer->trial != MixTrial::Parent) {
                meta << ",\n  \"anderson_fit_attempts\": " << mixer->fitAttempts
                     << ",\n  \"anderson_skipped_fits\": " << mixer->skippedFits
                     << ",\n  \"anderson_scheduled_resets\": " << mixer->explicitResets
                     << ",\n  \"anderson_subspace_corrections\": " << mixer->corrections;
            }
        }
        if (polishUpdate) meta << ",\n  \"fp64_bond_from_update\": " << polishUpdate;
        if (forcedReset) meta << ",\n  \"diagnostic_history_reset_at\": " << forcedReset;
        if (timeBudget) meta << ",\n  \"observe_budget_s\": " << timeBudget;
        if (imaginaryAlarmLimit)
            meta << ",\n  \"density_imaginary_alarm\": " << (imaginaryAlarm ? "true" : "false");
        if (stopAtClosure)
            meta << ",\n  \"closure_target_met\": " << (closureTargetMet ? "true" : "false");
        if (budgetReached) meta << ",\n  \"budget_reached\": true";
        if (restoredAt) {
            meta << ",\n  \"checkpoint_restored_update\": " << restoredAt
                 << ",\n  \"checkpoint_replay_evals\": " << replayEvaluations
                 << ",\n  \"checkpoint_cold_equivalent_s\": " << elapsedPrefix +
                    (fields ? timeToFields : secondsSince(processStart));
        }
        meta << "\n}\n";
        meta.close();
        std::filesystem::rename(temporary, directory / "solver.json");
    };
    const auto stableEvent = [&](const char* event, int candidate) {
        const double seconds = secondsSince(processStart);
        stableEvents << event << ',' << updates << ',' << candidate << ',' << box.densityEvaluations
                     << ',' << seconds << ',' << elapsedPrefix + seconds << '\n' << std::flush;
    };
    for (int step = updates; step < nsteps; ++step) {
        const bool timed = stepTiming.contains(step + 1);
        if (timed) stepTiming.begin(step + 1);
        ScftProfileRange updateRange("accepted update");
        MixStepOutcome mix;
#ifdef SCFT_HSML_INFERENCE
        const bool learnedBlock = learned.begin(step + 1);
        if (learnedBlock && step % checkEvery == 0)
            scftRaceStage("hsml_begin", step, box.densityEvaluations);
#endif
        if (mixer) mix = mixer->advance(step, intervention.get());
        else box.doTimeStep(step);
#ifdef SCFT_HSML_INFERENCE
        if (learnedBlock) {
            int restartAt = -1;
            if (learned.finish(step + 1, restartAt)) {
                mixer->resetFromCurrentState();
                scftRaceStage("hsml_native_epoch", restartAt >= 0 ? restartAt : step + 1, box.densityEvaluations);
            }
            if (restartAt >= 0) {
                updates = restartAt;
                box.totSteps = hsmlAnchorStep + restartAt;
                step = restartAt - 1;
                continue;
            }
        }
#endif
        ++updates;
#ifdef SCFT_HSML_INFERENCE
        const bool native = !learned.inBlock() && step >= 50 && !nativeStop && box.converged(step);
#else
        const bool native = step >= 50 && !nativeStop && box.converged(step);
#endif
        if (native) nativeStop = updates;
        if (updates % checkEvery == 0) {
            ScftProfileRange checkRange("physical observer");
            const auto first = thrust::make_counting_iterator(0);
            const ObserveNode perNode{deviceData(a.d_density), deviceData(b.d_density),
                particle ? deviceData(particle->d_density) : nullptr,
                deviceData(a.d_w), deviceData(b.d_w), deviceData(lastA), deviceData(lastB),
                scale, box.Nr, model.chi, box.Nr * model.deltaParticleChi};
            auto sums = thrust::transform_reduce(thrust::device, first, first + box.M,
                                                 perNode, Sums{}, AddSums{});
            if (sums.invalid || sums.weight <= 0) {
                throw std::runtime_error("The observer found nonfinite fields or an empty pore");
            }
            closure = std::sqrt(sums.pressure / box.M);
            if (residualFactor && !box.fullPrecisionBonds) {
                const double currentExchange = std::sqrt(sums.exchange / sums.weight) / std::max(1.0, std::abs(model.chi));
                const bool within = closure <= residualFactor * maximumClosure &&
                                    currentExchange <= residualFactor * maximumExchange;
                nearEndpoint = within ? nearEndpoint + 1 : 0;
            }
            const bool startPolish = polish && !box.fullPrecisionBonds &&
                (forcePolish ? updates == forcedUpdate : closure <= 0.004 || nearEndpoint >= 2);
            if (startPolish) {
                ScftProfileRange handoverRange("FP64 handover");
                if (forcePolish) {
                    auto fp32 = openOutput(out / "fp32_handover.json");
                    fp32 << "{\"updates\":" << updates
                         << ",\"field_evals\":" << box.densityEvaluations
                         << ",\"closure_rms\":" << closure
                         << ",\"exchange_rms\":"
                         << std::sqrt(sums.exchange / sums.weight) / std::max(1.0, std::abs(model.chi))
                         << ",\"drift_rms\":"
                         << std::sqrt(std::max(sums.driftA, sums.driftB) / sums.weight) << "}\n";
                }
#ifdef SCFT_HSML_CORPUS
                corpus.capture("transition-before", updates);
#endif
                scftRaceStage("fp64_begin", updates, box.densityEvaluations);
                box.fullPrecisionBonds = true;
                polishUpdate = updates;
                passing = 0;
                box.rebuildRaceDensities(false);
                scftRaceStage("fp64_density_done", updates, box.densityEvaluations);
                if (mixer) mixer->resetFromCurrentState();
#ifdef SCFT_HSML_CORPUS
                corpus.capture("transition-after", updates);
#endif
                sums = thrust::transform_reduce(thrust::device, first, first + box.M, perNode, Sums{}, AddSums{});
                if (sums.invalid || sums.weight <= 0) throw std::runtime_error("Invalid FP64 polish state");
                closure = std::sqrt(sums.pressure / box.M);
            }
#ifdef SCFT_HSML_INFERENCE
            if (updates == 20 || startPolish) learned.shadow(updates);
            if (hsmlFixed && (updates == 10 || updates == 50 || updates == 100 || updates == 200))
                exportFullForces(box, model, out / "exploratory-fp64-rebuilds" / ("u" + std::to_string(updates)));
#endif
            exchange = std::sqrt(sums.exchange / sums.weight) / std::max(1.0, std::abs(model.chi));
            drift = std::sqrt(std::max(sums.driftA, sums.driftB) / sums.weight);
            const double available = 1.0 - sums.mask / box.M;
            const double meanA = sums.a / box.M, meanB = sums.b / box.M;
            const double loadingError = model.canonical
                ? std::max(std::abs(meanA - available * model.fractionA),
                           std::abs(meanB - available * model.fractionB)) : 0.0;
            const bool pass = !prepare && (!polish || (box.fullPrecisionBonds && !startPolish)) &&
                std::isfinite(closure + exchange + drift + loadingError) &&
                loadingError <= 0.002 && sums.minFraction >= -0.005 &&
                closure <= maximumClosure && exchange <= maximumExchange && drift <= maximumDrift;
            passing = pass ? passing + 1 : 0;
            converged = passing >= 2;
            closureTargetMet = stopAtClosure && observedBondsInDouble(box) && closure <= maximumClosure;
            imaginaryAlarm = imaginaryAlarmLimit && sums.densityImag > imaginaryAlarmLimit;
            auto& observer = firstPass ? tailTrace : trace;
            observer << updates << ',' << box.densityEvaluations << ',' <<
                closure << ',' << exchange << ',' << drift << ',' << loadingError << ',' <<
                meanA << ',' << meanB << ',' << sums.minFraction << ',' <<
                sums.fieldImag << ',' << sums.densityImag << ',' << pass << '\n' << std::flush;
            if (compositionTrace) compositionTrace->record(box, model, updates, sums.weight, pass);
            if (registeredTrace) {
                const auto lags = registeredTrace->record(box, model, updates, pass);
                if (stableStop && !imaginaryAlarm) {
                    const bool fp64 = observedBondsInDouble(box);
                    if (fp64 && converged && !firstPass) {
                        firstPass = updates;
                        stableEvent("native_pair", 0);
                        tailTrace = openOutput(out / "diagnostic-observer.csv");
                        tailTrace << observerHeader;
#ifdef SCFT_HSML_INFERENCE
                        learned.shadow(updates);
#endif
#ifdef SCFT_HSML_CORPUS
                        corpus.capture("native-pair", updates);
#endif
                    }
#ifdef SCFT_HSML_CORPUS
                    if (fp64 && pass && converged && lags.d50 <= .001 && lags.d100 <= .01 && lags.d200 <= .02)
                        corpus.capture("first-eligible", updates);
#endif
                    const int previous = stability.candidate;
                    if (const char* event = stability.record(updates, fp64 && pass, fp64 && converged, lags)) {
                        stableEvent(event, previous ? previous : stability.candidate);
                        if (!previous) {
                            const Path target = out / ("candidate-u" + std::to_string(updates));
                            const Path pending = out / ("." + target.filename().string() + ".partial");
                            std::filesystem::create_directory(pending);
                            exportResult(pending);
                            std::filesystem::rename(pending, target);
                            stableEvent("candidate_exported", stability.candidate);
#ifdef SCFT_HSML_INFERENCE
                            learned.shadow(updates);
#endif
#ifdef SCFT_HSML_CORPUS
                            corpus.capture("candidate", updates, true);
#endif
                        }
#ifdef SCFT_HSML_CORPUS
                        if (stability.verified) corpus.capture("hold", updates, true);
#endif
#ifdef SCFT_HSML_INFERENCE
                        if (stability.verified) learned.shadow(updates);
#endif
                    }
                }
            }
            lastA = a.d_density;
            lastB = b.d_density;
            scftRaceStage(observedBondsInDouble(box) ? "fp64_check" : "initial_precision_check",
                          updates, box.densityEvaluations);
        } else {
            scftRaceStage("update", updates, box.densityEvaluations);
        }
        if (forcedReset == updates) {
            mixer->resetFromCurrentState();
            scftRaceStage("diagnostic_history_reset", updates, box.densityEvaluations);
        }
        if (lagTrace) lagTrace->record(updates, *mixer, model);
        if (phaseTrace) phaseTrace->record(box, model, updates, mix);
        if (residualTrace) residualTrace->record(box, model, *mixer, updates, mix,
                                                updates == polishUpdate || updates == forcedReset);
        if (timed) stepTiming.end(updates);
        if (updates % checkEvery == 0 && timeBudget && secondsSince(processStart) >= timeBudget) {
            budgetReached = true;
        }
        if (imaginaryAlarm) {
            scftRaceStage("density_imaginary_alarm", updates, box.densityEvaluations);
            if (checkpointPath) publishCheckpoint(out / "imaginary-alarm.checkpoint");
            exportFullForces(box, model, out / "imaginary-alarm");
            break;
        }
        if (checkpointSeconds && !savedTimedCheckpoint && updates % checkEvery == 0 &&
            secondsSince(processStart) >= checkpointSeconds) {
            publishCheckpoint(checkpointPath);
            savedTimedCheckpoint = true;
            if (pause) break;
        }
        if (closureTargetMet) break;
        if (!hsmlFixed && !stableStop && !firstPass && ((stopAtNative && native) || (!stopAtNative && converged))) {
            if (!tailUpdates) break;
            firstPass = updates;
            exportResult(out);
            writeDensitySnapshot(out / "first-pass", box, model, updates, closure, exchange, drift, mixer.get());
            tailTrace = openOutput(out / "diagnostic-observer.csv");
            tailTrace << observerHeader;
            if (phaseTrace) phaseTrace->markEndpoint(updates);
        } else if (!stableStop && firstPass && (updates == firstPass + 50 || updates == firstPass + 100 || updates == firstPass + 200 ||
                                 updates == firstPass + tailUpdates)) {
            writeDensitySnapshot(out / ("plus-" + std::to_string(updates - firstPass)), box, model,
                                 updates, closure, exchange, drift, mixer.get());
        }
        if (validationSnapshots && (updates == 20 || updates == 50 || updates == 100))
            writeDensitySnapshot(out / "validation" / std::to_string(updates), box, model,
                                 updates, closure, exchange, drift, mixer.get());
#ifdef SCFT_HSML_CORPUS
        if (updates == 20) corpus.capture("early", updates);
#endif
        if (updates == checkpointAt) {
            publishCheckpoint(checkpointPath);
            if (pause) break;
        }
        if (budgetReached || stability.verified || (!stableStop && firstPass && updates == firstPass + tailUpdates)) break;
        if (updates % checkEvery == 0 && nextMilestone && secondsSince(processStart) >= nextMilestone) {
            writeDensitySnapshot(out / "milestones" / std::to_string(nextMilestone), box, model,
                                 updates, closure, exchange, drift);
            nextMilestone += milestone;
        }
        ++box.totSteps;
    }
    stepTiming.exportTo(out / "update-events.csv");
    if (hsmlFixed || stableStop || !firstPass || (restoredAt && restoredAt >= firstPass)) {
        exportResult(out, !stability.verified || saveHoldFields);
    }
    if (!stableStop && firstPass) {
        auto tail = openOutput(out / "diagnostic-tail.json");
        tail << "{\"first_pass_update\":" << firstPass << ",\"last_update\":" << updates
             << ",\"field_evals\":" << box.densityEvaluations << ",\"requested_tail_updates\":" << tailUpdates
             << ",\"budget_reached\":" << (budgetReached ? "true" : "false")
             << ",\"seconds\":" << secondsSince(processStart) << "}\n";
    }
}
}

void scftRaceStage(const char* phase, int updates, int evaluations, std::size_t requestedBytes) {
    static const char* directory = std::getenv("SCFT_RUN_DIR");
    static const char* setting = std::getenv("SCFT_MATILDA_STAGES");
    if (!directory || !setting ||
        (std::string_view(setting) == "checks" && std::string_view(phase) == "update")) return;
    static auto trace = openOutput(Path(directory) / "stages.csv");
    static const bool header = static_cast<bool>(trace <<
        "phase,seconds,updates,evals,cuda_free_bytes,cuda_total_bytes,requested_bytes\n");
    (void) header;
    const double seconds = secondsSince(processStart);
    std::size_t freeBytes = 0, totalBytes = 0;
    cudaMemGetInfo(&freeBytes, &totalBytes);
    trace << phase << ',' << seconds << ',' << updates << ',' << evaluations << ','
          << freeBytes << ',' << totalBytes << ',' << requestedBytes << '\n' << std::flush;
}

void runScftRace(FTS_Box& box, int nsteps, const char* mode) {
    try {
        const char* output = std::getenv("SCFT_RUN_DIR");
        if (output == nullptr) throw std::runtime_error("Set SCFT_RUN_DIR to the guarded run");
        const std::string operation(mode);
        if (operation == "mask") {
            runMask(box, output);
            return;
        }
        const BinaryModel model(box);
        if (operation == "fixed") runFixed(box, model, output);
        else if (operation == "force-probe") {
#ifdef SCFT_HSML_RETRY
            writeTier2Clock(output);
            const auto start = Clock::now();
#endif
            if (const char* input = std::getenv("SCFT_MATILDA_AUX_INPUT")) targetInput(box, input);
#ifdef SCFT_HSML_RETRY
            if (std::getenv("SCFT_MATILDA_FORCE_SCALARS")) {
                if (std::getenv("SCFT_MATILDA_PROBE_PROJECTION"))
                    throw std::runtime_error("Use the full force export to audit projection fields");
                exportScalarForces(box, output, secondsSince(start));
                return;
            }
#endif
            exportFullForces(box, model, output);
            if (std::getenv("SCFT_MATILDA_PROBE_PROJECTION")) {
                projectBinaryState(box, model);
                exportFullForces(box, model, Path(output) / "projected");
            }
        }
        else if (operation == "pressure-probe") runPressureProbe(box, model, output);
        else if (operation == "aux-start") {
            writeTier2Clock(output);
            writeAuxiliaries(box, Path(output) / "auxiliary");
            auto init = openOutput(Path(output) / "aux-start.json");
            init << "{\"field_evals\":" << box.densityEvaluations << ",\"seconds\":"
                 << secondsSince(processStart) << ",\"accessible_fraction\":" << box.Vfree / box.V << "}\n";
        } else if (operation == "observe" || operation == "native-observe") {
            runObserved(box, model, output, nsteps, operation == "native-observe");
        } else {
            throw std::runtime_error("Select fixed, mask, aux-start, pressure-probe, observe or native-observe");
        }
    } catch (const std::exception& error) {
        die(error.what());
    }
}
