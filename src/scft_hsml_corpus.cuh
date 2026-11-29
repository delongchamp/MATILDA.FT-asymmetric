class HsmlCorpus {
    const Path root;
    FTS_Box& box;
    const BinaryModel& model;
    std::vector<std::string_view> saved;

public:
    const bool enabled = std::getenv("SCFT_MATILDA_HSML_CAPTURE") != nullptr;

    HsmlCorpus(const Path& output, FTS_Box& state, const BinaryModel& binaryModel)
        : root(output / "native-training-states"), box(state), model(binaryModel) {}

    void capture(std::string_view phase, int update, bool diagnostics = false,
                 bool rejected = false) {
        if (!enabled || std::find(saved.begin(), saved.end(), phase) != saved.end()) return;
        const auto destination = root / std::string(phase);
        const Path temporary = destination.string() + ".partial";
        std::filesystem::create_directories(root);
        if (!std::filesystem::create_directory(temporary))
            throw std::runtime_error("Existing incomplete training state " + temporary.string());
        const auto started = Clock::now();
        const char* detailedPhase = std::getenv("SCFT_MATILDA_HSML_DETAILED_PHASE");
        if (diagnostics || (detailedPhase && phase == detailedPhase)) {
            exportFullForces(box, model, temporary);
        } else {
            const auto& a = box.Species[model.a];
            const auto& b = box.Species[model.b];
            writeNpy(temporary / "w_ps.npy", box, a.d_w, 1.0, true);
            writeNpy(temporary / "w_pmma.npy", box, b.d_w, 1.0, true);
            writeNpy(temporary / "density_ps.npy", box, a.d_density, 1.0, true);
            writeNpy(temporary / "density_pmma.npy", box, b.d_density, 1.0, true);
            writePartitions(temporary / "partitions.json", box);
        }
        auto metadata = openOutput(temporary / "state.json");
        metadata << "{\"phase\":\"" << phase << "\",\"update\":" << update
                 << ",\"evaluation\":" << box.densityEvaluations
                 << ",\"status\":\"" << (rejected ? "rejected_trial" : "accepted") << '"'
                 << ",\"evaluator\":\"native\",\"fp64\":"
                 << (observedBondsInDouble(box) ? "true" : "false")
                 << ",\"polymer_fraction_from_raw_density\":" << 1.0 / (box.C * box.Nr)
                 << ",\"axis_order\":\"ZYX\",\"dtype\":\"little-endian complex128\""
                 << ",\"write_s\":" << secondsSince(started) << "}\n";
        metadata.close();
        std::filesystem::rename(temporary, destination);
        saved.push_back(phase);
    }
};
