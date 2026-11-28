// Versioned restart for the deterministic observed Anderson controller.
class CheckpointIO {
    std::fstream stream;
    const bool writing;

public:
    CheckpointIO(const Path& path, bool save)
        : stream(path, std::ios::binary | (save ? std::ios::out | std::ios::trunc : std::ios::in)),
          writing(save) {
        if (!stream) throw std::runtime_error("Cannot open native checkpoint " + path.string());
    }

    bool saving() const { return writing; }

    void bytes(void* data, size_t size) {
        if (writing) stream.write(static_cast<const char*>(data), size);
        else stream.read(static_cast<char*>(data), size);
        if (!stream) throw std::runtime_error("Incomplete native checkpoint I/O");
    }

    template<class... T> void values(T&... value) {
        static_assert((std::is_trivially_copyable_v<T> && ...));
        (bytes(&value, sizeof(value)), ...);
    }

    template<class T> void device(thrust::device_vector<T>& field) {
        uint64_t count = field.size();
        values(count);
        if (count != field.size()) throw std::runtime_error("Checkpoint device field size mismatch");
        std::vector<T> buffer(std::min<size_t>(field.size(), 4 * 1024 * 1024 / sizeof(T)));
        auto* address = thrust::raw_pointer_cast(field.data());
        for (size_t i = 0; i < count; i += buffer.size()) {
            const size_t size = std::min<size_t>(buffer.size(), count - i) * sizeof(T);
            if (writing) checkMixCuda(cudaMemcpy(buffer.data(), address + i, size, cudaMemcpyDeviceToHost));
            bytes(buffer.data(), size);
            if (!writing) checkMixCuda(cudaMemcpy(address + i, buffer.data(), size, cudaMemcpyHostToDevice));
        }
    }

    template<class T> void host(std::vector<T>& field) {
        uint64_t count = field.size();
        values(count);
        if (count != field.size()) throw std::runtime_error("Checkpoint host field size mismatch");
        if (count) bytes(field.data(), count * sizeof(T));
    }

    void require(std::string expected) {
        uint64_t size = expected.size();
        values(size);
        if (size != expected.size()) throw std::runtime_error("Checkpoint setting length mismatch");
        if (writing) {
            bytes(expected.data(), size);
        } else {
            std::string stored(size, ' ');
            bytes(stored.data(), size);
            if (stored != expected) throw std::runtime_error("Checkpoint grid, revision or settings mismatch");
        }
    }

    void finish() {
        if (!writing && stream.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("Unexpected trailing data in native checkpoint");
        stream.close();
        if (writing && !stream) throw std::runtime_error("Cannot close native checkpoint");
    }
};

uint64_t checkpointDigest(const DeviceField& field) {
    const thrust::host_vector<Complex> data = field;
    const auto* bytes = reinterpret_cast<const unsigned char*>(data.data());
    uint64_t hash = 14695981039346656037ULL;
    for (size_t i = 0; i < data.size() * sizeof(Complex); ++i) {
        hash ^= bytes[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

std::string checkpointIdentity(const FTS_Box& box) {
    const char* key = std::getenv("SCFT_MATILDA_CHECKPOINT_KEY");
    if (!key || !*key) throw std::runtime_error("Native checkpoint requires a frozen input key");
    std::ostringstream value;
    value << std::setprecision(17) << MY_GIT_VERSION << '\n' << key << '\n';
    for (const int size : box.Nx) value << size << ',';
    value << '\n' << box.Nr << ',' << box.C << '\n';
    std::vector<std::string_view> settings;
    for (char** pointer = environ; *pointer; ++pointer) {
        const std::string_view entry(*pointer);
        if (entry.rfind("SCFT_MATILDA_", 0) != 0 ||
            entry.rfind("SCFT_MATILDA_CHECKPOINT_", 0) == 0 ||
            entry.rfind("SCFT_MATILDA_OBSERVE_BUDGET_S=", 0) == 0 ||
            entry.rfind("SCFT_MATILDA_RUN_ID=", 0) == 0 ||
            entry.rfind("SCFT_MATILDA_STAGES=", 0) == 0) continue;
        settings.push_back(entry);
    }
    std::sort(settings.begin(), settings.end());
    for (const auto entry : settings) value << entry << '\n';
    return value.str();
}

void transferMixerCheckpoint(CheckpointIO& io, AndersonMixer& mix) {
    io.values(mix.cachedWindow.history, mix.cachedWindow.slot, mix.cachedWindow.gamma,
              mix.cachedMatrix, mix.generations, mix.cachedGenerations, mix.generation,
              mix.head, mix.retained, mix.mixedSteps, mix.rejections, mix.rankRestarts, mix.evictions,
              mix.clippedSteps, mix.fitAttempts, mix.explicitResets, mix.skippedFits, mix.corrections,
              mix.researchAttempts, mix.researchAccepted, mix.researchExtraEvals,
              mix.pressureFilterExecutions, mix.reusedGramEntries, mix.computedGramEntries,
              mix.bbReady, mix.norm, mix.agreement);
    if (mix.head < 0 || mix.head > mix.history || mix.retained < 1 || mix.retained > mix.history + 1 ||
        mix.cachedWindow.history < 0 || mix.cachedWindow.history > mix.history)
        throw std::runtime_error("Invalid Anderson history in native checkpoint");
    io.device(mix.x);
    io.device(mix.r);
}
