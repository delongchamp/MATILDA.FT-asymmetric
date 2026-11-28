constexpr int sparsePressureModes = 7;

struct SparsePressureMode {
    int axis;
    int phaseOffset;
    double gainDifference;
};

struct SparsePressureMoments {
    Complex values[sparsePressureModes]{};
};

struct AddSparsePressureMoments {
    __device__ SparsePressureMoments operator()(SparsePressureMoments left,
                                                const SparsePressureMoments& right) const {
        for (int mode = 0; mode < sparsePressureModes; ++mode) left.values[mode] += right.values[mode];
        return left;
    }
};

__device__ Complex pressurePhaseAt(const SparsePressureMode& mode, const Complex* phases,
                                  const int (&position)[3]) {
    return mode.axis < 0 ? Complex{1.0} : phases[mode.phaseOffset + position[mode.axis]];
}

__global__ void sparsePressurePartials(const Complex* field, int sites, int nx, int ny,
                                      const SparsePressureMode* modes, int count, const Complex* phases,
                                      Complex* partials) {
    using Reduction = cub::BlockReduce<SparsePressureMoments, mixThreads>;
    __shared__ Reduction::TempStorage scratch;
    SparsePressureMoments moments;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < sites; i += blockDim.x * gridDim.x) {
        const int row = i / nx;
        const int position[] = {i - row * nx, row % ny, row / ny};
        const auto value = field[i];
        for (int m = 0; m < count; ++m)
            moments.values[m] += value * thrust::conj(pressurePhaseAt(modes[m], phases, position));
    }
    const auto sum = Reduction(scratch).Reduce(moments, AddSparsePressureMoments{});
    if (!threadIdx.x) {
        for (int m = 0; m < count; ++m) partials[m * gridDim.x + blockIdx.x] = sum.values[m];
    }
}

__global__ void sparsePressureCoefficients(const Complex* partials, int blocks, int sites,
                                          const SparsePressureMode* modes, Complex* coefficients) {
    using Reduction = cub::BlockReduce<Complex, mixThreads>;
    __shared__ Reduction::TempStorage scratch;
    Complex partial{};
    for (int block = threadIdx.x; block < blocks; block += blockDim.x)
        partial += partials[blockIdx.x * blocks + block];
    const auto sum = Reduction(scratch).Sum(partial);
    if (!threadIdx.x) coefficients[blockIdx.x] = sum * (modes[blockIdx.x].gainDifference / sites);
}

__global__ void sparsePressureSynthesis(Complex* field, int sites, int nx, int ny, double plateau,
                                       const SparsePressureMode* modes, int count, const Complex* phases,
                                       const Complex* coefficients) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= sites) return;
    const int row = i / nx;
    const int position[] = {i - row * nx, row % ny, row / ny};
    auto value = field[i] * plateau;
    for (int m = 0; m < count; ++m) value += coefficients[m] * pressurePhaseAt(modes[m], phases, position);
    field[i] = value;
}

struct SparsePressurePlan {
    thrust::device_vector<SparsePressureMode> modes;
    DeviceField phases, partials, coefficients;
    int blocks, nx, ny, sites;
    double plateau;

    SparsePressurePlan(const FTS_Box& box, double cap, const thrust::device_vector<double>& weights)
        : blocks(std::min(512, (box.M + mixThreads - 1) / mixThreads)),
          nx(box.Nx[0]), ny(box.Nx.size() > 1 ? box.Nx[1] : 1), sites(box.M), plateau(cap) {
        if (box.Nx.size() != 3) return;
        const thrust::host_vector<double> gains = weights;
        const double folded = cap * (1.0 / sites);
        thrust::host_vector<SparsePressureMode> modesHost;
        thrust::host_vector<Complex> phasesHost;
        for (int i = 0; i < sites; ++i) {
            if (gains[i] == folded) continue;
            if (modesHost.size() == sparsePressureModes) return;
            const int indices[] = {i % nx, i / nx % ny, i / nx / ny};
            int axis = -1;
            for (int j = 0; j < 3; ++j) {
                if (!indices[j]) continue;
                if (axis >= 0) return;
                axis = j;
            }
            modesHost.push_back({axis, int(phasesHost.size()), gains[i] * sites - cap});
            if (axis < 0) continue;
            const int length = box.Nx[axis], index = indices[axis];
            const int frequency = index <= length / 2 ? index : index - length;
            for (int point = 0; point < length; ++point) {
                const double angle = 2 * std::acos(-1.0) * frequency * point / length;
                phasesHost.push_back({std::cos(angle), std::sin(angle)});
            }
        }
        modes = modesHost;
        phases = phasesHost;
        partials.resize(blocks * modes.size());
        coefficients.resize(modes.size());
    }

    bool active() const { return !modes.empty(); }

    void apply(Complex* field) {
        const auto* modeData = thrust::raw_pointer_cast(modes.data());
        const auto* phaseData = thrust::raw_pointer_cast(phases.data());
        auto* partialData = thrust::raw_pointer_cast(partials.data());
        auto* coefficientData = thrust::raw_pointer_cast(coefficients.data());
        const int count = modes.size();
        sparsePressurePartials<<<blocks, mixThreads>>>(field, sites, nx, ny, modeData, count, phaseData, partialData);
        sparsePressureCoefficients<<<count, mixThreads>>>(partialData, blocks, sites, modeData, coefficientData);
        sparsePressureSynthesis<<<(sites + mixThreads - 1) / mixThreads, mixThreads>>>(
            field, sites, nx, ny, plateau, modeData, count, phaseData, coefficientData);
        checkMixCuda(cudaGetLastError());
    }
};
