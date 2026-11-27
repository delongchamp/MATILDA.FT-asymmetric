#pragma once

#include <cstdlib>
#include <string_view>
#include <nvtx3/nvToolsExt.h>

class ScftProfileRange {
    const bool enabled;
    static bool active() {
        static const char* option = std::getenv("SCFT_MATILDA_PROFILE_RANGES");
        return option && std::string_view(option) == "1";
    }

public:
    explicit ScftProfileRange(const char* name) : enabled(active()) {
        if (enabled) nvtxRangePushA(name);
    }

    ~ScftProfileRange() { if (enabled) nvtxRangePop(); }
    ScftProfileRange(const ScftProfileRange&) = delete;
    ScftProfileRange& operator=(const ScftProfileRange&) = delete;
};
