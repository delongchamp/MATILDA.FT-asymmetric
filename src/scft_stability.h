#ifndef MATILDA_SCFT_STABILITY_H
#define MATILDA_SCFT_STABILITY_H

#include <limits>

struct ScftCompositionLags {
    double d50 = std::numeric_limits<double>::infinity();
    double d100 = std::numeric_limits<double>::infinity();
    double d200 = std::numeric_limits<double>::infinity();
};

struct ScftStability {
    int streak = 0;
    int candidate = 0;
    bool verified = false;

    const char* record(int update, bool native, bool nativePair,
                       const ScftCompositionLags& lags) {
        const bool d50Pass = lags.d50 <= 0.001;
        if (candidate) {
            const int age = update - candidate;
            if (!native || !d50Pass || (age == 100 && !(lags.d100 <= 0.02)) ||
                (age == 200 && !(lags.d200 <= 0.02))) {
                candidate = 0;
                streak = 0;
                return "rejected";
            }
            if (age == 100) return "plus100";
            if (age == 200) {
                verified = true;
                return "plus200";
            }
            return nullptr;
        }
        const bool eligible = nativePair && d50Pass && lags.d100 <= 0.01 && lags.d200 <= 0.02;
        streak = eligible ? streak + 1 : 0;
        if (streak < 3) return nullptr;
        candidate = update;
        return "candidate";
    }
};

#endif
