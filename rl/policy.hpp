#pragma once
#include <vector>
// Time-major trajectory. Reset masks mark the first observation after a race.
struct Policy {
    struct Impl;
    Impl *p;
    Policy(int agents, int horizon, int input, int hidden, int layers, int output,
           const std::vector<float> &weights);
    ~Policy();
    Policy(const Policy &) = delete;
    Policy &operator=(const Policy &) = delete;
    void step(int t, const float *obs, const float *reset, float *out);
    void bootstrap(const float *obs, const float *reset, float *out);
    void learn(const int *actions, const float *old_logp, const float *advantages, const float *returns,
               float lr, float clip, float entropy, int epochs);
    void weights(float *out);
};
