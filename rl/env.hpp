#pragma once
#include "config.hpp"
#include "mkw_obs.h"
#include "mkw_pad.h"
#include <random>
#include <algorithm>
#include <array>
extern "C" {
void *mkwlo_gp12_open(const char *, int, int);
void mkwlo_gp12_close(void *);
void *mkwlo_gp12_race_new(void *, const char *, const uint32_t *, int, int, uint32_t);
void mkwlo_gp12_race_free(void *);
void mkwlo_gp12_race_obs(void *, void *, int, const int *, const int *, float *);
void mkwlo_gp12_race_step(void *, void *, const int *, const int *);
void mkwlo_gp12_race_export(void *, uint32_t *, float *, float *, int *);
void *mkwlo_gp12_kart(void *, int);
void mkw_sim_chaos_speed_scale(void *, float);
void mkw_sim_chaos_lateral(void *, float);
void *mkwlo_open(const char *, int, int);
void mkwlo_close(void *);
void *mkwlo_kart_new(void *, const char *, uint32_t, uint32_t, uint32_t, int, uint32_t *);
void mkwlo_kart_free(void *);
void mkwlo_kart_step(void *, void *, int, int, int, int, uint32_t *);
void mkwlo_obs(void *, const uint32_t *, int, int, const int *, float *);
}
struct Courses {
    const Config &c;
    const char *root = getenv("MKW_DISC_DIR");
    std::map<int, void *> assets;
    explicit Courses(const Config &config) : c(config) {
        if (!root)
            throw runtime_error("use the blueshell launcher");
        for (int id : c.courses) {
            if (assets.count(id))
                continue;
            auto *ptr = (c.tier ? mkwlo_gp12_open : mkwlo_open)(root, id, 1);
            if (!ptr)
                throw runtime_error("cannot load course " + std::to_string(id));
            assets[id] = ptr;
        }
    }
    ~Courses() {
        for (auto entry : assets)
            (c.tier ? mkwlo_gp12_close : mkwlo_close)(entry.second);
    }
};
struct Race {
    const Courses &bank;
    const Config &c;
    void *track = nullptr, *race = nullptr;
    int id, frame = 0, first = -1, mirror = 0;
    uint32_t seed;
    int active[12] = {}, prev[48] = {}, has[12] = {}, stall[12] = {};
    MkwRaw raw[12] = {};
    float flags[12][18] = {};
    std::mt19937 rng;
    explicit Race(const Courses &b) : bank(b), c(b.c) {}
    Race(const Race &) = delete;
    ~Race() {
        if (race)
            (c.tier ? mkwlo_gp12_race_free : mkwlo_kart_free)(race);
    }
    void start(int course, uint32_t s, bool train) {
        id = course;
        track = bank.assets.at(id);
        seed = s;
        rng.seed(s);
        mirror = train && c.mirror && (rng() & 1);
        std::fill_n(active, 12, 1);
        if (c.tier) {
            uint32_t v[36];
            for (int i = 0; i < 12; i++) {
                v[3 * i] = c.driver;
                v[3 * i + 1] = c.vehicle;
                v[3 * i + 2] = c.drift;
            }
            race = mkwlo_gp12_race_new(track, bank.root, v, c.tier, 4, s);
            if (race)
                refresh();
        } else
            race = mkwlo_kart_new(track, bank.root, c.driver, c.vehicle, c.drift, 172, raw[0].w);
        if (!race)
            throw runtime_error("failed to initialize race");
    }
    void refresh() { mkwlo_gp12_race_export(race, raw[0].w, flags[0], nullptr, nullptr); }
    void observe(float *out) const {
        if (c.tier)
            mkwlo_gp12_race_obs(track, race, mirror, has, prev, out);
        else
            mkwlo_obs(track, raw[0].w, mirror, has[0], prev, out);
    }
    float unit() { return std::generate_canonical<float, 24>(rng); }
    void perturb(int p, int *drive) {
        if (raw[p].w[MKW_F_STAGE] != 2 || !active[p])
            return;
        if (stall[p] == 0 && unit() < c.chaos / 600) {
            auto *k = mkwlo_gp12_kart(race, p);
            switch (rng() % 3) {
            case 0:
                mkw_sim_chaos_speed_scale(k, .7f - .4f * unit());
                break;
            case 1:
                mkw_sim_chaos_lateral(k, (rng() & 1 ? 1 : -1) * (10 + 15 * unit()));
                break;
            default:
                stall[p] = 15;
            }
        }
        if (stall[p] > 0) {
            --stall[p];
            drive[p] = 0;
        }
    }
    // Same dense driving and defensive bonuses as the six-button curriculum.
    float reward(int p, const MkwRaw &before, const float *prior, bool finish) const {
        auto &now = raw[p];
        auto f = flags[p];
        float d = mkwo_f(&now, MKW_F_RACE_COMPLETION) - mkwo_f(&before, MKW_F_RACE_COMPLETION);
        float r = 100 * std::clamp(d, -.5f, .5f) - .03f;
        if (now.w[MKW_F_STATE0] & 64)
            r -= .2f;
        if (mkwo_f(&now, MKW_F_KCL_SPEED_FACTOR) < .9f)
            r -= .05f;
        if (before.w[MKW_F_STAGE] == 1 && now.w[MKW_F_STAGE] == 2) {
            float boost = mkwo_f(&before, MKW_F_START_BOOST_CHARGE);
            if (boost >= .85f && boost <= .95f)
                r += 5;
        }
        if ((~before.w[MKW_F_STATE1] & now.w[MKW_F_STATE1]) & (1u << 18))
            r -= 5;
        if (c.tier) {
            r += 1.5f * (prior[0] - f[0]) + 5 * (f[11] - prior[11]) + 10 * (f[16] - prior[16]) +
                 15 * (f[17] - prior[17]);
            static constexpr int points[] = {15, 12, 10, 8, 7, 6, 5, 4, 3, 2, 1, 0};
            if (finish)
                r += 200.f * points[std::clamp(int(f[0]), 1, 12) - 1] / 15;
        }
        return .1f * (r + (finish ? 100 : 0));
    }
    bool step(const int *actions, float *rewards, bool train) {
        MkwRaw before[12];
        float prior[12][18];
        int drive[12];
        memcpy(before, raw, sizeof raw);
        memcpy(prior, flags, sizeof flags);
        for (int p = 0; p < c.players(); p++) {
            const int *a = actions + 4 * p;
            std::copy_n(a, 4, prev + 4 * p);
            if (mirror)
                prev[p * 4] = 14 - a[0];
            has[p] = 1;
            drive[p] = active[p];
            if (train && c.tier && c.chaos > 0)
                perturb(p, drive);
        }
        if (c.tier) {
            mkwlo_gp12_race_step(track, race, prev, drive);
            refresh();
        } else
            mkwlo_kart_step(track, race, prev[0], prev[1], prev[2], prev[3], raw[0].w);
        ++frame;
        int remaining = 0;
        for (int p = 0; p < c.players(); p++) {
            bool fin = c.tier ? flags[p][1] != 0 : mkwo_hi(raw + p, MKW_F_LAP_WORD) >= 4;
            rewards[p] = active[p] ? reward(p, before[p], prior[p], fin) : 0;
            if (fin) {
                active[p] = 0;
                if (first < 0)
                    first = frame;
            }
            remaining += active[p];
        }
        return remaining == 0 || frame >= c.frames || (first >= 0 && frame - first >= c.tail);
    }
};
