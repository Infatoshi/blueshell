#include "env.hpp"
#include "policy.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <omp.h>
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

vector<float> model(const Config &c, const char *path) {
    vector<float> w(c.count());
    if (path) {
        const auto bytes = fs::file_size(path);
        // Expanding a five-button decoder inserts a zero row after A+L.
        bool expand = c.buttons == 6 && bytes == (w.size() - c.hidden) * 4;
        if (!expand && bytes != w.size() * 4)
            throw runtime_error("checkpoint does not match config shape");
        std::ifstream f(path, std::ios::binary);
        if (!f.read((char *)w.data(), bytes))
            throw runtime_error("short checkpoint");
        if (expand) {
            auto pos = w.begin() + (c.obs() + 35) * c.hidden;
            std::move_backward(pos, w.end() - c.hidden, w.end());
            std::fill_n(pos, c.hidden, 0.f);
            printf("Expanded five-button checkpoint with a zero-initialized sixth button.\n");
        }
        for (float x : w)
            if (!std::isfinite(x))
                throw runtime_error("nonfinite checkpoint");
    } else {
        std::mt19937 gen(c.seed);
        size_t offset = 0;
        auto init = [&](int in, int out, float scale) {
            std::normal_distribution<float> d(0, scale / std::sqrt(float(in)));
            for (int i = 0; i < in * out; i++)
                w[offset++] = d(gen);
        };
        init(c.obs(), c.hidden, 1);
        init(c.hidden, c.outputs(), .1);
        for (int l = 0; l < c.layers; l++)
            init(c.hidden, 3 * c.hidden, 1);
    }
    return w;
}
void save(const fs::path &path, const vector<float> &w) {
    auto tmp = path.string() + ".tmp";
    std::ofstream f(tmp, std::ios::binary);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    for (float x : w)
        if (!std::isfinite(x))
            throw runtime_error("nonfinite weights");
    f.write((const char *)w.data(), w.size() * 4);
    f.close();
    fs::rename(tmp, path);
}
float choose(const Config &c, const float *logits, int *actions, std::mt19937 *rng) {
    float lp = 0;
    for (int width : {15, 15, c.buttons, 3}) {
        int a = int(std::max_element(logits, logits + width) - logits);
        float m = logits[a], sum = 0, p[15];
        for (int k = 0; k < width; k++) {
            p[k] = expf(logits[k] - m);
            sum += p[k];
        }
        if (!std::isfinite(sum))
            throw runtime_error("invalid logits");
        if (rng) {
            float r = std::generate_canonical<float, 24>(*rng) * sum;
            a = 0;
            while (a + 1 < width && r >= p[a]) {
                r -= p[a];
                ++a;
            }
        }
        lp += logits[a] - m - logf(sum);
        *actions++ = a;
        logits += width;
    }
    return lp;
}

void train(const Config &c, const char *config, const fs::path &dir, const char *init) {
    auto start = Clock::now();
    auto w = model(c, init);
    if (!fs::create_directories(dir))
        throw runtime_error("use a new run directory");
    fs::copy_file(config, dir / "config.yaml");
    Courses bank(c);
    const int P = c.players(), B = c.races * P, T = c.horizon, N = B * T, O = c.outputs();
    Policy pol(B, T, c.obs(), c.hidden, c.layers, O, w);
    vector<std::unique_ptr<Race>> races(c.races);
    vector<int> episodes(c.races), actions(N * 4);
    vector<float> obs(B * c.obs()), mask(B, 1), pred(B * O), lp(N), v(N + B), adv(N), ret(N), r(N), done(N);
    auto reset = [&](int i) {
        auto &race = races[i];
        race = std::make_unique<Race>(bank);
        int ep = episodes[i]++;
        race->start(c.courses[(i + ep) % c.courses.size()], c.seed + i * 7919u + ep * 104729u, true);
    };
    for (int i = 0; i < c.races; i++)
        reset(i);
    std::mt19937 gen(c.seed);
    printf("setup_s=%.4f agents=%d horizon=%d parameters=%zu\n", elapsed(start), B, T, w.size());
    auto observe = [&]() {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < c.races; i++)
            races[i]->observe(obs.data() + i * P * c.obs());
    };
    for (int u = 1; u <= c.updates; u++) {
        auto begin = Clock::now();
        double host = 0, infer = 0;
        int ends = 0;
        for (int t = 0; t < T; t++) {
            auto a = Clock::now();
            observe();
            host += elapsed(a);
            a = Clock::now();
            pol.step(t, obs.data(), mask.data(), pred.data());
            infer += elapsed(a);
            a = Clock::now();
            for (int b = 0; b < B; b++) {
                int k = t * B + b;
                v[k] = pred[b * O + O - 1];
                lp[k] = choose(c, pred.data() + b * O, actions.data() + 4 * k, &gen);
            }
#pragma omp parallel for schedule(static)
            for (int i = 0; i < c.races; i++) {
                int k = t * B + i * P;
                bool end = races[i]->step(actions.data() + 4 * k, r.data() + k, true);
                std::fill_n(done.data() + k, P, float(end));
                std::fill_n(mask.data() + i * P, P, float(end));
            }
            for (int i = 0; i < c.races; i++)
                if (mask[i * P]) {
                    reset(i);
                    ends++;
                }
            host += elapsed(a);
        }
        observe();
        pol.bootstrap(obs.data(), mask.data(), pred.data());
        for (int i = 0; i < B; i++) {
            v[N + i] = pred[i * O + O - 1];
            float gae = 0;
            for (int k = N - B + i; k >= 0; k -= B) {
                gae = r[k] - v[k] + (1 - done[k]) * c.gamma * (v[k + B] + c.lambda * gae);
                adv[k] = gae;
                ret[k] = gae + v[k];
            }
        }
        double mean = std::accumulate(adv.begin(), adv.end(), 0.) / N, var = 0;
        for (float x : adv)
            var += (x - mean) * (x - mean);
        for (float &x : adv)
            x = (x - mean) / sqrt(var / N + 1e-8);
        auto a = Clock::now();
        pol.learn(actions.data(), lp.data(), adv.data(), ret.data(), c.lr, c.clip, c.entropy, c.epochs);
        double learn = elapsed(a);
        a = Clock::now();
        pol.weights(w.data());
        save(dir / "model.bin", w);
        double checkpoint = elapsed(a);
        printf("update=%d steps=%lld races_ended=%d mean_reward=%.7f host_s=%.4f inference_s=%.4f "
               "learn_s=%.4f save_s=%.4f total_s=%.4f\n",
               u, 1LL * u * N, ends, std::accumulate(r.begin(), r.end(), 0.) / N, host, infer, learn,
               checkpoint, elapsed(begin));
        fflush(stdout);
    }
}

// A recording contains the physical action choices and every resulting raw
// word, so replay is independent of the checkpoint and the CUDA device.
void evaluate(const Config &c, const char *weights, const fs::path &path, const char *tape = nullptr) {
    bool recording = weights != nullptr;
    std::ofstream pads;
    if (tape) {
        if (c.tier != 2 || c.courses.size() != 1 || c.courses[0] != 8 || c.driver != 22 || c.vehicle != 23 ||
            c.drift != 0)
            throw runtime_error("Dolphin tape playback requires the configs/luigi.yaml race settings");
        pads.exceptions(std::ios::badbit | std::ios::failbit);
        pads.open(tape);
    }
    Courses bank(c);
    int P = c.players(), O = c.outputs();
    std::unique_ptr<Policy> policy;
    std::fstream file;
    file.exceptions(std::ios::badbit | std::ios::failbit);
    if (recording) {
        if (fs::exists(path))
            throw runtime_error("recording already exists");
        policy = std::make_unique<Policy>(P, 1, c.obs(), c.hidden, c.layers, O, model(c, weights));
        file.open(path, std::ios::binary | std::ios::out);
    } else
        file.open(path, std::ios::binary | std::ios::in);
    int frame = 0, course = -1;
    auto compare = [&](const void *buf, size_t size) {
        if (recording)
            file.write((const char *)buf, size);
        else {
            std::array<char, 4096> ref;
            if (size > ref.size())
                throw runtime_error("invalid record width");
            file.read(ref.data(), size);
            if (memcmp(buf, ref.data(), size))
                throw runtime_error("replay mismatch course=" + std::to_string(course) +
                                    " frame=" + std::to_string(frame));
        }
    };
    int header[] = {0x42535231, c.tier, c.driver,  c.vehicle, c.drift,
                    c.frames,   c.tail, c.buttons, c.seed,    int(c.courses.size())};
    compare(header, sizeof header);
    vector<float> obs(P * c.obs()), mask(P), out(P * O), rewards(P);
    vector<int> act(4 * P);
    size_t total = 0;
    for (int id : c.courses) {
        course = id;
        frame = 0;
        compare(&course, sizeof course);
        Race race(bank);
        race.start(course, c.seed, false);
        float score = 0;
        bool end = false;
        while (!end) {
            ++frame;
            if (recording) {
                race.observe(obs.data());
                std::fill(mask.begin(), mask.end(), float(frame == 1));
                policy->step(0, obs.data(), mask.data(), out.data());
                for (int p = 0; p < P; p++)
                    choose(c, out.data() + p * O, act.data() + p * 4, nullptr);
                file.write((char *)act.data(), act.size() * sizeof(int));
            } else {
                file.read((char *)act.data(), act.size() * sizeof(int));
                int limits[] = {15, 15, c.buttons, 3};
                for (int k = 0; k < 4 * P; k++)
                    if (act[k] < 0 || act[k] >= limits[k % 4])
                        throw runtime_error("invalid recorded action");
            }
            if (tape && race.active[0]) {
                auto pad = mkw_factored_pad(act[0], act[1], act[2], act[3]);
                pads << race.raw[0].w[MKW_F_RACE_TIMER] << " " << std::hex << pad.button << std::dec << " "
                     << int(pad.stick_x) << " " << int(pad.stick_y) << "\n";
            }
            end = race.step(act.data(), rewards.data(), false);
            score += rewards[0];
            compare(race.raw, P * sizeof(MkwRaw));
            if (c.tier)
                compare(race.flags, sizeof race.flags);
        }
        total += frame;
        printf("course=%d frames=%d player0_finish=%d rank=%d lap=%d progress=%.6f reward=%.4f "
               "finishers=%d/%d\n",
               id, frame, !race.active[0], c.tier ? int(race.flags[0][0]) : 1,
               mkwo_hi(race.raw, MKW_F_LAP_WORD), mkwo_f(race.raw, MKW_F_RACE_COMPLETION), score,
               P - std::accumulate(race.active, race.active + P, 0), P);
    }
    if (!recording && file.peek() != EOF)
        throw runtime_error("trailing recording data");
    file.close();
    if (tape)
        pads.close();
    printf("%s courses=%zu frames=%zu\n", recording ? "RECORDED" : "REPLAY EXACT", c.courses.size(), total);
}
int main(int argc, char **argv) {
    try {
        if (argc < 4)
            throw runtime_error("see blueshell --help");
        string cmd = argv[1];
        Config c(argv[2]);
        omp_set_num_threads(c.threads);
        if (cmd == "train" && (argc == 4 || argc == 5))
            train(c, argv[2], argv[3], argc == 5 ? argv[4] : nullptr);
        else if (cmd == "score" && argc == 5)
            evaluate(c, argv[3], argv[4]);
        else if (cmd == "replay" && (argc == 4 || argc == 5))
            evaluate(c, nullptr, argv[3], argc == 5 ? argv[4] : nullptr);
        else
            throw runtime_error("see blueshell --help");
    } catch (const std::exception &e) {
        fprintf(stderr, "blueshell: %s\n", e.what());
        return 1;
    }
}
