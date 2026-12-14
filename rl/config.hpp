#pragma once
#include <yaml.h>
#include <map>
#include <set>
#include <string>
#include <vector>
#include <stdexcept>
#include <cmath>
#include <cstdio>
#include <memory>
using std::runtime_error;
using std::string;
using std::vector;

struct Config {
    int tier = 2, driver = 22, vehicle = 23, drift = 0, frames = 13200, tail = 900, seed = 101;
    int races = 4, threads = 4, horizon = 32, updates = 1, epochs = 2, hidden = 512, layers = 2, buttons = 6;
    float lr = .0003, gamma = .998, lambda = .95, clip = .2, entropy = .003, chaos = 0;
    int mirror = 0;
    vector<int> courses;
    int obs() const { return tier ? 290 : 248; }
    int players() const { return tier ? 12 : 1; }
    int outputs() const { return 34 + buttons; }
    size_t count() const { return size_t(hidden) * (obs() + outputs() + 3 * layers * hidden); }
    explicit Config(const string &path);
};

inline Config::Config(const string &path) {
    auto close = [](FILE *stream) { fclose(stream); };
    std::unique_ptr<FILE, decltype(close)> file(fopen(path.c_str(), "rb"), close);
    if (!file)
        throw runtime_error("cannot open " + path);
    yaml_parser_t p;
    if (!yaml_parser_initialize(&p))
        throw runtime_error("yaml init failed");
    struct Cleanup {
        yaml_parser_t *p;
        ~Cleanup() { yaml_parser_delete(p); }
    } cleanup{&p};
    yaml_parser_set_input_file(&p, file.get());
    // YAML_NO_EVENT asks for a key or the end of the current mapping.
    auto next = [&](yaml_event_type_t kind) {
        yaml_event_t e;
        if (!yaml_parser_parse(&p, &e))
            throw runtime_error(path + ": malformed YAML");
        auto type = e.type;
        string s;
        if (type == YAML_SCALAR_EVENT)
            s.assign((char *)e.data.scalar.value, e.data.scalar.length);
        yaml_event_delete(&e);
        if (type == YAML_MAPPING_END_EVENT && kind == YAML_NO_EVENT)
            return string();
        if (type != (kind == YAML_NO_EVENT ? YAML_SCALAR_EVENT : kind) ||
            (type == YAML_SCALAR_EVENT && s.empty()))
            throw runtime_error(path + ": expected a two-level mapping of scalar values");
        return s;
    };
    std::map<string, int *> integers = {
        {"sim.tier", &tier},          {"sim.driver", &driver},     {"sim.vehicle", &vehicle},
        {"sim.drift", &drift},        {"sim.frames", &frames},     {"sim.tail", &tail},
        {"sim.mirror", &mirror},      {"policy.hidden", &hidden},  {"policy.layers", &layers},
        {"policy.buttons", &buttons}, {"train.races", &races},     {"train.threads", &threads},
        {"train.horizon", &horizon},  {"train.updates", &updates}, {"train.seed", &seed},
        {"train.epochs", &epochs}};
    std::map<string, float *> reals = {{"train.lr", &lr},           {"train.gamma", &gamma},
                                       {"train.lambda", &lambda},   {"train.clip", &clip},
                                       {"train.entropy", &entropy}, {"sim.chaos", &chaos}};
    auto integer = [](const string &s) {
        size_t n;
        int v = std::stoi(s, &n);
        if (n != s.size())
            throw runtime_error("invalid integer " + s);
        return v;
    };
    std::set<string> seen;
    next(YAML_STREAM_START_EVENT);
    next(YAML_DOCUMENT_START_EVENT);
    next(YAML_MAPPING_START_EVENT);
    for (;;) {
        auto section = next(YAML_NO_EVENT);
        if (section.empty())
            break;
        if ((section != "sim" && section != "policy" && section != "train") || !seen.insert(section).second)
            throw runtime_error("unknown or duplicate section " + section);
        next(YAML_MAPPING_START_EVENT);
        for (;;) {
            auto key = next(YAML_NO_EVENT);
            if (key.empty())
                break;
            key = section + "." + key;
            if (!seen.insert(key).second)
                throw runtime_error("duplicate " + key);
            auto s = next(YAML_SCALAR_EVENT);
            if (key == "sim.courses") {
                for (size_t i = 0;;) {
                    auto j = s.find(',', i);
                    int c = integer(s.substr(i, j - i));
                    if (c < 0 || c > 31 || courses.size() >= 32)
                        throw runtime_error("invalid course list");
                    courses.push_back(c);
                    if (j == string::npos)
                        break;
                    i = j + 1;
                }
            } else if (integers.count(key))
                *integers[key] = integer(s);
            else if (reals.count(key)) {
                size_t n;
                float f = std::stof(s, &n);
                if (!std::isfinite(f) || n != s.size())
                    throw runtime_error("invalid " + key);
                *reals[key] = f;
            } else
                throw runtime_error("unknown key " + key);
        }
    }
    next(YAML_DOCUMENT_END_EVENT);
    next(YAML_STREAM_END_EVENT);
    if (courses.empty() || tier < 0 || tier > 2 || driver < 0 || driver >= 24 || vehicle < 0 ||
        vehicle >= 36 || drift < 0 || drift > 1 || frames < 1 || frames > 100000 || tail < 0 ||
        tail > 100000 || seed < 0 || mirror < 0 || mirror > 1 || chaos < 0 || chaos > 1 ||
        (!tier && chaos > 0) || threads < 1 || threads > 256 || races < 1 || races > 4096 || horizon < 1 ||
        horizon > 4096 || updates < 1 || updates > 10000000 || hidden < 8 || hidden > 1024 || layers < 1 ||
        layers > 4 || buttons < 5 || buttons > 6 || epochs < 1 || epochs > 32 || lr <= 0 || lr > 1 ||
        gamma < 0 || gamma > 1 || lambda < 0 || lambda > 1 || clip <= 0 || clip >= 1 || entropy < 0 ||
        entropy > 1 || (int64_t)races * players() * horizon * hidden > 300000000)
        throw runtime_error(path + ": missing courses or value outside supported range");
}
