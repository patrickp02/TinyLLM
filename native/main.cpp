#include "engine.h"
#include <chrono>
#include <iostream>
#include <iomanip>
#include <numeric>
#include <random>
#ifdef __linux__
#include <sys/resource.h>
#endif

using Clock = std::chrono::steady_clock;
const std::string system_text = "You are a helpful assistant. Give short, clear answers.";
const std::array<std::string, 8> prompts = {
    "How are you today?", "What color is a ripe banana?",
    "Give me three ways to keep a houseplant healthy.", "Explain why the sky is blue in simple words.",
    "Write a short story about a dog named Milo.", "How do I make scrambled eggs?",
    "What is the difference between a river and a lake?", "Count from one to ten."
};

struct Options {
    int tokens = 160, threads = 1, batch = 1, repeats = 3, top_k = 40;
    float temperature = 0.7f, top_p = 0.9f;
    bool bench = false, check = false, encode = false, one_shot = false;
    std::string prompt, system = system_text, path = "tinyllm.bin";
    std::vector<std::string> requests;
};

Options parse(int argc, char** argv) {
    Options opt;
    bool explicit_length = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (++i == argc) throw std::runtime_error("Missing value for " + arg);
            return argv[i];
        };
        if (arg == "--bench") opt.bench = true;
        else if (arg == "--check") opt.check = true;
        else if (arg == "--encode") { opt.encode = true; opt.prompt = value(); }
        else if (arg == "--prompt") {
            opt.one_shot = true;
            opt.prompt = value();
            opt.requests.push_back(opt.prompt);
        }
        else if (arg == "--system") opt.system = value();
        else if (arg == "--model") opt.path = value();
        else if (arg == "--threads") opt.threads = std::stoi(value());
        else if (arg == "--batch") opt.batch = std::stoi(value());
        else if (arg == "--repeats") opt.repeats = std::stoi(value());
        else if (arg == "--temperature") opt.temperature = std::stof(value());
        else if (arg == "--top-k") opt.top_k = std::stoi(value());
        else if (arg == "--top-p") opt.top_p = std::stof(value());
        else if (arg == "--tokens" || arg == "--max-new-tokens") {
            opt.tokens = std::stoi(value());
            explicit_length = true;
        } else throw std::runtime_error("Unknown option " + arg);
    }
    if (opt.requests.size() > 1 && opt.requests.size() != 2 && opt.requests.size() != 4)
        throw std::runtime_error("Supply 1, 2 or 4 prompts");
    if (opt.bench && !explicit_length) opt.tokens = 32;
    if (opt.tokens < 1 || opt.tokens >= context || opt.repeats < 1 ||
        opt.threads < 1 || opt.threads > 4 || (opt.batch != 1 && opt.batch != 2 && opt.batch != 4)
        || opt.top_k < 0 || !std::isfinite(opt.temperature) || opt.temperature < 0 ||
        !(opt.top_p > 0 && opt.top_p <= 1)) throw std::runtime_error("Invalid inference settings");
    return opt;
}

int greedy(float* logits) {
    for (int i : {0, 1, 3, 4, 5}) logits[i] = -INFINITY;
    return static_cast<int>(std::max_element(logits, logits+vocab) - logits);
}

int sample(float* logits, const Options& opt, std::mt19937& rng) {
    int best = greedy(logits);
    if (opt.temperature == 0) return best;
    std::array<int, vocab> ids;
    std::iota(ids.begin(), ids.end(), 0);
    int k = opt.top_k ? std::min(opt.top_k, vocab) : vocab;
    std::partial_sort(ids.begin(), ids.begin()+k, ids.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    std::array<double, vocab> weights;
    double sum = 0;
    for (int i = 0; i < k; ++i) {
        weights[i] = std::exp((logits[ids[i]] - logits[best]) / opt.temperature);
        sum += weights[i];
    }
    int keep = 0;
    double mass = 0;
    while (keep < k && mass < opt.top_p * sum) mass += weights[keep++];
    return ids[std::discrete_distribution<int>(weights.begin(), weights.begin()+keep)(rng)];
}

Tokens initial(const Tokenizer& tok, const std::string& system) {
    Tokens ids{1};
    if (!system.empty()) tok.message(ids, 3, system);
    return ids;
}

Tokens question(const Tokenizer& tok, const std::string& s) {
    Tokens ids;
    tok.message(ids, 4, s);
    ids.push_back(5);
    return ids;
}

void chat(Engine& engine, const Options& opt) {
    const auto& tok = engine.model.tokenizer;
    const Tokens prefix = initial(tok, opt.system);
    std::vector<Tokens> history;
    Session session;
    Session* ptr = &session;
    std::mt19937 rng(std::random_device{}());
    std::string message = opt.prompt;
    while (true) {
        if (!opt.one_shot) {
            std::cout << "You: " << std::flush;
            if (!std::getline(std::cin, message) || message == "/quit") return;
            if (message == "/reset") { history.clear(); session.length = 0; continue; }
            if (message.empty()) continue;
        }
        Tokens turn = question(tok, message);
        if (prefix.size() + turn.size() + opt.tokens > context) {
            if (opt.one_shot) throw std::runtime_error("Prompt exceeds context");
            std::cerr << "Shorten the message or reduce the reply limit.\n";
            continue;
        }
        size_t length = prefix.size() + turn.size() + opt.tokens;
        for (auto& old : history) length += old.size();
        while (length > context) {
            length -= history.front().size();
            history.erase(history.begin());
            session.length = 0;
        }
        Tokens ids = prefix;
        for (auto& old : history) ids.insert(ids.end(), old.begin(), old.end());
        ids.insert(ids.end(), turn.begin(), turn.end());
        // The existing cache is the exact prefix of these token IDs. The final
        // sampled token and the turn terminator may still need to be processed.
        engine.prefill(session, ids, session.length);
        int token = ids.back();
        std::cout << "Assistant: " << std::flush;
        for (int i = 0; i < opt.tokens; ++i) {
            engine.step<1>(&ptr, &token, true);
            token = sample(engine.logits, opt, rng);
            if (token == 2 || token == 6) break;
            turn.push_back(token);
            std::cout << tok.pieces[token] << std::flush;
        }
        std::cout << '\n';
        turn.push_back(6);
        history.push_back(std::move(turn));
        if (opt.one_shot) return;
    }
}

template<int N>
void answer_batch(Engine& engine, const Options& opt) {
    const auto& tok = engine.model.tokenizer;
    std::array<Session, N> sessions;
    Session* pointers[N];
    int ids[N];
    bool done[N] = {};
    std::array<std::string, N> replies;
    std::mt19937 rng(std::random_device{}());
    for (int n = 0; n < N; ++n) {
        auto input = initial(tok, opt.system);
        auto turn = question(tok, opt.requests[n]);
        input.insert(input.end(), turn.begin(), turn.end());
        if (input.size() + opt.tokens > context) throw std::runtime_error("Prompt exceeds context");
        pointers[n] = &sessions[n];
        engine.prefill(sessions[n], input);
        ids[n] = input.back();
    }
    int remaining = N;
    for (int t = 0; t < opt.tokens && remaining; ++t) {
        engine.step<N>(pointers, ids, true);
        for (int n = 0; n < N; ++n) {
            if (done[n]) continue;
            ids[n] = sample(engine.logits+n*vocab, opt, rng);
            if (ids[n] == 2 || ids[n] == 6) {
                done[n] = true;
                --remaining;
            } else {
                replies[n] += tok.pieces[ids[n]];
            }
        }
    }
    for (int n = 0; n < N; ++n) std::cout << opt.requests[n] << "\n  " << replies[n] << '\n';
}

double median(std::vector<double> times) {
    std::sort(times.begin(), times.end());
    return (times[times.size()/2] + times[(times.size()-1)/2]) * 0.5;
}

template<int N>
void benchmark(Engine& engine, const Options& opt) {
    const auto& tok = engine.model.tokenizer;
    std::array<Tokens, 8> inputs, replies;
    std::array<Session, N> sessions;
    Session* pointers[N];
    for (int i = 0; i < N; ++i) pointers[i] = &sessions[i];
    for (int i = 0; i < 8; ++i) {
        inputs[i] = initial(tok, system_text);
        auto turn = question(tok, prompts[i]);
        inputs[i].insert(inputs[i].end(), turn.begin(), turn.end());
        if (inputs[i].size() + opt.tokens > context) throw std::runtime_error("Benchmark exceeds context");
    }
    int ids[N] = {};
    engine.step<N>(pointers, ids, true);
    std::vector<double> rounds, first, decode;
    for (int trial = 0; trial < opt.repeats; ++trial) {
        double elapsed = 0, decoding = 0;
        for (int i = 0; i < 8; i += N) {
            auto start = Clock::now();
            for (int n = 0; n < N; ++n) {
                sessions[n].length = 0;
                engine.prefill(sessions[n], inputs[i+n]);
                ids[n] = inputs[i+n].back();
            }
            auto first_token = start;
            for (int t = 0; t < opt.tokens; ++t) {
                engine.step<N>(pointers, ids, true);
                for (int n = 0; n < N; ++n) {
                    ids[n] = greedy(engine.logits+n*vocab);
                    if (trial == 0) replies[i+n].push_back(ids[n]);
                    else if (ids[n] != replies[i+n][t]) throw std::runtime_error("Inconsistent greedy tokens");
                }
                if (!t) first_token = Clock::now();
            }
            auto finish = Clock::now();
            first.push_back(std::chrono::duration<double, std::milli>(first_token-start).count());
            decoding += std::chrono::duration<double>(finish-first_token).count();
            elapsed += std::chrono::duration<double>(finish-start).count();
        }
        rounds.push_back(elapsed);
        decode.push_back(decoding);
        std::cout << "Round " << trial+1 << "  " << elapsed << " s\n" << std::flush;
    }
    for (int i = 0; i < 8; ++i) {
        std::cout << prompts[i] << "\n  ";
        for (int id : replies[i]) {
            if (id == 6 || id == 2) break;
            std::cout << tok.pieces[id];
        }
        std::cout << "\n";
    }
    const double rate = 8.0*opt.tokens/median(rounds);
    std::cout << "batch=" << N << " threads=" << opt.threads
              << " aggregate_tok_s=" << rate << " per_stream_tok_s=" << rate/N
              << " median_first_token_ms=" << median(first);
    if (opt.tokens > 1) std::cout << " decode_only_tok_s=" << 8.0*(opt.tokens-1)/median(decode);
#ifdef __linux__
    rusage usage{};
    if (!getrusage(RUSAGE_SELF, &usage)) std::cout << " peak_rss_mib=" << usage.ru_maxrss / 1024.0;
#endif
    std::cout << '\n';
}

void check(Engine& engine) {
    File reference("reference.bin");
    Reader reader{reference};
    unsigned count = reader.number();
    if (count < 4 || count > context) throw std::runtime_error("Invalid reference");
    auto ids = reader.take<int>(count);
    Tokens prompt{1};
    engine.model.tokenizer.message(prompt, 4, "Hello!");
    prompt.push_back(5);
    if (prompt.size() != count || !std::equal(prompt.begin(), prompt.end(), ids))
        throw std::runtime_error("Tokenizer mismatch");
    Session session;
    Session* ptr = &session;
    double minimum = 1;
    std::vector<float> sequential;
    for (unsigned i = 0; i < count; ++i) {
        engine.step<1>(&ptr, ids+i, true);
        sequential.insert(sequential.end(), engine.logits, engine.logits+vocab);
        const auto* expected = reader.take<float>(vocab);
        double dot = 0, a = 0, b = 0;
        for (int j = 0; j < vocab; ++j) {
            dot += expected[j] * engine.logits[j];
            a += expected[j] * expected[j];
            b += engine.logits[j] * engine.logits[j];
        }
        double cosine = dot / std::sqrt(a*b);
        if (!(cosine > 0.98)) throw std::runtime_error("Reference logits failed, cosine " + std::to_string(cosine));
        minimum = std::min(minimum, cosine);
    }
    std::array<Session, 4> sessions;
    Session* batch[4];
    int last[4];
    for (int n = 0; n < 4; ++n) {
        batch[n] = &sessions[n];
        Tokens prefix(ids, ids+count-n);
        engine.prefill(sessions[n], prefix);
        last[n] = prefix.back();
    }
    engine.step<4>(batch, last, true);
    for (int n = 0; n < 4; ++n)
        if (std::memcmp(engine.logits+n*vocab, sequential.data()+(count-n-1)*vocab, vocab*sizeof(float)))
            throw std::runtime_error("Batched and sequential logits differ");
    std::cout << std::setprecision(8) << "Reference minimum logit cosine " << minimum
              << ", four independent KV caches match sequential logits exactly.\n";
}

int main(int argc, char** argv) {
    try {
        auto opt = parse(argc, argv);
        File file(opt.path.c_str());
        Reader reader{file};
        auto model = std::make_unique<Model>(reader);
        auto engine = std::make_unique<Engine>(*model, opt.threads);
        std::cout << std::fixed << std::setprecision(2);
        if (opt.encode) {
            for (int id : model->tokenizer.encode(opt.prompt)) std::cout << id << ' ';
            std::cout << '\n';
        } else if (opt.check) check(*engine);
        else if (opt.bench) {
            if (opt.batch == 4) benchmark<4>(*engine, opt);
            else if (opt.batch == 2) benchmark<2>(*engine, opt);
            else benchmark<1>(*engine, opt);
        } else if (opt.requests.size() == 2) answer_batch<2>(*engine, opt);
        else if (opt.requests.size() == 4) answer_batch<4>(*engine, opt);
        else chat(*engine, opt);
    } catch (const std::exception& e) {
        std::cerr << "TinyLLM: " << e.what() << '\n';
        return 1;
    }
}
