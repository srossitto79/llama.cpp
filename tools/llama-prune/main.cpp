#include "dataset.h"
#include "hard-prune.h"

#include "chat.h"
#include "common.h"
#include "log.h"
#include "moe-prune.h"

#include "ggml-backend.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

namespace {

struct options {
    std::string command;
    std::string model;
    std::string dataset;
    std::string profile;
    std::string output;
    std::string output_dir;
    std::string importance_cache;
    std::string metric = "router-output";
    llama_prune_ppl_mask mask = llama_prune_ppl_mask::ASSISTANT;
    std::vector<double> ratios;
    double max_layer_ratio = 0.25;
    bool validate = false;
    double max_ppl_delta_percent = 5.0;
    int32_t seed = 42;
    int32_t n_ctx = 4096;
    int32_t n_batch = 512;
    int32_t n_ubatch = 512;
    int32_t n_threads = -1;
    int32_t dataset_threads = 0;
    int32_t n_gpu_layers = -1;
    bool evaluate_ratios = true;
};

struct route_layer_state {
    std::vector<int32_t> ids;
    std::vector<float> probabilities;
    int64_t n_used = 0;
    int64_t n_tokens = 0;
    bool pending = false; // routing of the current ubatch not yet added to the statistics
};

struct route_collector {
    int32_t n_expert = 0;
    bool collect_output_norm = false;
    common_moe_prune_stats stats;
    std::map<int32_t, route_layer_state> pending;
    uint64_t invalid_routing = 0;
    double entropy_sum = 0.0;
    uint64_t entropy_tokens = 0;
    std::map<int32_t, std::vector<bool>> disabled; // soft-pruned experts per layer
    uint64_t disabled_selected = 0;                // selections of a soft-pruned expert
};

struct evaluation_result {
    std::array<double, 4> nll = {};
    std::array<int64_t, 4> evaluated = {};
    int64_t total_tokens = 0;
    int64_t processed_tokens = 0;
    double elapsed_seconds = 0.0;
    double throughput = 0.0;
    double router_load_imbalance = 0.0;
    double router_entropy = 0.0;
    uint64_t invalid_routing = 0;

    double ppl(llama_prune_ppl_mask mask) const {
        const size_t i = (size_t) mask;
        return evaluated[i] == 0 ? INFINITY : std::exp(nll[i] / evaluated[i]);
    }
};

struct importance_cache_data {
    common_moe_prune_model_info model;
    common_moe_prune_stats stats;
    evaluation_result baseline;
    std::string dataset_hash;
    std::string metric;
    int32_t n_ctx = 0;
};

void usage() {
    std::cout <<
        "usage:\n"
        "  llama-prune analyze --model MODEL --dataset DATA --ratios RATIO,... --output-dir DIR [options]\n"
        "  llama-prune profiles --importance-cache CACHE --ratios RATIO,... --output-dir DIR [options]\n"
        "  llama-prune inspect --model MODEL --profile PROFILE\n"
        "  llama-prune hard --model MODEL --profile PROFILE --output MODEL [--dataset DATA] [--validate] [--max-ppl-delta-percent PCT]\n\n"
        "options:\n"
        "  --metric router-output\n"
        "  --ppl-mask all|assistant|reasoning|content\n"
        "  --max-layer-ratio RATIO\n"
        "  --validate                  fail `hard` if the hard-pruned perplexity delta exceeds --max-ppl-delta-percent (requires --dataset)\n"
        "  --max-ppl-delta-percent PCT maximum tolerated relative perplexity delta for --validate (default: 5.0)\n"
        "  --importance-cache FNAME\n"
        "  --evaluate | --no-evaluate  evaluate each generated ratio (default: evaluate)\n"
        "  --seed N\n"
        "  --ctx-size N --batch-size N --ubatch-size N\n"
        "  --threads N --dataset-threads N --n-gpu-layers N\n";
}

std::vector<double> parse_ratios(const std::string & value) {
    std::vector<double> result;
    std::stringstream stream(value);
    std::string item;
    while (std::getline(stream, item, ',')) {
        if (item.empty()) throw std::runtime_error("empty pruning ratio");
        size_t used = 0;
        double ratio = std::stod(item, &used);
        if (used != item.size()) throw std::runtime_error("invalid pruning ratio: " + item);
        result.push_back(ratio);
    }
    return result;
}

options parse_options(int argc, char ** argv) {
    if (argc < 2) throw std::runtime_error("missing subcommand");
    if (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h") {
        usage();
        std::exit(0);
    }
    options result;
    result.command = argv[1];
    if (result.command != "analyze" && result.command != "profiles" && result.command != "inspect" && result.command != "hard") {
        throw std::runtime_error("unknown subcommand: " + result.command);
    }
    auto value = [&](int & i) -> std::string {
        if (++i >= argc) throw std::runtime_error(std::string("missing value for ") + argv[i - 1]);
        return argv[i];
    };
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") { usage(); std::exit(0); }
        else if (arg == "--model" || arg == "-m") result.model = value(i);
        else if (arg == "--dataset") result.dataset = value(i);
        else if (arg == "--profile") result.profile = value(i);
        else if (arg == "--output") result.output = value(i);
        else if (arg == "--output-dir") result.output_dir = value(i);
        else if (arg == "--importance-cache") result.importance_cache = value(i);
        else if (arg == "--ratios") result.ratios = parse_ratios(value(i));
        else if (arg == "--metric") result.metric = value(i);
        else if (arg == "--ppl-mask") result.mask = llama_prune_ppl_mask_parse(value(i));
        else if (arg == "--max-layer-ratio") result.max_layer_ratio = std::stod(value(i));
        else if (arg == "--seed") result.seed = std::stoi(value(i));
        else if (arg == "--ctx-size") result.n_ctx = std::stoi(value(i));
        else if (arg == "--batch-size") result.n_batch = std::stoi(value(i));
        else if (arg == "--ubatch-size") result.n_ubatch = std::stoi(value(i));
        else if (arg == "--threads") result.n_threads = std::stoi(value(i));
        else if (arg == "--dataset-threads") result.dataset_threads = std::stoi(value(i));
        else if (arg == "--n-gpu-layers" || arg == "-ngl") result.n_gpu_layers = std::stoi(value(i));
        else if (arg == "--evaluate") result.evaluate_ratios = true;
        else if (arg == "--no-evaluate") result.evaluate_ratios = false;
        else if (arg == "--validate") result.validate = true;
        else if (arg == "--max-ppl-delta-percent") result.max_ppl_delta_percent = std::stod(value(i));
        else throw std::runtime_error("unknown option: " + arg);
    }
    if (result.command != "profiles" && result.model.empty()) throw std::runtime_error("--model is required");
    if (result.command == "analyze" && (result.dataset.empty() || result.ratios.empty() || result.output_dir.empty())) {
        throw std::runtime_error("analyze requires --dataset, --ratios, and --output-dir");
    }
    if (result.command == "profiles" && (result.importance_cache.empty() || result.ratios.empty() || result.output_dir.empty())) {
        throw std::runtime_error("profiles requires --importance-cache, --ratios, and --output-dir");
    }
    if ((result.command == "inspect" || result.command == "hard") && result.profile.empty()) throw std::runtime_error("--profile is required");
    if (result.command == "hard" && result.output.empty()) throw std::runtime_error("hard requires --output");
    if (result.command == "hard" && result.validate && result.dataset.empty()) throw std::runtime_error("hard --validate requires --dataset");
    if (result.max_ppl_delta_percent < 0.0) throw std::runtime_error("--max-ppl-delta-percent must be non-negative");
    if (result.metric != "router-output") throw std::runtime_error("unsupported importance metric: " + result.metric);
    if (result.n_ctx < 2 || result.n_batch < 1 || result.n_ubatch < 1) throw std::runtime_error("invalid context or batch size");
    if (result.dataset_threads < 0) throw std::runtime_error("dataset threads must be non-negative");
    return result;
}

common_params make_common_params(const options & opts) {
    common_params params;
    params.model.path = opts.model;
    params.n_ctx = opts.n_ctx;
    params.n_batch = opts.n_batch;
    params.n_ubatch = opts.n_ubatch;
    params.n_gpu_layers = opts.n_gpu_layers;
    params.cpuparams.n_threads = opts.n_threads;
    params.cpuparams_batch.n_threads = opts.n_threads;
    params.sampling.seed = opts.seed;
    params.warmup = false;
    return params;
}

int32_t tensor_layer(const char * name, const char * prefix) {
    int32_t layer = -1;
    std::string pattern = std::string(prefix) + "-%d";
    return sscanf(name, pattern.c_str(), &layer) == 1 ? layer : -1;
}

// Host copy of an intercepted tensor, read by element index in ne order. Some of them are strided
// views: ffn_moe_topk keeps the row stride of the full argsort (n_expert, not n_expert_used).
class tensor_reader {
public:
    explicit tensor_reader(ggml_tensor * tensor) : tensor(tensor), contiguous(ggml_is_contiguous(tensor)), data(ggml_nbytes(tensor)) {
        if (tensor->type != GGML_TYPE_F32 && tensor->type != GGML_TYPE_F16 && tensor->type != GGML_TYPE_BF16 && tensor->type != GGML_TYPE_I32) {
            throw std::runtime_error(std::string("unsupported calibration tensor type: ") + ggml_type_name(tensor->type));
        }
        if (ggml_backend_buffer_is_host(tensor->buffer)) {
            memcpy(data.data(), tensor->data, data.size());
        } else {
            ggml_backend_tensor_get(tensor, data.data(), 0, data.size());
        }
    }

    float f32(size_t index) const {
        const uint8_t * p = data.data() + offset(index);
        switch (tensor->type) {
            case GGML_TYPE_F16:  return ggml_fp16_to_fp32(*reinterpret_cast<const ggml_fp16_t *>(p));
            case GGML_TYPE_BF16: return ggml_bf16_to_fp32(*reinterpret_cast<const ggml_bf16_t *>(p));
            default:             return *reinterpret_cast<const float *>(p);
        }
    }

    int32_t i32(size_t index) const {
        return *reinterpret_cast<const int32_t *>(data.data() + offset(index));
    }

private:
    size_t offset(size_t index) const {
        if (contiguous) return index * ggml_type_size(tensor->type);
        size_t result = 0;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            result += (index % tensor->ne[d]) * tensor->nb[d];
            index /= tensor->ne[d];
        }
        return result;
    }

    const ggml_tensor * tensor;
    bool contiguous;
    std::vector<uint8_t> data;
};

// Collects REAP calibration statistics (arXiv:2510.13999) by intercepting, per MoE layer, through the
// ggml eval callback:
//
//   ffn_moe_topk-{il}     [n_expert_used, n_tokens]          I32 - selected experts
//   ffn_moe_weights*-{il} [1, n_expert_used, n_tokens]       F32 - gate weights g_j; the architecture decides
//                                                                  which of weights, _softmax, _norm and _scaled
//                                                                  exist, the last one computed is the applied one
//   ffn_moe_down-{il}     [n_embd, n_expert_used, n_tokens]  F32 - expert outputs f_j (pre-gate)
//
// The routing of a ubatch is added to the statistics when the next ubatch reaches the same layer,
// or at the end of the evaluation (route_flush_all).
//
// Interception scheme adapted from tools/expert-profile on the `feat/moe-expert-profiling`
// branch by Salvatore Rossitto; see common/moe-prune.cpp for full provenance.
constexpr std::array<const char *, 4> route_weight_names = {
    "ffn_moe_weights", "ffn_moe_weights_softmax", "ffn_moe_weights_norm", "ffn_moe_weights_scaled",
};

int32_t route_weight_layer(const std::string & name) {
    for (const char * prefix : route_weight_names) {
        const size_t n = strlen(prefix);
        if (name.size() > n + 1 && name.compare(0, n, prefix) == 0 && name[n] == '-') {
            return tensor_layer(name.c_str(), prefix);
        }
    }
    return -1;
}

void route_flush(route_collector & collector, int32_t layer, route_layer_state & state) {
    if (!state.pending) return;
    state.pending = false;
    if (state.probabilities.size() != state.ids.size()) return;
    auto & layer_stats = collector.stats[layer];
    if (layer_stats.empty()) layer_stats.resize(collector.n_expert);
    const auto disabled = collector.disabled.find(layer);
    for (int64_t token = 0; token < state.n_tokens; ++token) {
        double sum = 0.0;
        for (int64_t slot = 0; slot < state.n_used; ++slot) {
            const size_t index = token * state.n_used + slot;
            const int32_t expert = state.ids[index];
            const float probability = state.probabilities[index];
            if (expert < 0 || expert >= collector.n_expert || !std::isfinite(probability)) {
                ++collector.invalid_routing;
                continue;
            }
            if (disabled != collector.disabled.end() && disabled->second[expert]) {
                ++collector.disabled_selected;
            }
            ++layer_stats[expert].selection_count;
            layer_stats[expert].probability_sum += probability;
            sum += std::max(0.0f, probability);
        }
        if (sum > 0.0) {
            double entropy = 0.0;
            for (int64_t slot = 0; slot < state.n_used; ++slot) {
                const double p = std::max(0.0f, state.probabilities[token * state.n_used + slot]) / sum;
                if (p > 0.0) entropy -= p * std::log(p);
            }
            collector.entropy_sum += entropy;
            ++collector.entropy_tokens;
        }
    }
}

void route_flush_all(route_collector & collector) {
    for (auto & item : collector.pending) route_flush(collector, item.first, item.second);
}

void route_set_disabled(route_collector & collector, const common_moe_prune_profile & profile) {
    for (const auto & layer : profile.layers) {
        std::vector<bool> & disabled = collector.disabled[layer.first];
        disabled.assign(collector.n_expert, false);
        for (int32_t expert : layer.second.disabled_experts) disabled[expert] = true;
    }
}

bool route_callback(ggml_tensor * tensor, bool ask, void * user_data) {
    route_collector & collector = *static_cast<route_collector *>(user_data);
    const std::string name = tensor->name;
    const bool is_topk = name.rfind("ffn_moe_topk-", 0) == 0;
    const int32_t weight_layer = is_topk ? -1 : route_weight_layer(name);
    const bool is_down = collector.collect_output_norm && name.rfind("ffn_moe_down-", 0) == 0;
    if (ask) return is_topk || weight_layer >= 0 || is_down;
    if (!is_topk && weight_layer < 0 && !is_down) return true;

    if (is_topk) {
        const int32_t layer = tensor_layer(name.c_str(), "ffn_moe_topk");
        route_layer_state & state = collector.pending[layer];
        route_flush(collector, layer, state);
        state.n_used = tensor->ne[0];
        state.n_tokens = tensor->ne[1];
        const tensor_reader ids(tensor);
        state.ids.resize(state.n_used * state.n_tokens);
        for (size_t i = 0; i < state.ids.size(); ++i) state.ids[i] = ids.i32(i);
        state.probabilities.clear();
        state.pending = true;
        return true;
    }
    if (weight_layer >= 0) {
        route_layer_state & state = collector.pending[weight_layer];
        if (!state.pending || ggml_nelements(tensor) != (int64_t) state.ids.size()) return true;
        const tensor_reader weights(tensor);
        state.probabilities.resize(state.ids.size());
        for (size_t i = 0; i < state.probabilities.size(); ++i) state.probabilities[i] = weights.f32(i);
        return true;
    }

    const int32_t layer = tensor_layer(name.c_str(), "ffn_moe_down");
    route_layer_state & state = collector.pending[layer];
    if (!state.pending || state.probabilities.empty() || tensor->ne[1] != state.n_used || tensor->ne[2] != state.n_tokens) return true;
    const tensor_reader outputs(tensor);
    auto & layer_stats = collector.stats[layer];
    if (layer_stats.empty()) layer_stats.resize(collector.n_expert);
    for (int64_t token = 0; token < state.n_tokens; ++token) {
        for (int64_t slot = 0; slot < state.n_used; ++slot) {
            const size_t route_index = token * state.n_used + slot;
            const int32_t expert = state.ids[route_index];
            if (expert < 0 || expert >= collector.n_expert) continue;
            double sum_sq = 0.0;
            const size_t base = (token * state.n_used + slot) * tensor->ne[0];
            for (int64_t i = 0; i < tensor->ne[0]; ++i) {
                const double value = outputs.f32(base + i);
                sum_sq += value * value;
            }
            const double norm = std::sqrt(sum_sq);
            layer_stats[expert].output_norm_sum += norm;
            layer_stats[expert].weighted_output_sum += norm * state.probabilities[route_index];
        }
    }
    return true;
}

struct loaded_model {
    common_init_result_ptr init;
    llama_context_ptr context;
};

loaded_model load_model(const options & opts, route_collector * collector, const common_moe_prune_profile * profile) {
    common_params params = make_common_params(opts);
    if (collector != nullptr) {
        params.cb_eval = route_callback;
        params.cb_eval_user_data = collector;
    }
    loaded_model result;
    result.init = common_init_from_params(params, true);
    if (!result.init || result.init->model() == nullptr) throw std::runtime_error("failed to load model");
    if (profile != nullptr) common_moe_prune_profile_apply(result.init->model(), *profile);
    llama_context_params cparams = common_context_params_to_llama(params);
    result.context.reset(llama_init_from_model(result.init->model(), cparams));
    if (!result.context) throw std::runtime_error("failed to create model context");
    return result;
}

double token_nll(const float * logits, int32_t n_vocab, llama_token target) {
    float max_logit = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) max_logit = std::max(max_logit, logits[i]);
    double sum = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) sum += std::exp((double) logits[i] - max_logit);
    return -((double) logits[target] - max_logit - std::log(sum));
}

evaluation_result evaluate(
        llama_context * context,
        const llama_prune_dataset & dataset,
        route_collector & collector,
        const options & opts,
        const std::string & label) {
    evaluation_result result;
    result.total_tokens = dataset.total_tokens;
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(context)));
    const auto started = std::chrono::steady_clock::now();
    auto last_progress = started;
    common_batch batch(context);
    for (size_t record_index = 0; record_index < dataset.records.size(); ++record_index) {
        const llama_prune_dataset_record & record = dataset.records[record_index];
        for (size_t window_start = 0; window_start + 1 < record.tokens.size(); window_start += opts.n_ctx) {
            const size_t window_end = std::min(record.tokens.size(), window_start + (size_t) opts.n_ctx);
            llama_memory_clear(llama_get_memory(context), true);
            for (size_t batch_start = window_start; batch_start + 1 < window_end; batch_start += opts.n_batch) {
                const size_t batch_end = std::min(window_end - 1, batch_start + (size_t) opts.n_batch);
                batch.clear();
                std::vector<size_t> targets;
                for (size_t i = batch_start; i < batch_end; ++i) {
                    bool need_logits = false;
                    for (size_t mask = 0; mask < 4; ++mask) need_logits |= llama_prune_token_is_evaluated(record, i + 1, (llama_prune_ppl_mask) mask);
                    batch.add(record.tokens[i], (llama_pos) (i - window_start), 0, need_logits);
                    if (need_logits) targets.push_back(i + 1);
                }
                if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                    throw std::runtime_error("model evaluation failed at JSONL line " + std::to_string(record.line));
                }
                const float * logits = llama_get_logits(context);
                for (size_t output = 0; output < targets.size(); ++output) {
                    const size_t target_index = targets[output];
                    const double nll = token_nll(logits + output * n_vocab, n_vocab, record.tokens[target_index]);
                    for (size_t mask = 0; mask < 4; ++mask) {
                        if (llama_prune_token_is_evaluated(record, target_index, (llama_prune_ppl_mask) mask)) {
                            result.nll[mask] += nll;
                            ++result.evaluated[mask];
                        }
                    }
                }
                result.processed_tokens += batch.size();
                const auto now = std::chrono::steady_clock::now();
                if (now - last_progress >= std::chrono::seconds(5)) {
                    std::cerr << "llama-prune: " << label << ": record " << record_index + 1 << '/' << dataset.records.size()
                              << ", processed " << result.processed_tokens << " tokens\n";
                    last_progress = now;
                }
            }
        }
    }
    route_flush_all(collector);
    if (collector.disabled_selected > 0) {
        throw std::runtime_error(std::to_string(collector.disabled_selected) + " selections of soft-pruned experts: the " +
            "model's MoE graph does not apply the pruning mask (llm_graph_context::build_moe_ffn)");
    }
    result.elapsed_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    result.throughput = result.elapsed_seconds == 0.0 ? 0.0 : result.processed_tokens / result.elapsed_seconds;
    result.invalid_routing = collector.invalid_routing;
    result.router_entropy = collector.entropy_tokens == 0 ? 0.0 : collector.entropy_sum / collector.entropy_tokens;
    double imbalance_sum = 0.0;
    size_t imbalance_layers = 0;
    for (const auto & layer : collector.stats) {
        uint64_t total = 0;
        uint64_t maximum = 0;
        for (const auto & expert : layer.second) {
            total += expert.selection_count;
            maximum = std::max(maximum, expert.selection_count);
        }
        if (total > 0 && !layer.second.empty()) {
            imbalance_sum += maximum / ((double) total / layer.second.size());
            ++imbalance_layers;
        }
    }
    result.router_load_imbalance = imbalance_layers == 0 ? 0.0 : imbalance_sum / imbalance_layers;
    std::cerr << "llama-prune: " << label << " complete: " << result.processed_tokens << " tokens in "
              << result.elapsed_seconds << " seconds (" << result.throughput << " tokens/s)\n";
    return result;
}

json result_json(const evaluation_result & result, llama_prune_ppl_mask primary) {
    return {
        { "ppl", result.ppl(primary) },
        { "ppl_all", result.ppl(llama_prune_ppl_mask::ALL) },
        { "ppl_assistant", result.ppl(llama_prune_ppl_mask::ASSISTANT) },
        { "ppl_reasoning", result.ppl(llama_prune_ppl_mask::REASONING) },
        { "ppl_content", result.ppl(llama_prune_ppl_mask::CONTENT) },
        { "evaluated_token_count", result.evaluated[(size_t) primary] },
        { "total_token_count", result.total_tokens },
        { "elapsed_seconds", result.elapsed_seconds },
        { "prompt_tokens_per_second", result.throughput },
        { "router_load_imbalance", result.router_load_imbalance },
        { "router_entropy", result.router_entropy },
        { "invalid_routing_count", result.invalid_routing },
    };
}

json stats_json(const common_moe_prune_stats & stats) {
    json result = json::object();
    for (const auto & layer : stats) {
        json experts = json::array();
        for (const auto & expert : layer.second) {
            experts.push_back({
                { "selection_count", expert.selection_count },
                { "probability_sum", expert.probability_sum },
                { "output_norm_sum", expert.output_norm_sum },
                { "weighted_output_sum", expert.weighted_output_sum },
            });
        }
        result[std::to_string(layer.first)] = experts;
    }
    return result;
}

common_moe_prune_stats parse_stats(const json & value) {
    common_moe_prune_stats result;
    for (auto it = value.begin(); it != value.end(); ++it) {
        auto & experts = result[std::stoi(it.key())];
        for (const auto & item : it.value()) {
            experts.push_back({
                item.at("selection_count").get<uint64_t>(), item.at("probability_sum").get<double>(),
                item.at("output_norm_sum").get<double>(), item.at("weighted_output_sum").get<double>(),
            });
        }
    }
    return result;
}

// version 1 caches were written by a collector that misread the expert ids, their statistics are wrong
constexpr int importance_cache_version = 2;

std::string importance_cache_path(const options & opts) {
    return opts.importance_cache.empty() ? opts.output_dir + "/importance-cache.json" : opts.importance_cache;
}

json importance_cache_json(const importance_cache_data & cache, llama_prune_ppl_mask primary) {
    return {
        { "format", "llama-moe-prune-importance-cache" },
        { "version", importance_cache_version },
        { "model", {
            { "architecture", cache.model.architecture },
            { "model_hash", cache.model.model_hash },
            { "expert_tensor_hash", cache.model.expert_tensor_hash },
            { "layer_count", cache.model.layer_count },
            { "expert_count", cache.model.expert_count },
            { "experts_used", cache.model.experts_used },
            { "moe_layers", cache.model.moe_layers },
            { "expert_bytes", cache.model.expert_bytes },
        } },
        { "calibration", {
            { "dataset_hash", cache.dataset_hash },
            { "metric", cache.metric },
            { "ctx_size", cache.n_ctx },
            { "primary_ppl_mask", llama_prune_ppl_mask_name(primary) },
        } },
        { "baseline", {
            { "nll", cache.baseline.nll },
            { "evaluated", cache.baseline.evaluated },
            { "total_tokens", cache.baseline.total_tokens },
            { "processed_tokens", cache.baseline.processed_tokens },
            { "elapsed_seconds", cache.baseline.elapsed_seconds },
            { "throughput", cache.baseline.throughput },
            { "router_load_imbalance", cache.baseline.router_load_imbalance },
            { "router_entropy", cache.baseline.router_entropy },
            { "invalid_routing", cache.baseline.invalid_routing },
        } },
        { "stats", stats_json(cache.stats) },
    };
}

importance_cache_data load_importance_cache(const std::string & path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("failed to open importance cache: " + path);
    json root;
    in >> root;
    if (root.value("format", "") != "llama-moe-prune-importance-cache") {
        throw std::runtime_error("unsupported importance cache format: " + path);
    }
    if (root.value("version", 0) != importance_cache_version) {
        throw std::runtime_error("importance cache version " + std::to_string(root.value("version", 0)) + " is outdated, rerun analyze without it: " + path);
    }
    importance_cache_data result;
    const json & model = root.at("model");
    result.model.architecture = model.at("architecture").get<std::string>();
    result.model.model_hash = model.at("model_hash").get<std::string>();
    result.model.expert_tensor_hash = model.at("expert_tensor_hash").get<std::string>();
    result.model.layer_count = model.at("layer_count").get<int32_t>();
    result.model.expert_count = model.at("expert_count").get<int32_t>();
    result.model.experts_used = model.at("experts_used").get<int32_t>();
    result.model.moe_layers = model.at("moe_layers").get<std::vector<int32_t>>();
    result.model.expert_bytes = model.at("expert_bytes").get<uint64_t>();
    const json & calibration = root.at("calibration");
    result.dataset_hash = calibration.at("dataset_hash").get<std::string>();
    result.metric = calibration.at("metric").get<std::string>();
    result.n_ctx = calibration.at("ctx_size").get<int32_t>();
    const json & baseline = root.at("baseline");
    result.baseline.nll = baseline.at("nll").get<std::array<double, 4>>();
    result.baseline.evaluated = baseline.at("evaluated").get<std::array<int64_t, 4>>();
    result.baseline.total_tokens = baseline.at("total_tokens").get<int64_t>();
    result.baseline.processed_tokens = baseline.at("processed_tokens").get<int64_t>();
    result.baseline.elapsed_seconds = baseline.at("elapsed_seconds").get<double>();
    result.baseline.throughput = baseline.at("throughput").get<double>();
    result.baseline.router_load_imbalance = baseline.at("router_load_imbalance").get<double>();
    result.baseline.router_entropy = baseline.at("router_entropy").get<double>();
    result.baseline.invalid_routing = baseline.at("invalid_routing").get<uint64_t>();
    result.stats = parse_stats(root.at("stats"));
    return result;
}

void write_json_atomic(const std::string & path, const json & value, const std::string & description) {
    const std::filesystem::path parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    const std::string tmp = path + ".tmp";
    std::ofstream out(tmp, std::ios::trunc);
    if (!out) throw std::runtime_error("failed to write " + description);
    out << value.dump(2) << '\n';
    out.close();
    if (!out || !common_moe_prune_replace_file(tmp, path)) {
        std::remove(tmp.c_str());
        throw std::runtime_error("failed to replace " + description);
    }
}

std::string importance_cache_mismatch(
        const importance_cache_data & cache,
        const common_moe_prune_model_info & model,
        const std::string & dataset_hash,
        const options & opts) {
    if (cache.model.model_hash != model.model_hash) return "model hash differs";
    if (cache.model.expert_tensor_hash != model.expert_tensor_hash) return "expert tensor hash differs";
    if (cache.model.architecture != model.architecture || cache.model.expert_count != model.expert_count ||
        cache.model.experts_used != model.experts_used || cache.model.moe_layers != model.moe_layers) return "model metadata differs";
    if (cache.dataset_hash != dataset_hash) return "dataset hash differs";
    if (cache.n_ctx != opts.n_ctx) return "context size differs";
    if (cache.metric != opts.metric) return "importance metric differs";
    return {};
}

std::string profile_name(double ratio) {
    const int value = (int) std::lround(ratio * 100.0);
    std::ostringstream out;
    out << "profile-" << std::setw(3) << std::setfill('0') << value << ".json";
    return out.str();
}

void run_inspect(const options & opts) {
    const common_moe_prune_model_info model = common_moe_prune_inspect_model(opts.model);
    const common_moe_prune_profile profile = common_moe_prune_profile_load(opts.profile);
    common_moe_prune_profile_validate(profile, model);
    const size_t disabled = profile.layers.begin()->second.disabled_experts.size();
    const int32_t surviving = model.expert_count - disabled;
    std::cout << "compatible: yes\narchitecture: " << model.architecture << "\nMoE layers: " << model.moe_layers.size()
              << "\ndisabled experts per layer: " << disabled << "\nsurviving experts per layer: " << surviving
              << "\neffective ratio: " << (double) disabled / model.expert_count
              << "\nexpected expert/router savings: " << (uint64_t) (model.expert_bytes * ((double) disabled / model.expert_count)) << " bytes\n";
    for (const auto & layer : profile.layers) {
        std::cout << "layer " << layer.first << " disabled:";
        for (int32_t expert : layer.second.disabled_experts) std::cout << ' ' << expert;
        std::cout << '\n';
    }
}

std::vector<common_moe_prune_profile> make_and_write_profiles(
        const options & opts,
        const importance_cache_data & cache) {
    const int64_t evaluated_tokens = cache.baseline.evaluated[(size_t) opts.mask];
    if (evaluated_tokens == 0) throw std::runtime_error("the selected perplexity mask evaluates zero tokens");
    std::vector<common_moe_prune_profile> profiles = common_moe_prune_make_profiles(
        cache.model, cache.stats, opts.ratios, opts.max_layer_ratio, cache.dataset_hash,
        llama_prune_ppl_mask_name(opts.mask), cache.metric, evaluated_tokens);
    for (const common_moe_prune_profile & profile : profiles) {
        common_moe_prune_profile_write(profile, opts.output_dir + "/" + profile_name(profile.requested_ratio));
    }
    return profiles;
}

void run_profiles(const options & opts) {
    std::filesystem::create_directories(opts.output_dir);
    const importance_cache_data cache = load_importance_cache(opts.importance_cache);
    const std::vector<common_moe_prune_profile> profiles = make_and_write_profiles(opts, cache);
    json result = {
        { "format", "llama-moe-prune-profile-generation" },
        { "version", 1 },
        { "importance_cache", opts.importance_cache },
        { "model_hash", cache.model.model_hash },
        { "expert_tensor_hash", cache.model.expert_tensor_hash },
        { "dataset_hash", cache.dataset_hash },
        { "ppl_mask", llama_prune_ppl_mask_name(opts.mask) },
        { "profiles", json::array() },
    };
    for (const common_moe_prune_profile & profile : profiles) {
        result["profiles"].push_back({
            { "requested_ratio", profile.requested_ratio },
            { "actual_ratio", profile.actual_ratio },
            { "profile", profile_name(profile.requested_ratio) },
        });
    }
    write_json_atomic(opts.output_dir + "/profiles.json", result, "profile generation report");
    std::cout << "generated " << profiles.size() << " profiles from " << opts.importance_cache << '\n';
}

void run_analyze(const options & opts) {
    std::filesystem::create_directories(opts.output_dir);
    std::cerr << "llama-prune: inspecting model and hashing GGUF\n";
    const common_moe_prune_model_info model_info = common_moe_prune_inspect_model(opts.model);
    llama_prune_dataset dataset;
    const std::string dataset_hash = common_moe_prune_sha256_file(opts.dataset);
    const std::string cache_path = importance_cache_path(opts);
    std::optional<importance_cache_data> cache;
    if (std::filesystem::exists(cache_path)) {
        importance_cache_data loaded;
        std::string mismatch;
        try {
            loaded = load_importance_cache(cache_path);
            mismatch = importance_cache_mismatch(loaded, model_info, dataset_hash, opts);
        } catch (const std::exception & e) {
            if (!opts.importance_cache.empty()) throw;
            mismatch = e.what();
        }
        if (mismatch.empty()) {
            cache = std::move(loaded);
            std::cerr << "llama-prune: loaded importance cache " << cache_path << '\n';
        } else if (!opts.importance_cache.empty()) {
            throw std::runtime_error("importance cache is incompatible: " + mismatch);
        } else {
            std::cerr << "llama-prune: ignoring incompatible automatic importance cache: " << mismatch << '\n';
        }
    }
    if (!cache) {
        route_collector baseline_collector;
        baseline_collector.n_expert = model_info.expert_count;
        baseline_collector.collect_output_norm = true;
        std::cerr << "llama-prune: loading baseline model\n";
        loaded_model baseline_model = load_model(opts, &baseline_collector, nullptr);
        common_chat_templates_ptr templates = common_chat_templates_init(baseline_model.init->model(), "");
        std::cerr << "llama-prune: loading and tokenizing dataset\n";
        dataset = llama_prune_dataset_load(opts.dataset, baseline_model.init->model(), templates.get(), opts.dataset_threads);
        std::cerr << "llama-prune: dataset contains " << dataset.records.size() << " records and " << dataset.total_tokens << " tokens\n";
        importance_cache_data created;
        created.model = model_info;
        created.baseline = evaluate(baseline_model.context.get(), dataset, baseline_collector, opts, "baseline");
        created.stats = baseline_collector.stats;
        created.dataset_hash = dataset_hash;
        created.metric = opts.metric;
        created.n_ctx = opts.n_ctx;
        write_json_atomic(cache_path, importance_cache_json(created, opts.mask), "importance cache");
        cache = std::move(created);
        std::cerr << "llama-prune: saved importance cache " << cache_path << '\n';
    }
    const evaluation_result & baseline = cache->baseline;
    std::cerr << "llama-prune: released baseline model before pruned evaluations\n";
    std::vector<common_moe_prune_profile> profiles = make_and_write_profiles(opts, *cache);

    json analysis = {
        { "format", "llama-moe-prune-analysis" },
        { "version", 1 },
        { "model", {
            { "architecture", model_info.architecture },
            { "model_hash", model_info.model_hash },
            { "expert_tensor_hash", model_info.expert_tensor_hash },
            { "expert_count", model_info.expert_count },
            { "experts_used", model_info.experts_used },
        } },
        { "baseline", result_json(baseline, opts.mask) },
        { "evaluation_enabled", opts.evaluate_ratios },
        { "importance_cache", cache_path },
        { "ratios", json::array() },
        { "importance", json::object() },
    };
    for (const auto & layer : cache->stats) {
        json experts = json::array();
        uint64_t layer_total = 0;
        for (const auto & stat : layer.second) layer_total += stat.selection_count;
        for (size_t expert = 0; expert < layer.second.size(); ++expert) {
            const auto & stat = layer.second[expert];
            experts.push_back({
                { "expert", expert },
                { "selection_count", stat.selection_count },
                { "selection_frequency", layer_total == 0 ? 0.0 : (double) stat.selection_count / layer_total },
                { "router_probability_sum", stat.probability_sum },
                { "mean_router_probability", stat.mean_probability() },
                { "mean_output_activation_norm", stat.mean_output_norm() },
                { "weighted_output_importance", stat.importance() },
            });
        }
        analysis["importance"][std::to_string(layer.first)] = experts;
    }

    std::ofstream csv(opts.output_dir + "/analysis.csv", std::ios::trunc);
    csv << "requested_ratio,actual_ratio,baseline_ppl,pruned_ppl,absolute_delta,relative_delta_percent,evaluated_tokens,total_tokens,elapsed_seconds,tokens_per_second,pruned_experts,remaining_experts,router_load_imbalance,router_entropy,invalid_routing_count\n";
    for (common_moe_prune_profile & profile : profiles) {
        const std::string path = opts.output_dir + "/" + profile_name(profile.requested_ratio);
        const int32_t per_layer_pruned = profile.layers.begin()->second.disabled_experts.size();
        json per_layer = json::object();
        for (const auto & layer : profile.layers) per_layer[std::to_string(layer.first)] = layer.second.disabled_experts.size();
        json row = {
            { "requested_ratio", profile.requested_ratio },
            { "actual_ratio", profile.actual_ratio },
            { "number_of_pruned_experts", per_layer_pruned * profile.layers.size() },
            { "number_of_remaining_experts", (model_info.expert_count - per_layer_pruned) * profile.layers.size() },
            { "per_layer_pruned_expert_count", per_layer },
            { "profile", std::filesystem::path(path).filename().string() },
            { "evaluated", false },
        };
        if (!opts.evaluate_ratios) {
            analysis["ratios"].push_back(row);
            csv << profile.requested_ratio << ',' << profile.actual_ratio << ',' << baseline.ppl(opts.mask) << ",,,,,,,"
                << per_layer_pruned * profile.layers.size() << ',' << (model_info.expert_count - per_layer_pruned) * profile.layers.size() << ",,,\n";
            continue;
        }
        route_collector collector;
        collector.n_expert = model_info.expert_count;
        route_set_disabled(collector, profile);
        std::cerr << "llama-prune: loading model for ratio " << profile.requested_ratio << '\n';
        loaded_model pruned_model = load_model(opts, &collector, &profile);
        if (dataset.records.empty()) {
            std::cerr << "llama-prune: loading and tokenizing dataset\n";
            common_chat_templates_ptr templates = common_chat_templates_init(pruned_model.init->model(), "");
            dataset = llama_prune_dataset_load(opts.dataset, pruned_model.init->model(), templates.get(), opts.dataset_threads);
            std::cerr << "llama-prune: dataset contains " << dataset.records.size() << " records and " << dataset.total_tokens << " tokens\n";
        }
        const evaluation_result pruned = evaluate(
            pruned_model.context.get(), dataset, collector, opts, "ratio " + std::to_string(profile.requested_ratio));
        const double baseline_ppl = baseline.ppl(opts.mask);
        const double pruned_ppl = pruned.ppl(opts.mask);
        const double delta = pruned_ppl - baseline_ppl;
        const double relative = baseline_ppl == 0.0 ? 0.0 : delta * 100.0 / baseline_ppl;
        row.update(result_json(pruned, opts.mask));
        row["requested_ratio"] = profile.requested_ratio;
        row["actual_ratio"] = profile.actual_ratio;
        row["absolute_perplexity_delta"] = delta;
        row["relative_perplexity_delta_percent"] = relative;
        row["number_of_pruned_experts"] = per_layer_pruned * profile.layers.size();
        row["number_of_remaining_experts"] = (model_info.expert_count - per_layer_pruned) * profile.layers.size();
        row["per_layer_pruned_expert_count"] = per_layer;
        row["profile"] = std::filesystem::path(path).filename().string();
        row["evaluated"] = true;
        analysis["ratios"].push_back(row);
        csv << profile.requested_ratio << ',' << profile.actual_ratio << ',' << baseline_ppl << ',' << pruned_ppl << ',' << delta << ',' << relative << ','
            << pruned.evaluated[(size_t) opts.mask] << ',' << pruned.total_tokens << ',' << pruned.elapsed_seconds << ',' << pruned.throughput << ','
            << per_layer_pruned * profile.layers.size() << ',' << (model_info.expert_count - per_layer_pruned) * profile.layers.size() << ','
            << pruned.router_load_imbalance << ',' << pruned.router_entropy << ',' << pruned.invalid_routing << '\n';
        if (model_info.expert_count - per_layer_pruned < model_info.experts_used * 2) {
            std::cerr << "warning: ratio " << profile.requested_ratio << " leaves fewer than 2x router Top-K experts\n";
        }
    }
    std::ofstream out(opts.output_dir + "/analysis.json", std::ios::trunc);
    out << analysis.dump(2) << '\n';
    std::ofstream summary(opts.output_dir + "/README.txt", std::ios::trunc);
    summary << model_info.architecture << " static MoE pruning analysis\nBaseline perplexity (" << llama_prune_ppl_mask_name(opts.mask) << "): " << baseline.ppl(opts.mask) << "\n";
    for (const auto & row : analysis["ratios"]) {
        summary << "ratio " << row["requested_ratio"];
        if (row["evaluated"].get<bool>()) summary << ": ppl " << row["ppl"] << ", delta " << row["absolute_perplexity_delta"];
        else summary << ": evaluation skipped";
        summary << '\n';
    }
}

void run_hard(const options & opts) {
    const common_moe_prune_model_info model = common_moe_prune_inspect_model(opts.model);
    const common_moe_prune_profile profile = common_moe_prune_profile_load(opts.profile);
    common_moe_prune_profile_validate(profile, model);
    const std::string staging_output = opts.output + ".validation.tmp";
    struct staging_guard {
        std::string model;
        bool committed = false;
        ~staging_guard() {
            if (!committed) {
                std::remove(model.c_str());
                std::remove((model + ".report.json").c_str());
            }
        }
    } guard { staging_output };
    const llama_prune_hard_prune_report report = llama_prune_hard_prune(opts.model, profile, model, staging_output);

    options validation_opts = opts;
    validation_opts.model = staging_output;
    const common_moe_prune_model_info pruned_info = common_moe_prune_inspect_model(staging_output);
    if (pruned_info.expert_count != model.expert_count - (int32_t) profile.layers.begin()->second.disabled_experts.size()) {
        throw std::runtime_error("hard-pruned model metadata validation failed");
    }
    std::optional<evaluation_result> hard_evaluation;
    {
        route_collector collector;
        collector.n_expert = pruned_info.expert_count;
        loaded_model validation = load_model(validation_opts, &collector, nullptr);
        const llama_vocab * vocab = llama_model_get_vocab(validation.init->model());
        std::vector<llama_token> tokens = common_tokenize(vocab, "Hello", true, true);
        common_batch batch = common_batch_get_one(validation.context.get(), tokens);
        if (tokens.empty() || llama_process(validation.context.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            throw std::runtime_error("hard-pruned model inference smoke test failed");
        }
        if (!opts.dataset.empty()) {
            common_chat_templates_ptr templates = common_chat_templates_init(validation.init->model(), "");
            const llama_prune_dataset dataset = llama_prune_dataset_load(opts.dataset, validation.init->model(), templates.get(), opts.dataset_threads);
            hard_evaluation = evaluate(validation.context.get(), dataset, collector, opts, "hard validation");
        }
    }
    if (hard_evaluation) {
        route_collector soft_collector;
        soft_collector.n_expert = model.expert_count;
        route_set_disabled(soft_collector, profile);
        loaded_model soft_model = load_model(opts, &soft_collector, &profile);
        common_chat_templates_ptr templates = common_chat_templates_init(soft_model.init->model(), "");
        const llama_prune_dataset dataset = llama_prune_dataset_load(opts.dataset, soft_model.init->model(), templates.get(), opts.dataset_threads);
        const evaluation_result soft_evaluation = evaluate(soft_model.context.get(), dataset, soft_collector, opts, "soft validation");
        if (soft_evaluation.evaluated[(size_t) opts.mask] != hard_evaluation->evaluated[(size_t) opts.mask]) {
            throw std::runtime_error("soft and hard evaluations used different token counts");
        }
        const double soft_ppl = soft_evaluation.ppl(opts.mask);
        const double hard_ppl = hard_evaluation->ppl(opts.mask);
        const double difference = hard_ppl - soft_ppl;
        const double relative_percent = soft_ppl == 0.0 ? 0.0 : difference * 100.0 / soft_ppl;
        const bool within_tolerance = std::fabs(relative_percent) <= opts.max_ppl_delta_percent;
        const std::string report_path = staging_output + ".report.json";
        std::ifstream report_in(report_path);
        json report_json_value;
        report_in >> report_json_value;
        report_in.close(); // Windows cannot replace a file that is still open
        report_json_value["validation"] = {
            { "dataset_hash", common_moe_prune_sha256_file(opts.dataset) },
            { "ppl_mask", llama_prune_ppl_mask_name(opts.mask) },
            { "soft_perplexity", soft_ppl },
            { "hard_perplexity", hard_ppl },
            { "absolute_difference", difference },
            { "relative_difference_percent", relative_percent },
            { "max_ppl_delta_percent", opts.max_ppl_delta_percent },
            { "within_tolerance", within_tolerance },
            { "evaluated_token_count", hard_evaluation->evaluated[(size_t) opts.mask] },
        };
        const std::string tmp_report = report_path + ".tmp";
        std::ofstream report_out(tmp_report, std::ios::trunc);
        report_out << report_json_value.dump(2) << '\n';
        report_out.close();
        if (!report_out || !common_moe_prune_replace_file(tmp_report, report_path)) {
            std::remove(tmp_report.c_str());
            throw std::runtime_error("failed to update hard-pruning validation report");
        }
        std::cout << "soft perplexity: " << soft_ppl << "\nhard perplexity: " << hard_ppl << "\nabsolute difference: " << difference
                  << "\nrelative difference: " << relative_percent << "%\n";
        if (opts.validate && !within_tolerance) {
            throw std::runtime_error(
                "hard-pruning validation failed: relative perplexity delta " + std::to_string(relative_percent) +
                "% exceeds --max-ppl-delta-percent " + std::to_string(opts.max_ppl_delta_percent) +
                "% (soft=" + std::to_string(soft_ppl) + ", hard=" + std::to_string(hard_ppl) +
                "); output was not committed, staging files and report are at " + staging_output);
        }
    }
    if (!common_moe_prune_replace_file(staging_output, opts.output)) {
        throw std::runtime_error("failed to atomically replace hard-pruned GGUF output");
    }
    // The model is now safely at its final location: from here on the guard must not delete
    // anything, since staging_output no longer refers to a rollback-able intermediate state.
    guard.committed = true;
    if (!common_moe_prune_replace_file(staging_output + ".report.json", opts.output + ".report.json")) {
        throw std::runtime_error("hard-pruned model written to " + opts.output +
            ", but failed to move its report; the report remains at " + staging_output + ".report.json");
    }
    std::cout << "hard-pruned model validated\nsource bytes: " << report.source_bytes << "\noutput bytes: " << report.output_bytes
              << "\nexpert bytes removed: " << report.expert_bytes_removed << "\nreport: " << opts.output << ".report.json\n";
}

}

int main(int argc, char ** argv) {
    try {
        const options opts = parse_options(argc, argv);
        common_init();
        const bool needs_backend = opts.command == "analyze" || opts.command == "hard";
        if (needs_backend) {
            llama_backend_init();
            llama_numa_init(GGML_NUMA_STRATEGY_DISABLED);
        }
        if (opts.command == "inspect") run_inspect(opts);
        else if (opts.command == "analyze") run_analyze(opts);
        else if (opts.command == "profiles") run_profiles(opts);
        else run_hard(opts);
        if (needs_backend) llama_backend_free();
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "error: " << e.what() << '\n';
        usage();
        return 1;
    }
}
