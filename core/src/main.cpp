#include "arena.hpp"
#include "model.hpp"
#include "rag_retriever.hpp"
#include "tokenizer.hpp"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <limits>
#include <unordered_set>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    using namespace khoai::fx590_spec;

    const std::string model_path = (argc > 1) ? argv[1] : "data/model/khoai_dev.bin";
    const std::string vocab_path = (argc > 2) ? argv[2] : "data/model/vocab.bin";
    const std::string raw_path   = (argc > 3) ? argv[3] : "data/processed/rag_knowledge.txt";

    try {
        // Cap phat duy nhat 420 MB vung nho tinh (duoi nguong 450 MB cua RK3566)
        constexpr std::size_t ARENA_SIZE = 420ULL * 1024ULL * 1024ULL;
        khoai::StaticArena arena(ARENA_SIZE);

        khoai::BPETokenizer tokenizer;
        if (!tokenizer.load(vocab_path)) {
            std::cerr << "[ERR] Khong the nap vocab: " << vocab_path << "\n";
            return 1;
        }

        khoai::KhoaiTransformer model(arena);
        if (!model.load_weights(model_path)) {
            std::cerr << "[ERR] Khong the nap trong so: " << model_path << "\n";
            return 1;
        }

        khoai::RagRetriever rag;
        rag.load_from_raw_file(raw_path);

        const auto& cfg = model.config();
        const double used_mb = static_cast<double>(arena.used_bytes()) / (1024.0 * 1024.0);
        std::cout << "[INFO] KhoaiLM san sang | Layers: " << cfg.n_layers
                  << " | d_model: " << cfg.d_model
                  << " | Arena RAM: " << used_mb << " MB\n";
        std::cout << "[INFO] Nhap cau hoi (go 'q' hoac 'quit' de thoat).\n";

        std::string query;
        while (true) {
            std::cout << "\n> ";
            if (!std::getline(std::cin, query)) {
                break;
            }

            // Cat khoang trang thua dau va cuoi dong
            const std::size_t first = query.find_first_not_of(" \t\r\n");
            if (first == std::string::npos) {
                continue;
            }
            const std::size_t last = query.find_last_not_of(" \t\r\n");
            query = query.substr(first, last - first + 1);

            if (query == "q" || query == "quit" || query == "exit") {
                std::cout << "[INFO] Thoat chuong trinh.\n";
                break;
            }

            auto normalize_math_query = [](const std::string& in) -> std::string {
                auto is_ws = [](char c) {
                    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
                };
                auto is_op = [](char c) {
                    switch (c) {
                        case '+': case '-': case '*': case '/': case '^':
                        case '%': case '(': case ')': case '=': case ',':
                            return true;
                        default:
                            return false;
                    }
                };

                std::string out;
                out.reserve(in.size() * 2);
                for (std::size_t i = 0; i < in.size(); ++i) {
                    char c = in[i];

                    // Tach dang 24x56 -> 24 x 56
                    if ((c == 'x' || c == 'X') && i > 0 && i + 1 < in.size() &&
                        std::isdigit(static_cast<unsigned char>(in[i - 1])) &&
                        std::isdigit(static_cast<unsigned char>(in[i + 1]))) {
                        if (!out.empty() && out.back() != ' ') out.push_back(' ');
                        out.push_back('x');
                        out.push_back(' ');
                        continue;
                    }

                    if (is_op(c)) {
                        if (!out.empty() && out.back() != ' ') out.push_back(' ');
                        out.push_back(c);
                        if (i + 1 < in.size() && !is_ws(in[i + 1])) out.push_back(' ');
                    } else {
                        out.push_back(c);
                    }
                }

                std::string compact;
                compact.reserve(out.size());
                bool prev_space = true;
                for (char c : out) {
                    if (is_ws(c)) {
                        if (!prev_space) compact.push_back(' ');
                        prev_space = true;
                    } else {
                        compact.push_back(c);
                        prev_space = false;
                    }
                }
                if (!compact.empty() && compact.back() == ' ') compact.pop_back();
                return compact;
            };

            query = normalize_math_query(query);

            auto to_lower_ascii = [](std::string s) {
                for (char& ch : s) {
                    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                }
                return s;
            };

            const std::string query_lower = to_lower_ascii(query);
            const bool has_math_symbol = query.find_first_of("0123456789+-*/^%!=(),") != std::string::npos;
            const bool has_math_keyword =
                query_lower.find("cong") != std::string::npos ||
                query_lower.find("tru") != std::string::npos ||
                query_lower.find("nhan") != std::string::npos ||
                query_lower.find("chia") != std::string::npos ||
                query_lower.find("tinh") != std::string::npos ||
                query.find("cộng") != std::string::npos ||
                query.find("trừ") != std::string::npos ||
                query.find("nhân") != std::string::npos ||
                query.find("chia") != std::string::npos ||
                query.find("tính") != std::string::npos;

            // 1. Truy xuat ngu canh bang BM25 (nguong cao hon de giam lay context sai)
            std::string context = rag.retrieve_best_context(query, 1.2f);
            if (context.empty()) {
                if (has_math_symbol || has_math_keyword) {
                    context = "Phép tính số học cơ bản cộng trừ nhân chia bằng mấy bao nhiêu: cộng (+), trừ (-), nhân (*), chia (/), chia dư (%) và dấu ngoặc ().";
                } else {
                    std::cout << "[OUTPUT] Khong tim thay cong thuc phu hop trong goi du lieu mon hoc.\n";
                    continue;
                }
            }

            const std::string prompt = "<|context|>" + context + "<|query|>" + query + "<|response|>";
            std::vector<uint32_t> prompt_tokens = tokenizer.encode(prompt, true);

            if (prompt_tokens.size() >= cfg.max_seq_len) {
                prompt_tokens.resize(cfg.max_seq_len - 1);
            }

            std::cout << "[CONTEXT] " << context << "\n";
            std::cout << "[OUTPUT] ";

            const std::size_t max_gen_tokens = 96;
            uint32_t next_token = 0;
            std::size_t pos = 0; // Reset KV Cache cho moi cau hoi doc lap

            auto t_start = std::chrono::high_resolution_clock::now();

            // Ring-buffer tinh 64 token gan nhat (zero-malloc)
            constexpr std::size_t PENALTY_WINDOW = 64;
            constexpr float REP_PENALTY = 1.15f;
            uint32_t recent_tokens[PENALTY_WINDOW] = {0};
            std::size_t recent_count = 0;

            const auto calc_open_tokens = tokenizer.encode(std::string(CALC_OPEN), false);
            const auto calc_close_tokens = tokenizer.encode(std::string(CALC_CLOSE), false);
            const uint32_t calc_open_id = (calc_open_tokens.size() == 1)
                                          ? calc_open_tokens[0]
                                          : std::numeric_limits<uint32_t>::max();
            const uint32_t calc_close_id = (calc_close_tokens.size() == 1)
                                           ? calc_close_tokens[0]
                                           : std::numeric_limits<uint32_t>::max();

            std::unordered_set<uint32_t> no_penalty_ids;
            no_penalty_ids.reserve(12);
            for (char d = '0'; d <= '9'; ++d) {
                const auto ids = tokenizer.encode(std::string(1, d), false);
                if (ids.size() == 1) {
                    no_penalty_ids.insert(ids[0]);
                }
            }
            const auto sp_ids = tokenizer.encode(" ", false);
            if (sp_ids.size() == 1) {
                no_penalty_ids.insert(sp_ids[0]);
            }

            auto push_history = [&](uint32_t tok) {
                if (recent_count < PENALTY_WINDOW) {
                    recent_tokens[recent_count++] = tok;
                } else {
                    for (std::size_t k = 1; k < PENALTY_WINDOW; ++k) {
                        recent_tokens[k - 1] = recent_tokens[k];
                    }
                    recent_tokens[PENALTY_WINDOW - 1] = tok;
                }
            };

            auto apply_repetition_penalty = [&](const float* const_logits, bool block_calc_tags) -> uint32_t {
                float* logits = const_cast<float*>(const_logits);
                for (std::size_t i = 0; i < recent_count; ++i) {
                    uint32_t id = recent_tokens[i];
                    if (id < cfg.vocab_size) {
                        if (no_penalty_ids.find(id) != no_penalty_ids.end()) {
                            continue;
                        }
                        if (logits[id] > 0.0f) logits[id] /= REP_PENALTY;
                        else logits[id] *= REP_PENALTY;
                    }
                }

                if (block_calc_tags) {
                    if (calc_open_id < cfg.vocab_size) {
                        logits[calc_open_id] = -1e9f;
                    }
                    if (calc_close_id < cfg.vocab_size) {
                        logits[calc_close_id] = -1e9f;
                    }
                }

                return static_cast<uint32_t>(
                    std::max_element(logits, logits + cfg.vocab_size) - logits
                );
            };

            // 2. Pha Prefill
            for (std::size_t i = 0; i < prompt_tokens.size(); ++i) {
                const float* logits = model.forward(prompt_tokens[i], pos);
                ++pos;
                if (i + 1 == prompt_tokens.size()) {
                    next_token = apply_repetition_penalty(logits, false);
                }
            }

            // 3. Pha Decode + Chan cap the may tinh fx-590 tu fx590_spec.hpp
            std::size_t generated = 0;
            std::string gen_buffer;
            bool calc_done = false;

            while (generated < max_gen_tokens && pos < cfg.max_seq_len) {
                if (next_token == tokenizer.eos_id()) break;

                std::string piece = tokenizer.decode_token(next_token);
                std::cout << piece << std::flush;
                gen_buffer += piece;
                push_history(next_token);

                if (!calc_done) {
                    const std::size_t end_tag = gen_buffer.find(CALC_CLOSE);
                    const std::size_t start_tag = gen_buffer.find(CALC_OPEN);
                    if (end_tag != std::string::npos && start_tag != std::string::npos && end_tag > start_tag) {
                        calc_done = true;
                        const std::size_t expr_start = start_tag + CALC_OPEN.size();
                        std::string expr = gen_buffer.substr(expr_start, end_tag - expr_start);

                        char calc_out[128] = {0};
                        char res_buf[160] = {0};
                        if (khoai::evaluate_fx590(expr.c_str(), calc_out, sizeof(calc_out))) {
                            std::snprintf(res_buf, sizeof(res_buf), "%.*s %s %.*s",
                                          static_cast<int>(RESULT_OPEN.size()), RESULT_OPEN.data(),
                                          calc_out,
                                          static_cast<int>(RESULT_CLOSE.size()), RESULT_CLOSE.data());
                        } else {
                            std::snprintf(res_buf, sizeof(res_buf), "%.*s ERROR %.*s",
                                          static_cast<int>(RESULT_OPEN.size()), RESULT_OPEN.data(),
                                          static_cast<int>(RESULT_CLOSE.size()), RESULT_CLOSE.data());
                        }

                        std::string result_str(res_buf);
                        std::cout << result_str << std::flush;

                        // Nap chuoi ket qua vao KV Cache de AI doc va sinh cau ket luan
                        std::vector<uint32_t> res_tokens = tokenizer.encode(result_str, false);
                        for (std::size_t r = 0; r < res_tokens.size() && pos < cfg.max_seq_len; ++r) {
                            const float* r_logits = model.forward(res_tokens[r], pos);
                            ++pos;
                            if (r + 1 == res_tokens.size()) {
                                next_token = apply_repetition_penalty(r_logits, calc_done);
                            }
                        }
                        ++generated;
                        continue;
                    }
                }

                const float* logits = model.forward(next_token, pos);
                next_token = apply_repetition_penalty(logits, calc_done);
                ++pos;
                ++generated;
            }

            auto t_end = std::chrono::high_resolution_clock::now();
            const double elapsed_sec = std::chrono::duration<double>(t_end - t_start).count();
            const double tps = (elapsed_sec > 0.0) ? (static_cast<double>(generated) / elapsed_sec) : 0.0;

            std::cout << "\n[STAT] Sinh " << generated << " tokens | Toc do: " << tps << " tok/s\n";
        }

    } catch (const std::exception& e) {
        std::cerr << "[FATAL] " << e.what() << "\n";
        return 1;
    }

    return 0;
}