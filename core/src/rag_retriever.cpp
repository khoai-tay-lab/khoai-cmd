#include "rag_retriever.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>
#include <cstdint>
#include <cstddef>

namespace khoai {

namespace {

// Chuyển 1 codepoint Unicode tiếng Việt sang ký tự ASCII tương ứng
char fold_vietnamese_codepoint(uint32_t cp) noexcept {
    if (cp < 0x80) {
        return static_cast<char>(std::tolower(static_cast<unsigned char>(cp)));
    }
    // Nhóm a: à á ạ ả ã â ầ ấ ậ ẩ ẫ ă ằ ắ ặ ẳ ẵ (và chữ hoa)
    if ((cp >= 0x00C0 && cp <= 0x00C5) || (cp >= 0x00E0 && cp <= 0x00E5) ||
        (cp >= 0x0102 && cp <= 0x0103) || (cp >= 0x1EA0 && cp <= 0x1EB7)) {
        return 'a';
    }
    // Nhóm d: đ Đ
    if (cp == 0x0110 || cp == 0x0111) {
        return 'd';
    }
    // Nhóm e: è é ẹ ẻ ẽ ê ề ế ệ ể ễ
    if ((cp >= 0x00C8 && cp <= 0x00CB) || (cp >= 0x00E8 && cp <= 0x00EB) ||
        (cp >= 0x1EB8 && cp <= 0x1EC7)) {
        return 'e';
    }
    // Nhóm i: ì í ị ỉ ĩ
    if ((cp >= 0x00CC && cp <= 0x00CF) || (cp >= 0x00EC && cp <= 0x00EF) ||
        (cp >= 0x0128 && cp <= 0x0129) || (cp >= 0x1EC8 && cp <= 0x1ECB)) {
        return 'i';
    }
    // Nhóm o: ò ó ọ ỏ õ ô ồ ố ộ ổ ỗ ơ ờ ớ ợ ở ỡ
    if ((cp >= 0x00D2 && cp <= 0x00D6) || (cp >= 0x00F2 && cp <= 0x00F6) ||
        (cp >= 0x01A0 && cp <= 0x01A1) || (cp >= 0x1ECC && cp <= 0x1EE3)) {
        return 'o';
    }
    // Nhóm u: ù ú ụ ủ ũ ư ừ ứ ự ử ữ
    if ((cp >= 0x00D9 && cp <= 0x00DC) || (cp >= 0x00F9 && cp <= 0x00FC) ||
        (cp >= 0x0168 && cp <= 0x0169) || (cp >= 0x01AF && cp <= 0x01B0) ||
        (cp >= 0x1EE4 && cp <= 0x1EF1)) {
        return 'u';
    }
    // Nhóm y: ỳ ý ỵ ỷ ỹ
    if (cp == 0x00DD || cp == 0x00FD || (cp >= 0x0178 && cp <= 0x0179) ||
        (cp >= 0x1EF2 && cp <= 0x1EF9)) {
        return 'y';
    }
    return ' ';
}

} // namespace

bool is_stop_word(const std::string& w) {
    static const std::vector<std::string> stops = {
        "cho", "toi", "hoi", "cong", "thuc", "tinh", "cua", "la", "gi",
        "ve", "cach", "tim", "viet", "neu", "trong", "khi", "biet", "va",
        "cac", "nhung", "cai", "nay", "kia", "sao", "the", "nao", "vay",
        "may", "bao", "nhieu", "bang", "duoc", "khong", "co", "de", "voi"
    };
    return std::find(stops.begin(), stops.end(), w) != stops.end();
}

std::string RagRetriever::normalize_vi_ascii(const std::string& input) {
    std::string out;
    out.reserve(input.size());

    std::size_t i = 0;
    while (i < input.size()) {
        uint32_t cp = 0;
        std::size_t len = 1;
        unsigned char c = static_cast<unsigned char>(input[i]);

        if ((c & 0x80) == 0) {
            cp = c;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < input.size()) {
            cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(input[i + 1]) & 0x3F);
            len = 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < input.size()) {
            cp = ((c & 0x0F) << 12) |
                 ((static_cast<unsigned char>(input[i + 1]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(input[i + 2]) & 0x3F);
            len = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < input.size()) {
            cp = ((c & 0x07) << 18) |
                 ((static_cast<unsigned char>(input[i + 1]) & 0x3F) << 12) |
                 ((static_cast<unsigned char>(input[i + 2]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(input[i + 3]) & 0x3F);
            len = 4;
        }

        char folded = fold_vietnamese_codepoint(cp);
        if (std::isalnum(static_cast<unsigned char>(folded))) {
            out.push_back(folded);
        } else {
            out.push_back(' ');
        }
        i += len;
    }
    return out;
}

std::vector<std::string> RagRetriever::tokenize_normalized(const std::string& norm_text) {
    std::vector<std::string> tokens;
    std::istringstream iss(norm_text);
    std::string w;
    while (iss >> w) {
        if (is_stop_word(w)) continue;
        if (w.size() >= 2) {
            tokens.push_back(w);
        }
    }
    return tokens;
}

bool RagRetriever::load_from_raw_file(const std::string& raw_txt_path) {
    std::ifstream file(raw_txt_path);
    if (!file.is_open()) return false;

    cards_.clear();
    doc_freqs_.clear();
    avg_doc_len_ = 0.0;

    std::string line;
    const std::string ctx_tag = "<|context|>";
    const std::string qry_tag = "<|query|>";
    std::size_t total_terms = 0;

    while (std::getline(file, line)) {
        // Cat khoang trang thua
        const std::size_t first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) continue;
        const std::size_t last = line.find_last_not_of(" \t\r\n");
        line = line.substr(first, last - first + 1);

        std::string ctx;
        auto c_pos = line.find(ctx_tag);
        auto q_pos = line.find(qry_tag);
        if (c_pos != std::string::npos && q_pos != std::string::npos && q_pos > c_pos) {
            // Dinh dang file tho cu: <|context|>...<|query|>...
            ctx = line.substr(c_pos + ctx_tag.size(), q_pos - (c_pos + ctx_tag.size()));
        } else {
            // Dinh dang file kien thuc sach: moi dong la 1 the kien thuc
            ctx = line;
        }

        bool duplicate = false;
        for (const auto& existing : cards_) {
            if (existing.content == ctx) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) continue;

        FormulaCard card;
        card.content = ctx;
        std::vector<std::string> terms = tokenize_normalized(normalize_vi_ascii(ctx));
        card.doc_len = terms.size();
        total_terms += card.doc_len;

        for (const auto& t : terms) {
            card.term_freqs[t] += 1;
        }
        for (const auto& kv : card.term_freqs) {
            doc_freqs_[kv.first] += 1;
        }

        cards_.push_back(std::move(card));
    }

    if (!cards_.empty()) {
        avg_doc_len_ = static_cast<double>(total_terms) / static_cast<double>(cards_.size());
    }
    return !cards_.empty();
}

std::string RagRetriever::retrieve_best_context(const std::string& query, float min_score) const {
    if (cards_.empty()) return "";

    std::vector<std::string> q_terms = tokenize_normalized(normalize_vi_ascii(query));
    if (q_terms.empty()) return "";

    // Tham số chuẩn Okapi BM25
    constexpr double k1 = 1.5;
    constexpr double b  = 0.75;
    const double N = static_cast<double>(cards_.size());

    double best_score = 0.0;
    std::size_t best_idx = cards_.size();

    for (std::size_t i = 0; i < cards_.size(); ++i) {
        const auto& card = cards_[i];
        double score = 0.0;

        for (const auto& term : q_terms) {
            auto tf_it = card.term_freqs.find(term);
            if (tf_it == card.term_freqs.end()) continue;

            auto df_it = doc_freqs_.find(term);
            const double df = (df_it != doc_freqs_.end()) ? static_cast<double>(df_it->second) : 0.0;
            const double tf = static_cast<double>(tf_it->second);

            // Công thức IDF có làm mượt tránh âm khi kho dữ liệu nhỏ
            const double idf = std::log((N - df + 0.5) / (df + 0.5) + 1.0);
            const double denom = tf + k1 * (1.0 - b + b * (static_cast<double>(card.doc_len) / avg_doc_len_));
            score += idf * ((tf * (k1 + 1.0)) / denom);
        }

        if (score > best_score) {
            best_score = score;
            best_idx = i;
        }
    }

    if (best_idx == cards_.size() || best_score < static_cast<double>(min_score)) {
        return "";
    }
    return cards_[best_idx].content;
}

} // namespace khoai