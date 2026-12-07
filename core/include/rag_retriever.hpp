#pragma once
#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

namespace khoai {

struct FormulaCard {
    std::string content;
    std::unordered_map<std::string, int> term_freqs;
    std::size_t doc_len = 0;
};

class RagRetriever {
public:
    // Nạp kho kiến thức từ file văn bản thô và xây dựng chỉ mục ngược BM25
    bool load_from_raw_file(const std::string& raw_txt_path);

    // Trả về ngữ cảnh khớp nhất; trả về chuỗi rỗng "" nếu điểm BM25 dưới ngưỡng min_score
    std::string retrieve_best_context(const std::string& query, float min_score = 0.5f) const;

private:
    // Chuẩn hóa tiếng Việt UTF-8 có dấu -> ASCII chữ thường không dấu & loại bỏ dấu câu
    static std::string normalize_vi_ascii(const std::string& input);
    static std::vector<std::string> tokenize_normalized(const std::string& norm_text);

    std::vector<FormulaCard> cards_;
    std::unordered_map<std::string, int> doc_freqs_; // Số lượng thẻ chứa mỗi từ khóa
    double avg_doc_len_ = 0.0;
};

} // namespace khoai