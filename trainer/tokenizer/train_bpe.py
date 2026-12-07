import os
import sys
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import KhoaiConfig


def train_tokenizer(corpus_files: list[str], save_path: str = "tokenizer/khoai_tokenizer.json"):
    """Huấn luyện BPE Tokenizer tách chữ số riêng lẻ để giảm lỗi suy luận số học."""
    cfg = KhoaiConfig()
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    # Dung Metaspace + Digits de khop 100% voi C++ decoder (khong sinh ky tu Ġ)
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Metaspace(replacement="▁"),
        pre_tokenizers.Digits(individual_digits=True),
    ])
    tokenizer.decoder = decoders.Metaspace(replacement="▁")

    special_tokens = [
        "<|pad|>",
        "<|bos|>",
        "<|eos|>",
        "<|unk|>",
        "<|context|>",
        "<|query|>",
        "<|response|>",
        "<|calc|>",
        "<|/calc|>",
        "<|result|>",
        "<|/result|>",
    ]

    trainer = trainers.BpeTrainer(
        vocab_size=getattr(cfg, "tokenizer_vocab_size", 2200),
        special_tokens=special_tokens,
        show_progress=True,
    )

    tokenizer.train(files=corpus_files, trainer=trainer)

    # Bao dam special tokens co ID co dinh o dau bang tu dien
    for idx, tok in enumerate(special_tokens):
        tok_id = tokenizer.token_to_id(tok)
        if tok_id != idx:
            raise RuntimeError(
                f"Special token '{tok}' co ID {tok_id}, ky vong {idx}. "
                "Hay xoa tokenizer cu va train lai."
            )

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    tokenizer.save(save_path)
    print(f"[DONE] Da luu BPE Tokenizer ({tokenizer.get_vocab_size()} tokens) tai {save_path}")


if __name__ == "__main__":
    # Tạo file mẫu nhỏ để test ngay nếu chưa có corpus lớn
    sample_corpus = "data/sample_math_vi.txt"
    if not os.path.exists(sample_corpus):
        os.makedirs("data", exist_ok=True)
        with open(sample_corpus, "w", encoding="utf-8") as f:
            f.write(
                "<|context|> Định lý Cosin: Trong tam giác ABC, a^2 = b^2 + c^2 - 2bc\\cos(A).\n"
                "<|query|> công thức tính cạnh đối diện góc xen giữa\n"
                "<|response|> Áp dụng định lý Cosin: $a^2 = b^2 + c^2 - 2bc\\cos A$.\n"
                "Đạo hàm hàm hợp: $(u^n)' = n \\cdot u^{n-1} \\cdot u'$. Tích phân từng phần: \\int u dv = uv - \\int v du.\n"
            )
    train_tokenizer([sample_corpus])