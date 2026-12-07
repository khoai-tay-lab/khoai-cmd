import json
from pathlib import Path
import sys
import numpy as np
from tokenizers import Tokenizer

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import KhoaiConfig, RAW_PATH, PROCESSED_PATH, MODEL_PATH, TOKENIZER_JSON_PATH
from tokenizer.train_bpe import train_tokenizer
from tokenizer.export_vocab import export_vocab_to_bin


def parse_txt_blocks(txt_path: Path) -> list[dict]:
    """Tach cac mau SFT tu file .txt co san the <|context|> <|user|> <|assistant|>."""
    content = txt_path.read_text(encoding="utf-8")
    blocks = [b.strip() for b in content.split("<|context|>") if b.strip()]
    records = []
    for b in blocks:
        if "<|user|>" in b and "<|assistant|>" in b:
            ctx_part, rest = b.split("<|user|>", 1)
            usr_part, ans_part = rest.split("<|assistant|>", 1)
            ans_part = ans_part.replace("<|eos|>", "").strip()
            records.append({
                "context": ctx_part.strip(),
                "user": usr_part.strip(),
                "assistant": ans_part,
            })
    return records


def load_all_sources() -> tuple[list[str], list[dict]]:
    """Doc ca file .txt va .json trong RAW_PATH, tra ve (kho_the_rag, danh_sach_mau_sft)."""
    rag_cards = []
    sft_records = []

    # 1. Doc cac file .txt (vi du academic_rag.txt)
    for txt_path in sorted(RAW_PATH.glob("*.txt")):
        parsed = parse_txt_blocks(txt_path)
        if parsed:
            for item in parsed:
                rag_cards.append(item["context"])
                sft_records.append(item)
        else:
            for line in txt_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rag_cards.append(line.strip())

    # 2. Doc cac file .json (vi du math.json, physics.json...)
    for json_path in sorted(RAW_PATH.glob("*.json")):
        data = json.loads(json_path.read_text(encoding="utf-8"))
        for entry in data:
            ctx = entry.get("context", "").strip()
            if ctx:
                rag_cards.append(ctx)
            for s in entry.get("samples", []):
                sft_records.append({
                    "context": ctx,
                    "user": s["user"].strip(),
                    "assistant": s["assistant"].strip(),
                })

    unique_rag_cards = list(dict.fromkeys(rag_cards))
    return unique_rag_cards, sft_records


def encode_sft_sample(tokenizer: Tokenizer, item: dict, max_seq_len: int, pad_id: int) -> tuple[list[int], list[int]]:
    """Ma hoa 1 mau SFT nguyen ven va gan -100 cho phan prompt + <|result|>...<|/result|>."""
    prompt_text = f"<|context|>{item['context']}<|query|>{item['user']}<|response|>"
    prompt_ids = tokenizer.encode(prompt_text).ids

    ans_text = f"{item['assistant']}<|eos|>"
    ans_ids = []
    ans_targets = []

    cursor = 0
    while cursor < len(ans_text):
        res_start = ans_text.find("<|result|>", cursor)
        if res_start == -1:
            chunk_ids = tokenizer.encode(ans_text[cursor:]).ids
            ans_ids.extend(chunk_ids)
            ans_targets.extend(chunk_ids)
            break

        if res_start > cursor:
            before_ids = tokenizer.encode(ans_text[cursor:res_start]).ids
            ans_ids.extend(before_ids)
            ans_targets.extend(before_ids)

        res_end = ans_text.find("<|/result|>", res_start)
        if res_end == -1:
            rem_ids = tokenizer.encode(ans_text[res_start:]).ids
            ans_ids.extend(rem_ids)
            ans_targets.extend([-100] * len(rem_ids))
            break

        res_end += len("<|/result|>")
        res_ids = tokenizer.encode(ans_text[res_start:res_end]).ids
        ans_ids.extend(res_ids)
        ans_targets.extend([-100] * len(res_ids))
        cursor = res_end

    total_len = len(prompt_ids) + len(ans_ids)
    if total_len > max_seq_len + 1:
        overflow = total_len - (max_seq_len + 1)
        prompt_ids = prompt_ids[overflow:] if overflow < len(prompt_ids) else []

    full_ids = prompt_ids + ans_ids
    full_targets = ([-100] * len(prompt_ids)) + ans_targets

    x = full_ids[:-1]
    y = full_targets[1:]

    pad_len = max_seq_len - len(x)
    if pad_len > 0:
        x.extend([pad_id] * pad_len)
        y.extend([-100] * pad_len)

    return x[:max_seq_len], y[:max_seq_len]


def build_dataset(profile: str = "dev", keep_tokenizer: bool = False):
    PROCESSED_PATH.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.mkdir(parents=True, exist_ok=True)

    rag_cards, sft_records = load_all_sources()
    if not rag_cards and not sft_records:
        raise FileNotFoundError(f"Khong tim thay du lieu .txt hoac .json trong {RAW_PATH}")

    # 1. Xuat kho the kien thuc sach cho C++ BM25
    rag_out_path = PROCESSED_PATH / "rag_knowledge.txt"
    rag_out_path.write_text("\n".join(rag_cards) + "\n", encoding="utf-8")
    print(f"[INFO] Da xuat {len(rag_cards)} the kien thuc sach tai {rag_out_path}")

    # 2. Train BPE Tokenizer (chi train moi neu khong bat --keep-tokenizer)
    vocab_bin = MODEL_PATH / "vocab.bin"
    if keep_tokenizer and TOKENIZER_JSON_PATH.exists():
        print(f"[INFO] Giu nguyen BPE Tokenizer hien tai tai {TOKENIZER_JSON_PATH}")
    else:
        corpus_tmp = PROCESSED_PATH / "_tokenizer_corpus.txt"
        with open(corpus_tmp, "w", encoding="utf-8") as f:
            for card in rag_cards:
                f.write(card + "\n")
            for r in sft_records:
                f.write(f"<|context|>\n{r['context']}\n<|user|>\n{r['user']}\n<|assistant|>\n{r['assistant']}<|eos|>\n")

        train_tokenizer([str(corpus_tmp)], save_path=str(TOKENIZER_JSON_PATH))
        export_vocab_to_bin(json_path=str(TOKENIZER_JSON_PATH), out_path=str(vocab_bin))
        corpus_tmp.unlink(missing_ok=True)

    tokenizer = Tokenizer.from_file(str(TOKENIZER_JSON_PATH))
    pad_id = tokenizer.token_to_id("<|pad|>") or 0

    # 3. Xuat train.bin (Pre-train van ban thuan)
    pretrain_ids = []
    for card in rag_cards:
        pretrain_ids.extend(tokenizer.encode(card + "\n").ids)
    tokens_arr = np.array(pretrain_ids, dtype=np.uint16)
    split_idx = max(1, int(len(tokens_arr) * 0.9))
    tokens_arr[:split_idx].tofile(PROCESSED_PATH / "train.bin")
    tokens_arr[split_idx:].tofile(PROCESSED_PATH / "val.bin")

    # 4. Xuat sft_x.bin & sft_y.bin (Dong goi nguyen mau SFT)
    cfg = KhoaiConfig.from_profile(profile)
    all_x, all_y = [], []
    for item in sft_records:
        x_row, y_row = encode_sft_sample(tokenizer, item, cfg.max_seq_len, pad_id)
        all_x.append(x_row)
        all_y.append(y_row)

    if all_x:
        np.array(all_x, dtype=np.uint16).tofile(PROCESSED_PATH / "sft_x.bin")
        np.array(all_y, dtype=np.int32).tofile(PROCESSED_PATH / "sft_y.bin")
        print(f"[DONE] Da dong goi {len(all_x)} mau SFT (seq_len={cfg.max_seq_len}) vao sft_x.bin & sft_y.bin")


def generate_cpp_spec_header(
    spec_path: Path = Path("data/config/fx590_spec.json"),
    out_hpp: Path = Path("core/include/fx590_spec.hpp"),
) -> None:
    """Sinh header C++ constexpr tu data/config/fx590_spec.json (Single Source of Truth)."""
    with open(spec_path, "r", encoding="utf-8") as f:
        spec = json.load(f)

    tags = spec["tags"]
    const_map = {c["symbol"].lower(): c["symbol"].lower() for c in spec["constants"]}

    lines = [
        "#pragma once",
        "// AUTO-GENERATED FROM data/config/fx590_spec.json - DO NOT EDIT MANUALLY",
        "#include <cstddef>",
        "#include <string_view>",
        "",
        "namespace khoai::fx590_spec {",
        "",
        f'inline constexpr std::string_view CALC_OPEN    = "{tags["calc_open"]}";',
        f'inline constexpr std::string_view CALC_CLOSE   = "{tags["calc_close"]}";',
        f'inline constexpr std::string_view RESULT_OPEN  = "{tags["result_open"]}";',
        f'inline constexpr std::string_view RESULT_CLOSE = "{tags["result_close"]}";',
        "",
        "// Hang so",
        f'inline constexpr std::string_view CONST_PI = "{const_map.get("pi", "pi")}";',
        f'inline constexpr std::string_view CONST_E  = "{const_map.get("e", "e")}";',
        "",
        "// Ham khoa hoc",
    ]

    for fn in spec["functions"]:
        name = fn["name"].lower()
        lines.append(f'inline constexpr std::string_view FN_{name.upper()} = "{name}";')

    lines.append("")
    lines.append("// Che do giai toan (Modes)")
    for m in spec["modes"]:
        name = m["name"].lower()
        lines.append(f'inline constexpr std::string_view MODE_{name.upper()} = "{name}";')

    lines.extend(["", "} // namespace khoai::fx590_spec", ""])

    out_hpp.parent.mkdir(parents=True, exist_ok=True)
    out_hpp.write_text("\n".join(lines), encoding="utf-8")
    print(f"[DONE] Da dong bo {out_hpp} tu {spec_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", type=str, default="dev", choices=["dev", "mid", "plus", "prod"])
    parser.add_argument("--keep-tokenizer", action="store_true", help="Giu nguyen BPE Tokenizer hien tai")
    args = parser.parse_args()
    build_dataset(profile=args.profile, keep_tokenizer=args.keep_tokenizer)
    generate_cpp_spec_header()