#!/usr/bin/env bash
set -e

PROFILE=${1:-mid}

# Buoc 0: Sinh tap 'all' va train BPE Tokenizer chuan 1 lan duy nhat
python trainer/data/synth_rag_sft.py all
python trainer/data/prepare_corpus.py --profile "$PROFILE"

# Tang 1: Train moi tu dau (KHONG dung --resume) cho trich xuat bien & ly thuyet
python trainer/data/synth_rag_sft.py extract
python trainer/data/prepare_corpus.py --profile "$PROFILE" --keep-tokenizer
python trainer/train.py --profile "$PROFILE" --mode sft --steps 1500

# Tang 2: Train noi tiep (--resume) cho may tinh fx-590
python trainer/data/synth_rag_sft.py calc
python trainer/data/prepare_corpus.py --profile "$PROFILE" --keep-tokenizer
python trainer/train.py --profile "$PROFILE" --mode sft --steps 1500 --resume

# Tang 3: Train noi tiep (--resume) voi final = calc + solve (tuyet doi khong gom extract)
python trainer/data/synth_rag_sft.py final
python trainer/data/prepare_corpus.py --profile "$PROFILE" --keep-tokenizer
python trainer/train.py --profile "$PROFILE" --mode sft --steps 3000 --resume

# Bien dich lai C++
cmake --build build