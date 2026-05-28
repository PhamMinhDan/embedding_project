# Embedding Project - Vietnamese Semantic Product Search

Project này dùng để fine-tune embedding model cho semantic product search tiếng Việt và đánh giá retrieval quality.

## 1) Cấu trúc thư mục

```text
embedding_project/
├── data/
├── notebooks/
├── scripts/
├── models/
├── outputs/
│   └── evaluation/
├── requirements.txt
└── README.md
```

## 2) Chuẩn bị dữ liệu

Đặt các file sau vào `embedding_project/data/`:

- `train_cleaned.jsonl`
- `valid_cleaned.jsonl`
- `test_cleaned.jsonl`
- `query_product_labels_cleaned.json`
- `merged_products_vi_cleaned.csv`

## 3) Cài thư viện

```bash
pip install -r embedding_project/requirements.txt
```

## 4) Train model

```bash
python embedding_project/scripts/train_embedding_model.py \
  --train embedding_project/data/train_cleaned.jsonl \
  --valid embedding_project/data/valid_cleaned.jsonl \
  --output-dir embedding_project/models \
  --epochs 3 \
  --batch-size 16 \
  --learning-rate 2e-5 \
  --warmup-ratio 0.1
```

Model cuối được lưu tại:

- `embedding_project/models/minilm_finetuned_final/`

## 5) Evaluate pretrained vs fine-tuned

```bash
python embedding_project/scripts/evaluate_embedding_model.py \
  --test-jsonl embedding_project/data/test_cleaned.jsonl \
  --labels-json embedding_project/data/query_product_labels_cleaned.json \
  --products-csv embedding_project/data/merged_products_vi_cleaned.csv \
  --pretrained-model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
  --finetuned-model embedding_project/models/minilm_finetuned_final \
  --output embedding_project/outputs/evaluation/metrics.json
```

Metrics gồm:

- `Recall@10`
- `Precision@10`
- `MRR@10`
- `NDCG@10`

## 6) Colab notebook

Dùng notebook:

- `embedding_project/notebooks/train_embedding_model.ipynb`

Notebook có đầy đủ các section: setup, mount drive, train, evaluate.
