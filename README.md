# Zero-shot Promptable Bone Tumor Segmentation using SAM 3 on BTXRD

Khảo sát khả năng **zero-shot** của SAM 3 (Meta, 2025) trong phân đoạn u xương trên ảnh X-quang
của bộ dữ liệu **BTXRD** với ba loại prompt: **Point**, **Box**, **Text**; so sánh với baseline
SAM (ViT-H), SAM 2.1, MedSAM và Grounding-DINO + SAM 2.1; phân tích ca thất bại ở
**khối u nhỏ**, **ranh giới mờ** và **tổn thương sát vỏ xương (cortex)**.

> Không có bước huấn luyện: mọi mô hình dùng trọng số gốc. Prompt point/box được mô phỏng
> từ mask ground-truth (giống người dùng click/kéo khung), text prompt là chuỗi cố định.

## Cấu trúc

```
btxrd/            thư viện
  data.py         đọc BTXRD (LabelMe JSON + dataset.xlsx), raster mask, tiền xử lý
  prompts.py      sinh point (center/random, k dương, n âm) và box (nới, lệch)
  models.py       wrapper SAM3 (PVS + text), SAM2.1, SAM, MedSAM, GDINO+SAM2, dummy
  metrics.py      Dice, IoU, Precision, Recall, HD95 (px và % đường chéo ảnh)
  difficulty.py   đặc trưng độ khó: kích thước, độ tương phản biên, vị trí so với vỏ xương
scripts/
  prepare_data.py     -> data/processed/index.csv, masks/, instances.csv
  run_eval.py         chạy thí nghiệm theo YAML, ghi CSV từng ảnh + log, resume được
  summarize.py        bảng chính, bảng phân tầng, Wilcoxon, hồi quy logistic, hình
  failure_gallery.py  lưới ảnh ca thất bại theo nhóm
  manual_review.py    kiểm chứng nhãn heuristic bằng đánh giá tay (Cohen's kappa)
configs/
  main.yaml        SAM 3 vs baseline, 3 loại prompt
  ablations.yaml   A1 số/kiểu điểm, A2 chất lượng box, A3 câu text × ngưỡng, A4 CLAHE
  smoke.yaml       chạy thử pipeline không cần GPU (mô hình dummy)
notebooks/colab_run_all.ipynb   chạy toàn bộ trên Colab
tests/            unit test + sinh dữ liệu giả lập
```

## Cài đặt

```bash
git clone https://github.com/<your-username>/sam3-btxrd.git && cd sam3-btxrd
pip install -r requirements.txt
huggingface-cli login          # cần được cấp quyền truy cập https://huggingface.co/facebook/sam3
```

SAM 3 được gọi qua bản port chính thức trong 🤗 Transformers (`Sam3TrackerModel` cho point/box,
`Sam3Model` cho text) với checkpoint `facebook/sam3` — cùng trọng số với repo
[facebookresearch/sam3](https://github.com/facebookresearch/sam3).

## Dữ liệu

Tải BTXRD từ figshare (Yao et al., *Scientific Data* 2025, CC BY 4.0):

```bash
mkdir -p data/raw
wget -O data/raw/BTXRD.zip "https://figshare.com/ndownloader/files/50653575"
unzip -q data/raw/BTXRD.zip -d data/raw/BTXRD
python scripts/prepare_data.py --root data/raw/BTXRD --out data/processed
```

`prepare_data.py` tự tìm thư mục `images/`, `Annotations/` và `dataset.xlsx` (tìm đệ quy).
Mỗi polygon trong JSON là một instance; rectangle được ghép với polygon tương ứng.

## Chạy

```bash
python tests/test_core.py                                   # unit test
python scripts/run_eval.py --config configs/smoke.yaml      # kiểm tra pipeline (không GPU)

python scripts/run_eval.py --config configs/main.yaml       # thực nghiệm chính
python scripts/run_eval.py --config configs/ablations.yaml  # ablation
python scripts/summarize.py --runs results/main --index data/processed/index.csv \
    --pairs "sam3_point::sam2_point" "sam3_box::sam2_box" "sam3_box::medsam_box"
python scripts/summarize.py --runs results/ablations --index data/processed/index.csv
python scripts/failure_gallery.py --run results/main --exp sam3_box \
    --index data/processed/index.csv --variant-filter "select=='score'"
```

Kết quả: `results/<run>/<exp>.csv` (một dòng/ảnh/biến thể), `run_*.log`, `env.json`,
`config_used.yaml`, `summary/*.md|png`.

## Giao thức đánh giá (tóm tắt)

| Mục | Thiết lập |
|---|---|
| Tập đánh giá | toàn bộ ảnh có u và có polygon (zero-shot nên không cần chia train/test); 300 ảnh bình thường để đo false-positive của text prompt |
| Point | 1 điểm dương tại điểm "sâu nhất" trong tổn thương (cực đại distance transform); mỗi instance 1 object |
| Box | bbox khít của từng instance |
| Text | `"bone tumor"`, ngưỡng 0.1/0.3/0.5; chế độ `all` (mọi instance ≥ ngưỡng) và `top1` |
| Chọn mask | multimask (3 ứng viên) → chọn theo IoU dự đoán (`score`); `oracle` = cận trên |
| Metric | Dice, IoU, Precision, Recall theo ảnh (hợp các instance); HD95 (px, % đường chéo); dự đoán rỗng → HD95 = đường chéo ảnh |
| Ca thất bại | Dice < 0.5 |
| Seed | 42; prompt ngẫu nhiên có seed theo từng ảnh (tái lập được) |

## Lưu ý

* Nhãn "sát vỏ xương" và "ranh giới mờ" là **heuristic** (BTXRD không có mask xương). Hãy chạy
  `manual_review.py` để báo cáo mức đồng thuận với đánh giá bằng mắt.
* HD95 tính theo pixel vì BTXRD không có pixel spacing; độ phân giải ảnh khác nhau nên báo cáo thêm
  HD95 chuẩn hoá theo đường chéo ảnh.
* Cấu hình `dummy_*` chỉ để kiểm thử, **không** dùng làm kết quả.

## Trích dẫn

- Carion et al., *SAM 3: Segment Anything with Concepts*, 2025.
- Yao et al., *A Radiograph Dataset for the Classification, Localization, and Segmentation of Primary Bone Tumors*, Scientific Data 12, 2025. doi:10.1038/s41597-024-04311-y
- Ravi et al., *SAM 2*, 2024; Kirillov et al., *Segment Anything*, ICCV 2023; Ma et al., *MedSAM*, Nat. Commun. 2024; Liu et al., *Grounding DINO*, ECCV 2024.
