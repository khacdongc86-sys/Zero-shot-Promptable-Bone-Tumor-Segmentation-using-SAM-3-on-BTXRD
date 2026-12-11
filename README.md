# Zero-shot Promptable Bone Tumor Segmentation using SAM 3 on BTXRD

Bài tập lớn môn Thị giác máy tính. Đánh giá khả năng **zero-shot** của **SAM 3** (Meta, 2025) trong phân đoạn u
xương trên ảnh X-quang của bộ dữ liệu **BTXRD** với ba loại prompt **Point**, **Box**, **Text**; so sánh với
**SAM 2.1** và phân tích ca thất bại ở **khối u nhỏ**, **ranh giới mờ**, **tổn thương sát vỏ xương**.

> Không có bước huấn luyện: mọi mô hình dùng trọng số gốc. Prompt point/box được mô phỏng từ mask ground truth
> (giống người dùng click / kéo khung); text prompt là chuỗi cố định.

## Chạy nhanh trên Google Colab

Mở [`notebooks/colab_run_all.ipynb`](notebooks/colab_run_all.ipynb) trên Colab và chạy lần lượt các ô.
Notebook clone repo này, khôi phục dữ liệu và kết quả từ Google Drive, kiểm tra từng thí nghiệm đã chạy xong chưa,
rồi sinh lại toàn bộ bảng, kiểm định, hình, gallery ca thất bại và demo. Mặc định **không chạy lại mô hình**
(`RUN_MISSING = False`); bật lên thì chỉ các ảnh còn thiếu được chạy tiếp.

Thư mục Drive mà notebook dùng (đổi biến `DRIVE` nếu khác):

```
MyDrive/Thi_giac_may_tinh/BTL/
├── BTXRD.zip          # bộ dữ liệu gốc tải từ figshare
├── processed/         # do scripts/prepare_data.py tạo (index.csv, masks/, ...)
└── results/{main,ablations}/   # CSV từng ảnh, pred_masks/, log, summary/
```

## Cấu trúc

```
btxrd/                thư viện
  data.py             đọc BTXRD (LabelMe JSON + dataset.xlsx), raster mask, tiền xử lý (CLAHE, ...)
  prompts.py          sinh point (center / random, k dương, n âm) và box (khít, nới, lệch)
  models.py           wrapper SAM 3 (point/box + text), SAM 2.1, SAM, MedSAM, G-DINO + SAM 2.1, dummy
  metrics.py          Dice, IoU, Precision, Recall, HD95 (px và % đường chéo ảnh)
  difficulty.py       đặc trưng độ khó: kích thước, độ tương phản biên, vị trí so với vỏ xương
  results.py          đọc CSV kết quả, chọn đúng biến thể có mask đã lưu
  viz.py, viewer.py   vẽ overlay; trình xem kết quả trong notebook (ipywidgets)
scripts/
  prepare_data.py     -> data/processed/index.csv, masks/
  run_eval.py         chạy thí nghiệm theo YAML; resume; --status xem tiến độ không cần GPU
  summarize.py        bảng chính, phân tầng, Wilcoxon, hồi quy logistic, hình
  failure_gallery.py  lưới ảnh ca thất bại theo nhóm khó
  manual_review.py    kiểm chứng nhãn heuristic bằng đánh giá tay (Cohen's kappa)
  count_params.py     số tham số mô hình (cho bảng độ phức tạp)
  demo_figure.py      hình GT | Point | Box | Text cho slide
  demo_app.py         app Gradio tương tác
configs/
  main.yaml           thực nghiệm chính: SAM 3 point/box/text, SAM 2.1 point/box
  ablations.yaml      A1 số/kiểu điểm, A2 chất lượng box, A3 câu text × ngưỡng, A4 CLAHE (240 ảnh có u)
  extra_baselines.yaml  SAM ViT-H, MedSAM, G-DINO + SAM 2.1 (có code, không chạy trong báo cáo)
  smoke.yaml          kiểm thử pipeline không cần GPU (mô hình dummy)
notebooks/colab_run_all.ipynb
tests/                unit test + sinh dữ liệu giả lập cùng cấu trúc BTXRD
```

## Cài đặt và chạy cục bộ

```bash
git clone https://github.com/khacdongc86-sys/Zero-shot-Promptable-Bone-Tumor-Segmentation-using-SAM-3-on-BTXRD.git sam3-btxrd
cd sam3-btxrd
pip install -r requirements.txt
huggingface-cli login     # cần được cấp quyền https://huggingface.co/facebook/sam3 (checkpoint gated)
```

SAM 3 được gọi qua bản port chính thức trong 🤗 Transformers (`Sam3TrackerModel` cho point/box, `Sam3Model` cho
text) với checkpoint `facebook/sam3`; SAM 2.1 dùng `facebook/sam2.1-hiera-large`.

Dữ liệu: tải BTXRD từ figshare (Yao et al., *Scientific Data* 2025, CC BY 4.0,
https://figshare.com/articles/dataset/27865398), giải nén vào `data/raw/BTXRD`, rồi:

```bash
python scripts/prepare_data.py --root data/raw/BTXRD --out data/processed

python tests/test_core.py                                     # unit test
python scripts/run_eval.py --config configs/smoke.yaml        # thử pipeline, không cần GPU

python scripts/run_eval.py --config configs/main.yaml         # thực nghiệm chính (GPU)
python scripts/run_eval.py --config configs/ablations.yaml    # ablation (GPU)
python scripts/run_eval.py --config configs/main.yaml --status

python scripts/summarize.py --runs results/main --index data/processed/index.csv \
    --focus sam3_point sam3_box 'sam3_text "bone tumor" t=0.1 top1' sam2_point sam2_box \
    --pairs sam3_point::sam2_point sam3_box::sam2_box
python scripts/summarize.py --runs results/ablations --index data/processed/index.csv \
    --pairs abl_pt_3pos_2neg::abl_pt_1pos abl_box_exp20::abl_box_tight
python scripts/failure_gallery.py --run results/main --exp sam3_box --index data/processed/index.csv
```

Kết quả: `results/<run>/<exp>.csv` (một dòng / ảnh / biến thể), `pred_masks/`, `run_*.log`, `env.json`,
`config_used.yaml`, `summary/*.md|png`.

## Giao thức đánh giá

| Mục | Thiết lập |
|---|---|
| Tập đánh giá | 1.867 ảnh có u (đều có polygon); zero-shot nên không chia train/test; thêm 300 ảnh bình thường để đo dương tính giả của text prompt |
| Point | 1 điểm dương tại điểm "sâu nhất" trong tổn thương (cực đại distance transform); mỗi instance 1 object |
| Box | bbox khít của từng instance |
| Text | `"bone tumor"`, ngưỡng 0.1 / 0.3 / 0.5; chế độ `all` (mọi vùng ≥ ngưỡng) và `top1` (vùng điểm cao nhất) |
| Chọn mask | multimask (3 ứng viên) → chọn theo IoU tự dự đoán (`score`); `oracle` = ứng viên khớp GT nhất (cận trên) |
| Metric | Dice, IoU, Precision, Recall theo ảnh (hợp các instance); HD95 (px và % đường chéo); dự đoán rỗng → HD95 = đường chéo ảnh |
| Ca thất bại | Dice < 0.5 |
| Ablation | 240 ảnh có u chọn ngẫu nhiên (seed 42); mỗi nhóm chỉ đổi một yếu tố |
| Tái lập | seed 42; prompt ngẫu nhiên có seed theo từng ảnh (CRC32 mã ảnh); log ghi phiên bản thư viện và GPU |

## Kết quả chính

Google Colab, Tesla T4, float32. Số liệu lấy từ `results/main/summary/` và `results/ablations/summary/`.

| Prompt | Mô hình | n | Dice (mean ± std) | Dice 95% CI | Precision | Recall | HD95 trung vị (px) | Fail% |
|---|---|---|---|---|---|---|---|---|
| Box | SAM 3 (score) | 1867 | 0.843 ± 0.110 | [0.838, 0.848] | 0.896 | 0.825 | 19.7 | 2.3 |
| Box | SAM 3 (oracle)* | 1867 | 0.885 ± 0.059 | [0.882, 0.887] | 0.888 | 0.891 | 16.4 | 0.0 |
| Box | SAM 2.1 | 1867 | 0.831 ± 0.118 | [0.825, 0.836] | 0.805 | 0.896 | 26.6 | 2.2 |
| Point | SAM 3 (score) | 1867 | 0.376 ± 0.299 | [0.363, 0.389] | 0.343 | 0.861 | 431.0 | 66.7 |
| Point | SAM 3 (oracle)* | 1867 | 0.576 ± 0.265 | [0.564, 0.589] | 0.596 | 0.768 | 123.9 | 33.5 |
| Point | SAM 2.1 | 1867 | 0.302 ± 0.305 | [0.289, 0.316] | 0.267 | 0.908 | 584.9 | 74.0 |
| Text "bone tumor" | SAM 3, top-1 | 1867 | 0.116 ± 0.243 | [0.105, 0.127] | 0.153 | 0.314 | 669.3 | 89.7 |
| Text "bone tumor" | SAM 3, mọi vùng ≥ 0.1 | 1867 | 0.045 ± 0.154 | [0.038, 0.051] | 0.046 | 0.154 | 1743.7 | 96.5 |

\* oracle chọn ứng viên khớp ground truth nhất: chỉ là cận trên, không phải kết quả dùng được trong thực tế.
Fail% = tỉ lệ ảnh có Dice < 0.5.

Kiểm định Wilcoxon cặp trên cùng 1.867 ảnh: SAM 3 − SAM 2.1 = **+0.074** Dice với point (p = 1.13e-69) và
**+0.013** với box (p = 3.89e-10).

Ablation (240 ảnh có u):

| Nhóm | Cấu hình | Dice | ΔDice so với mốc (Wilcoxon p) |
|---|---|---|---|
| A1 | 1 điểm dương (mốc) | 0.358 ± 0.276 | — |
| A1 | 3 điểm dương | 0.431 ± 0.291 | +0.073 (7.82e-08) |
| A1 | 5 điểm dương | 0.527 ± 0.288 | — |
| A1 | 3 dương + 2 âm | 0.614 ± 0.254 | +0.256 (5.10e-27) |
| A1 | 1 điểm, chọn ứng viên thứ nhất | 0.545 ± 0.252 | — |
| A2 | Box khít (mốc) | 0.840 ± 0.104 | — |
| A2 | Box nới 10 % | 0.828 ± 0.120 | -0.012 (2.10e-03) |
| A2 | Box nới 20 % | 0.716 ± 0.193 | -0.123 (3.88e-26) |
| A2 | Box lệch 10 % | 0.827 ± 0.120 | -0.012 (3.01e-05) |

Tóm tắt: box là prompt duy nhất cho kết quả dùng được; point thất bại chủ yếu ở bước xếp hạng mask (SAM 3 chọn mask
quá lớn, thường là cả đoạn xương) và cải thiện mạnh khi thêm điểm âm; text "bone tumor" gần như không phân biệt được
ảnh có u với ảnh bình thường.

## Lưu ý

* Nhãn "sát vỏ xương" và "ranh giới mờ" là **heuristic** (BTXRD không có mask xương); `manual_review.py` đo mức
  đồng thuận với đánh giá bằng mắt.
* HD95 tính theo pixel vì BTXRD không có pixel spacing; báo cáo thêm HD95 chuẩn hoá theo đường chéo ảnh.
* `run_eval.py` chỉ lưu mask của biến thể đầu tiên mỗi thí nghiệm (point/box: `score`; text: câu đầu, ngưỡng
  nhỏ nhất, chế độ `all`); gallery và trình xem kết quả dùng đúng biến thể đó.
* Cấu hình `dummy_*` chỉ để kiểm thử, **không** dùng làm kết quả.

## Trích dẫn

- Carion et al., *SAM 3: Segment Anything with Concepts*, 2025.
- Yao et al., *A Radiograph Dataset for the Classification, Localization, and Segmentation of Primary Bone Tumors*,
  Scientific Data 12, 2025. doi:10.1038/s41597-024-04311-y
- Ravi et al., *SAM 2: Segment Anything in Images and Videos*, 2024; Kirillov et al., *Segment Anything*, ICCV 2023;
  Ma et al., *MedSAM*, Nat. Commun. 2024; Liu et al., *Grounding DINO*, ECCV 2024.
