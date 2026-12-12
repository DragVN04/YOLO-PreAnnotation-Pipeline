# YOLO Pre-Annotation Pipeline — MVP V1

**Tài liệu bàn giao cho AI Coding Agent (Codex / VS Code)**\
**Repository:** `D:\AI20K\YOLO-PreAnnotation-Pipeline`\
**Ngày khảo sát:** 06/12/2026. Phạm vi: nâng cấp dashboard local có sẵn, không xây lại pipeline.

## 1. Mục tiêu và phạm vi

Tạo một giao diện demo thực sự hoạt động cho mentor: chọn ảnh giao thông → YOLO26 tạo pre-label → xem bbox/class/confidence → tải annotation hoặc gửi sang CVAT → xem chất lượng và so sánh Manual với AI-assisted. Giao diện là lớp điều phối, không thay thế CVAT. AutoQC, training, fine-tuning, đăng nhập, database, triển khai cloud và phân quyền không thuộc V1. Ưu tiên một luồng end-to-end ổn định hơn nhiều màn hình chưa hoạt động.

- Người dùng chính: sinh viên demo và người chuẩn bị dữ liệu annotation.
- Chạy local Windows, FastAPI + HTML/CSS/JavaScript hiện tại. Không đổi sang React/Streamlit nếu không có lý do cần thiết được người dùng chấp nhận.
- Tái sử dụng output thật, không hardcode số liệu báo cáo. Dữ liệu mô phỏng phải tách riêng; dữ liệu chưa có hiển thị N/A, không biến null thành 0.
- Tiếng Việt cho UI, giữ các thuật ngữ kỹ thuật tiếng Anh nhất quán. Mockup tiếng Anh chỉ minh họa bố cục.

## 2. Hiện trạng đã đọc từ repository

Các đường dẫn dưới đây tồn tại lúc khảo sát, không phải cấu trúc giả định. Agent phải xác minh lại working tree trước khi chỉnh sửa.

```text
YOLO-PreAnnotation-Pipeline/
├── dashboard/
│   ├── index.html
│   ├── dashboard.css
│   └── dashboard.js
├── scripts/
│   ├── dashboard.py
│   ├── inference.py
│   ├── dataset_statistics.py
│   ├── taxonomy_report.py
│   ├── prepare_gt.py
│   ├── evaluate.py
│   ├── calibrate.py
│   ├── visualize_gt.py
│   ├── prepare_pilot.py
│   ├── summarize_pilot.py
│   └── benchmark.py
├── src/
│   ├── taxonomy_mapper.py
│   ├── confidence.py
│   ├── calibration.py
│   ├── evaluation_io.py
│   ├── evaluation_metrics.py
│   ├── cvat_archives.py
│   ├── cvat_publish.py
│   ├── benchmark_audit.py
│   ├── benchmark_report.py
│   └── correction_analysis.py
├── configs/
│   ├── taxonomy.yaml
│   ├── inference.yaml
│   ├── calibration.yaml
│   └── calibrated_inference.yaml
├── outputs/
├── reports/taxonomy/
├── tests/
├── requirements.txt
├── README.md
└── yolo26n.pt
```

### 2.1 Backend hiện tại

`scripts/dashboard.py` dùng FastAPI, static frontend từ `dashboard/`, một `ThreadPoolExecutor(max_workers=1)`, lock, ghi `run.json` nguyên tử, khôi phục trạng thái khi server chạy lại. `RunInput` có `source`, `name`, `image_limit` (1–100), `send_to_cvat`. Nguồn `pilot`, `val`, và `local` nếu cấu hình `DASHBOARD_IMAGES_DIR`. Pilot tối đa 10 ảnh thực tế. Mỗi run snapshot ảnh rồi gọi `sys.executable -m scripts.inference` bằng danh sách đối số; không chạy shell. Hiện checkpoint `yolo26n.pt`, imgsz 640, batch 8, device auto, confidence config `configs/calibrated_inference.yaml`. Run lưu tại `outputs/dashboard/<run_id>/`, gồm ảnh, `run.json`, `inference.log`, `prelabels/`.

API hiện có (giữ tương thích):

| Method | Route | Chức năng |
|---|---|---|
| GET | `/` | HTML |
| GET | `/api/config` | Nguồn ảnh, CVAT configured |
| GET | `/api/runs` | Danh sách trạng thái run và summary |
| POST | `/api/runs` | Tạo run, trả 202 |
| POST | `/api/runs/{run_id}/cvat` | Queue publish/retry, trả 202 |
| GET | `/api/runs/{run_id}/log` | Log inference |
| GET | `/api/benchmark` | **Hiện đọc calibration validation**, không phải Manual vs AI-assisted |

Trạng thái inference: `queued/running/done/failed`; CVAT: `idle/queued/uploading/importing/ready/failed`. Frontend đã polling, hiển thị thống kê theo lớp, log và link CVAT khi ready. Giữ nguyên cơ chế phục hồi/retry và origin check / TrustedHostMiddleware. Một run đã lưu `8499b5d11677452788ceb502b59d9993` có `status=done`, `cvat_status=failed` tại thời điểm khảo sát; chưa xác định nguyên nhân hoặc thử gửi lại. Không tự tạo task CVAT thật khi chạy test. Đừng sửa/xóa run cũ.

### 2.2 Nguồn artifact (đọc từ server)

| Màn hình | Nguồn ưu tiên / schema cần kiểm tra |
|---|---|
| Dataset | `reports/taxonomy/mapping_report.json`, `.csv`, `configs/taxonomy.yaml` |
| Run results | `outputs/dashboard/<run_id>/run.json`, `images/`, `prelabels/labels/`, `prelabels/predictions.csv`, `prelabels/inference_summary.json` |
| Baseline evaluation | `outputs/evaluation/baseline_metrics.json`, `per_class_metrics.csv`, `per_image_metrics.csv`, `error_analysis.json`, `evaluation_report.md` |
| Visual QA | `outputs/gt_visualization/review_index.csv`, `review_summary.json`, `comparisons/` |
| Calibration | `outputs/calibration/`, `configs/calibrated_inference.yaml` |
| Independent validation | `outputs/calibration_validation/baseline_vs_calibrated.csv`, `baseline_vs_calibrated_per_class.csv`, `validation_metrics.json`, `validation_report.md` |
| Pilot benchmark | `outputs/benchmark_20261206-181831/` (đã đọc) hoặc `outputs/benchmark/` nếu chọn run đó; `benchmark_summary.json`, `benchmark_comparison.csv`, `correction_summary.json`, `per_class_comparison.csv`, `per_image_comparison.csv`, `recall_error_analysis.json`, `benchmark_report.md`, `plots/`, `visualizations/` |
| CVAT pilot | `outputs/cvat_pilot/ai_assisted_yolo.zip`, `ai_assisted_images.zip`, `manual_images.zip`, `annotation_log.csv`, `exports/` |

Không suy đoán timestamp mới nhất chỉ dựa trên tên: cho phép chọn artifact run hợp lệ, hiển thị ID/timestamp/nguồn của báo cáo. Không trộn metric từ các run khác nhau. Với `predictions.csv`, README xác nhận `label_file` và `label_line` (1-based) liên kết confidence với từng dòng nhãn YOLO; xác minh các cột thực tế trước khi parse. File YOLO có 5 cột, không thêm confidence vào đó. `run.json` public API không trả toàn bộ nội dung hoặc đường dẫn tuyệt đối; dùng DTO giới hạn trường.

### 2.3 Taxonomy và cấu hình thực tế

| Project ID | Class BDD100K | COCO ID | Confidence per-class hiện tại |
|---:|---|---:|---:|
| 0 | person | 0 | 0.10 |
| 1 | bike | 1 | 0.10 |
| 2 | car | 2 | 0.10 |
| 3 | motor | 3 | 0.10 |
| 4 | bus | 5 | 0.10 |
| 5 | train | 6 | 0.10 |
| 6 | truck | 7 | 0.30 |
| 7 | traffic light | 9 | 0.15 |

`rider`, `traffic sign` ngoài phạm vi V1. Không làm mất GT gốc. Ngưỡng global trong YAML hiện là 0.10, baseline 0.25. Đọc cấu hình thật lúc chạy; bảng trên chỉ là snapshot kiểm tra. Không tự điều chỉnh ngưỡng hoặc training.

## 3. Design system và mockup

Phong cách: dashboard kỹ thuật hiện đại, dark theme, nền #11161F, sidebar #151C28, panel #192231, viền #303B4B, text #E6EAF1, secondary #9AA9BC, accent #2563EB. Xanh lá cho thành công, cam cho cảnh báo, đỏ cho lỗi; không dùng màu làm tín hiệu duy nhất. Font system-ui hỗ trợ tiếng Việt; cỡ chữ nội dung 14–16px, heading 24–28px; padding 16–24px, gap 12–16px. Bố cục desktop 1280px, sidebar 210–230px và vùng nội dung co giãn; responsive, focus rõ, keyboard navigation, không cắt số liệu.

Các hình sau là **wireframe trực quan**, không phải ảnh chụp ứng dụng đã triển khai và không phải nguồn dữ liệu. Nếu mockup khác đặc tả hoặc artifact hiện tại, ưu tiên chức năng và artifact thật. Biểu tượng/nhãn và số liệu placeholder phải thay bằng dữ liệu thực. Có thể gom Overview và Dataset nếu cần giảm độ phức tạp.

### Overview

![Overview mockup](assets/01-overview.png)

### Inference / kết quả theo ảnh

![Inference mockup](assets/02-inference.png)

### Benchmark

![Benchmark mockup](assets/03-benchmark.png)

## 4. Đặc tả màn hình và hành vi

| Mục | Nội dung | Ưu tiên |
|---|---|---|
| Tổng quan | Pipeline, nguồn ảnh, model/config, số run, tình trạng CVAT và shortcut | P0 |
| Inference & Run history | Tạo run, kết quả thực tế, xem ảnh/bbox/confidence, download | P0 |
| CVAT | Gửi run đã hoàn thành, trạng thái, retry, mở task khi ready, tải gói offline | P0 |
| Benchmark | Manual vs AI-assisted, trước/sau human correction, báo cáo, limitation | P0 |
| Evaluation | Baseline và ảnh so sánh GT vs Prediction từ artifact đã lưu | P1 |
| Calibration | Validation độc lập, bảng/plot và config theo class | P1 |
| Dataset | Mapping 8 class, phân bố, cảnh báo dữ liệu ngoài scope | P1 |

P0 phải hoạt động end-to-end; P1 là màn hình đọc artifact, không cần chạy lại các thuật toán nặng qua web. Không bắt buộc API mới cho chạy calibration/evaluation hoặc tạo pilot nếu chức năng đọc báo cáo đủ cho demo.

### 4.1 Tổng quan

- Header tên dự án, phiên bản V1; sidebar điều hướng đến các mục, không chỉ cuộn đến cùng một panel nếu nội dung quá dài. Giữ mục Lịch sử chạy rõ ràng (tab phụ trong Inference hoặc menu riêng).
- Hiển thị model đang cấu hình, 8 class lấy từ taxonomy, nguồn ảnh, số run completed/failed, tình trạng CVAT configured/không configured. Không nhầm configured với đã kết nối thành công.
- Sơ đồ Dataset → Inference → Pre-label → CVAT Human Correction → Evaluation/Benchmark; calibration là bước tối ưu cấu hình dựa trên GT, không phải bước bắt buộc cho từng ảnh mới.
- Nút “Chạy pre-label” mở Inference; “Xem benchmark” mở Benchmark. Tiến độ chỉ tính từ trạng thái thật, không hardcode % hoàn thành project.

### 4.2 Inference và lịch sử chạy (chức năng trọng tâm)

- Hiển thị các nguồn Train, Validation, Test, Pilot và thư mục local có ảnh. Đếm ảnh theo nguồn, hiển thị khả năng dùng nhãn gốc và cho xử lý một phần hoặc toàn bộ. `configs/processing.yaml` đặt giá trị mặc định và ngưỡng xác nhận lượt lớn. Ảnh riêng lấy từ đường dẫn cấu hình trên server.
- Dùng `yolo26n.pt` và Per-class đã calibration theo mặc định. Cài đặt nâng cao cho phép chọn First hoặc Random có seed, cấu hình confidence, kích thước ảnh, số ảnh mỗi lô, YOLO batch và thiết bị. Ghi danh sách đã chọn và cấu hình hiệu lực vào manifest của lượt chạy.
- Một worker dùng lại model giữa các lô. Mỗi lô ghi checkpoint để khởi động lại từ lô chưa lưu. Tiến độ đếm ảnh đã xử lý, ảnh lỗi, ảnh chưa chạy và bbox thực tế. Trạng thái gồm chờ, đang chạy, hoàn thành, hoàn thành một phần và thất bại. Kết quả ghi thời gian inference, thiết bị và phân bố theo lớp.
- Với lượt có kết quả: chọn ảnh thu nhỏ hoặc dùng hai nút mũi tên ở hai bên ảnh để xem lần lượt. Gallery tự tải nhóm ảnh kế tiếp và hiển thị ảnh gốc kèm overlay bbox. Dùng SVG ở đúng hệ tọa độ ảnh, chuyển `xc,yc,w,h` chuẩn hóa thành pixel. Bảng class, confidence, bbox, bộ lọc class và nút bật tắt bbox/label. Nếu confidence thiếu, ghi N/A. File label rỗng hiển thị “Không có prediction”. Lượt hoàn thành một phần vẫn giữ kết quả các lô đã lưu.
- Nút download labels/predictions và gói YOLO tương thích CVAT. Dùng chức năng archive sẵn có nếu phù hợp, giữ chính xác ảnh/nhãn/class ordering; phân biệt file YOLO 5 cột và metadata confidence. Không tạo nút download trống.
- Reload vẫn giữ được lịch sử, mở lại run cũ và kết quả. Không ghi đè output cũ hoặc raw dataset.

### 4.3 CVAT Integration

- Tái sử dụng `src/cvat_publish.py` và POST `/api/runs/{run_id}/cvat` với trạng thái thật từ lượt chạy. Tự gửi khi người dùng chủ động đánh dấu và lượt hoàn tất trong giới hạn ảnh mỗi task. Lượt lớn dùng gói ZIP offline chia phần theo cấu hình. Khi chưa có token, cho tải ZIP offline và hiển thị cách cấu hình CVAT.
- Khi upload/import đang chạy: hiển thị trạng thái, không tạo yêu cầu lặp. Khi failed: hiển thị lỗi đã lọc secrets, nút retry dùng logic hiện có. Khi ready: link “Mở trong CVAT” đúng task từ API, mở tab mới. Không báo ready trước xác nhận import.
- Kiểm tra trạng thái thất bại đã ghi nhận ở mục 2; không suy đoán nguyên nhân. Kiểm thử integration với mock client và hướng dẫn smoke test thật có chủ ý, tránh tạo task trùng.
- Human correction diễn ra trên CVAT, không xây editor bbox mới. Có hướng dẫn export CVAT for images 1.1 và vị trí file để chạy benchmark. Nếu thêm upload final export, ghi vào thư mục run riêng, không thay file pilot và không tuyên bố tự đo thời gian.

### 4.4 Evaluation (model trước human correction)

- Đọc baseline metrics, micro/macro nếu có; chọn run đánh giá đã có dữ liệu đúng cohort. Hiển thị số ảnh, GT, Pred, TP/FP/FN, Precision/Recall/F1, Mean IoU TP, AP50/mAP50 nếu có, IoU threshold, config. Không nhầm Mean IoU với AP50.
- Bảng per-class, per-image, sắp xếp FN/FP, biểu đồ. Cho xem ảnh đối chiếu GT vs Prediction đã tạo từ `visualize_gt.py`, chỉ dùng khi xem QA. Không gắn ảnh GT của cohort khác vào run hiện tại.
- Ảnh upload ngoài BDD100K không có GT thì chỉ xem prediction; không tự sinh metrics. Không đưa GT lên màn hình annotate để tránh nhìn đáp án khi đo pilot.

### 4.5 Calibration (tối ưu ngưỡng, không training)

- Hiển thị global/per-class config đã lưu, class fallback (nếu báo cáo có ghi), sweep và đồ thị hiện có nếu artifact hợp lệ. Gắn nhãn tập chọn ngưỡng và validation độc lập riêng biệt.
- Bảng validation 3 cấu hình Baseline, Global, Per-class: Precision, Recall, F1, TP/FP/FN, Correction Cost, giảm cost. `cost_reduction_pct` đã là đơn vị phần trăm, không nhân 100 lần nữa. Cost là **ước lượng theo trọng số**, không phải Time Saved thực tế.
- Giữ API `/api/benchmark` cũ nếu frontend/khách khác dùng; đổi tên mục UI hiện tại thành Calibration Validation và tạo API riêng cho Human Benchmark. Không ghi đè kết quả calibration.

### 4.6 Benchmark Manual vs AI-assisted

- Đọc cùng một benchmark run nhất quán. Hiển thị rõ “Pilot — 10 cặp / 20 ảnh”, IoU 0.5, trạng thái chưa phải benchmark chính thức.
- Bảng so sánh TP/FP/FN, Precision/Recall/F1, Mean IoU, số ảnh, GT, final bbox, thời gian annotation/review/tổng, Time Saved, Correction Rate. Hiển thị Correction/Acceptance/Addition Rate ở AI-assisted; Manual N/A nếu không áp dụng.
- Biểu đồ nhóm Manual vs AI-assisted, breakdown giữ nguyên/chỉnh/xóa/thêm; F1 trước/sau human correction trên cùng ảnh AI-assisted. Cảnh báo Recall thấp, nhiều GT nhỏ chưa khớp. Các tỷ lệ correction suy từ snapshot không phải số thao tác thực tế.
- Nếu CSV timing rỗng, sai cột hoặc có marker synthetic, hiển thị N/A và lý do, không vẽ biểu đồ thời gian thực tế. Không suy Time Saved từ correction cost hoặc thời gian inference. Không coi hai nhóm ảnh khác nhau là thí nghiệm tương đương đã chứng minh.
- Có nút download báo cáo markdown, CSV và artifact biểu đồ hợp lệ. Nếu thiếu artifact, hiển thị thông báo và không tạo số liệu giả.

### 4.7 Dataset

- Hiển thị taxonomy 8 class và 2 class BDD ngoài scope; nguồn mapping và split. Phân bố GT theo class, số ảnh, thời tiết nếu có trong báo cáo. Phân biệt số box với số ảnh. Không scan toàn bộ 100k ảnh mỗi lần mở trang.

## 5. Giá trị snapshot để kiểm tra (không hardcode trong UI)

Các số dưới đây lấy từ artifact đã đọc ngày 06/12/2026, dùng để đối chiếu hiển thị, không thay nguồn thực tế.

**Calibration validation, 100 ảnh độc lập, 1433 GT** (`outputs/calibration_validation/baseline_vs_calibrated.csv`):

| Profile | Precision | Recall | F1 | FP | FN | Cost | Giảm cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 76.39% | 29.80% | 42.87% | 132 | 1006 | 1045.6 | 0% |
| Global | 56.69% | 42.01% | 48.26% | 460 | 831 | 969.0 | 7.33% |
| Per-class | 59.72% | 41.17% | 48.74% | 398 | 843 | 962.4 | 7.96% |

**Human pilot** (`outputs/benchmark_20261206-181831/benchmark_comparison.csv`, `benchmark_report.md`):

| Luồng | Ảnh | GT | Bbox cuối | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Manual | 10 | 138 | 77 | 68 | 9 | 70 | 88.31% | 49.28% | 63.26% |
| AI-assisted | 10 | 132 | 75 | 65 | 10 | 67 | 86.67% | 49.24% | 62.80% |

AI-assisted có 93 pre-label: 37 unchanged, 24 adjusted, 32 deleted, 14 added, 75 final; Correction Rate 60.22%, Acceptance 39.78%, Addition 18.67%. F1 trước/sau hiệu chỉnh 51.56% → 62.80%. Time Saved N/A (20 dòng ước lượng/sai định dạng). Đối chiếu báo cáo ghi nhận recall small objects 13.85% Manual và 20.90% AI-assisted; hạn chế về độ khó/cảnh/thời tiết và cỡ mẫu. Không dùng các kết quả này để khẳng định đã tiết kiệm thời gian.

## 6. Gợi ý API bổ sung (đề xuất, không phải endpoint đã có)

Giữ route cũ; chọn tên phù hợp sau khi đọc code. Tránh gọi inference khi mở trang báo cáo.

| Method | Đường dẫn gợi ý | Trả về |
|---|---|---|
| GET | `/api/runs/{run_id}/images` | Manifest ảnh, count, image_id an toàn |
| GET | `/api/runs/{run_id}/images/{image_id}` | Ảnh gốc trong snapshot |
| GET | `/api/runs/{run_id}/images/{image_id}/predictions` | dimensions, project_id, class, bbox, confidence |
| GET | `/api/runs/{run_id}/export` | ZIP nhãn/gói YOLO theo format thực tế |
| GET | `/api/reports` | Danh sách ID báo cáo hợp lệ theo type |
| GET | `/api/reports/{type}/{report_id}` | DTO metrics và provenance |
| GET | `/api/reports/{type}/{report_id}/artifacts/{artifact_id}` | File cho phép: report, csv, plot, QA image |
| GET | `/api/taxonomy` | Mapping và thống kê đã có |
| POST | `/api/runs/upload` | Tùy chọn: tạo run từ upload có validate |

`run_id` UUID hợp lệ; `image_id/report_id/artifact_id` là identifier được server ánh xạ trong danh sách cho phép, không phải đường dẫn bất kỳ. Resolve path dưới thư mục allowlist, từ chối traversal/symlink thoát root. Không mount toàn bộ outputs, data hoặc repo. Không trả .env, PAT, absolute path, raw exception chứa secret. GET đọc dữ liệu không gây mutation. POST origin check như code hiện có, validation bằng Pydantic. Không đưa CVAT token vào frontend, log, JSON, URL hoặc commit. Không đọc/hiển thị nội dung .env. Giữ local host 127.0.0.1; không bật CORS wildcard. Nếu thêm subprocess, dùng fixed command + args whitelist; không shell=True.

## 7. Thứ tự triển khai bắt buộc

1. **Audit trước sửa:** đọc README, git status, dashboard.py/html/css/js, inference CLI, CVAT client, schema các artifact và tests. Chỉ rõ phần tái sử dụng, phần thiếu, plan nhỏ gọn. Không reset/revert thay đổi người dùng.
2. **Nâng cấp shell + report views:** frontend responsive, menu, load thật Dataset/Evaluation/Calibration/Benchmark. Tách đúng hai loại benchmark, bảo toàn API cũ. Hoàn thiện các trạng thái loading/empty/error.
3. **Luồng inference tương tác:** giữ worker hiện có; thêm gallery, bbox overlay, bảng detections, download; bổ sung upload nếu đủ điều kiện. Thử một ảnh thật hoặc lô nhỏ bằng venv hiện tại; tuyệt đối không chạy toàn bộ dataset. Nếu chưa chạy được model, báo lỗi và ghi bước bị chặn.
4. **CVAT:** giữ chức năng publish/retry hiện có, xác minh mock tests, gói offline. Không tự gửi dữ liệu lên CVAT nếu người dùng chưa chủ động yêu cầu trong UI; smoke test thật do người dùng thực hiện theo hướng dẫn.
5. **Kiểm thử và tài liệu:** chạy test hiện có + test mới, smoke test local, kiểm tra UI desktop/mobile, cập nhật README hướng dẫn demo và các hạn chế. Không commit/push nếu chưa được yêu cầu.

## 8. Tiêu chí nghiệm thu (Definition of Done)

- [ ] Chạy được dashboard bằng lệnh PowerShell ở mục 9, không phá chức năng cũ.
- [ ] Chọn nguồn, run 1 ảnh và run lô nhỏ bằng YOLO thật; có run ID, trạng thái, summary và log thật. Không dùng fake inference.
- [ ] Xem lại ảnh từ run đã lưu, bbox đúng tỉ lệ và class, confidence khớp predictions CSV. Ảnh rỗng và thiếu file được xử lý khác nhau.
- [ ] Tải nhãn đúng 5 cột và/hoặc gói CVAT hợp lệ; có thể gửi CVAT khi cấu hình đúng. Mock test xác nhận không gửi lặp và không báo ready sớm.
- [ ] Calibration và human benchmark nằm riêng, đọc từ artifact đúng run. Các số % đúng đơn vị, null không biến thành 0. Time Saved vẫn N/A nếu chưa đo thật.
- [ ] Không trộn cohort/GT, không ghi đè dữ liệu gốc, không lộ token/path tùy ý. Test input bất hợp lệ, traversal, 404, 409, missing report, invalid JSON/CSV, empty prediction, invalid class, resize overlay, retry/reload. Có test chống XSS đối với tên file/run do user cung cấp; validate URL CVAT.
- [ ] Các nút P0 hoạt động, không placeholder không giải thích; P1 thiếu dữ liệu phải nêu rõ. Giao diện có loading/empty/error, keyboard và layout desktop/mobile cơ bản.
- [ ] Chạy toàn bộ unittest; bổ sung test dashboard API bằng cơ chế phù hợp repo (FastAPI TestClient nếu thêm dependency test cần thiết). Mock GPU/CVAT trong unit test, tách smoke test thật. Báo test pass/fail thực tế, không tự nhận đã chạy nếu chưa chạy.
- [ ] README có lệnh khởi động, cấu hình, demo, nguồn dữ liệu, hạn chế, và danh sách file chỉnh sửa. Không bắt buộc thêm framework/database.

## 9. Chạy local và kịch bản demo 3–5 phút

Từ PowerShell tại project root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m uvicorn scripts.dashboard:app --host 127.0.0.1 --port 8000
```

Mở `http://127.0.0.1:8000`. Nếu port 8000 bị chiếm, dùng 8001 và mở đúng URL; không tự kill process khác. Không chạy nhiều worker vì dashboard hiện dùng executor và state local. Môi trường PyTorch/Ultralytics đã chạy trước đây; requirements hiện chưa khai báo chúng, cần xác minh venv và ghi hướng dẫn tái lập, không tự nâng cấp CUDA/PyTorch hoặc tải checkpoint nếu không cần.

Kịch bản: Tổng quan → chọn pilot hoặc 1 ảnh → chạy pre-label → mở ảnh và bật/tắt bbox → download hoặc chủ động gửi CVAT → trình bày Calibration Validation → Benchmark Manual vs AI-assisted → Correction Rate và F1 trước/sau → nói rõ Time Saved chưa đo, Recall thấp. Có phương án dùng run đã lưu để demo offline; phải ghi rõ đó là kết quả đã chạy trước, không giả live. Nếu CVAT không sẵn sàng, tải gói offline và giải thích trạng thái thật.

## 10. Yêu cầu trả kết quả cho người dùng

Sau triển khai, tóm tắt bằng tiếng Việt: các file sửa/thêm; tính năng đã chạy và còn thiếu; API và nguồn artifact; lệnh chạy; kết quả test/smoke thật; cách demo; ảnh chụp màn hình nếu có công cụ browser thực tế; rủi ro CVAT/VRAM/timing/Recall; không tự coi pilot là benchmark chính thức. Hoàn thiện P0 trước P1. Không triển khai AutoQC hoặc training.
