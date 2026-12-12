# YOLO Pre-Annotation Pipeline

## Dashboard MVP V1

Mở PowerShell tại thư mục gốc. Dùng Python 3.11+ và môi trường PyTorch/Ultralytics đã chạy được YOLO26. Môi trường kiểm thử dùng Python 3.12, PyTorch `2.14.1+cu126` và Ultralytics `8.4.225`. Nếu tạo venv mới, cài bản PyTorch phù hợp với CPU/GPU của máy và Ultralytics có hỗ trợ YOLO26. `requirements.txt` cài các dependency của dashboard, đọc artifact và test. Đặt checkpoint cục bộ `yolo26n.pt` tại thư mục gốc.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m uvicorn scripts.dashboard:app --host 127.0.0.1 --port 8000
```

Mở dashboard ở `127.0.0.1:8000` hoặc dùng `--port 8001` nếu cổng 8000 đang bận. Chạy một worker Uvicorn. Mỗi lần chạy có ID riêng và lưu snapshot ảnh, nhãn, CSV confidence, thống kê và log vào `outputs/dashboard/<run_id>/`. Có thể đặt `DASHBOARD_RUNS_DIR` để dùng thư mục lịch sử khác.

Dữ liệu BDD100K, checkpoint và kết quả chạy nằm trên máy local. Với bản clone mới, đặt ảnh và checkpoint vào đúng vị trí rồi chạy các bước bên dưới để tạo artifact cho từng màn hình.

### Chọn nguồn ảnh và phạm vi xử lý

- **BDD100K · Validation** là nguồn mặc định nếu có ảnh. Dashboard đếm ảnh trực tiếp trong `data/raw/bdd100k/images/100k/{val,train,test}` và các thư mục con. **Pilot** dùng bộ ảnh AI-assisted trong `outputs/cvat_pilot/ai_assisted_images.zip`. Dashboard chỉ hiện nguồn có ảnh và báo nguồn nào có nhãn gốc tương ứng. Tạo nhãn YOLO dùng được cả với nguồn chưa có nhãn gốc.
- Với ảnh riêng, đặt `$env:DASHBOARD_IMAGES_DIR = 'D:\DuLieu\AnhDemo'` trước khi khởi động. Thư mục ảnh được cấu hình trên máy chạy server. Để chọn đúng một ảnh, đặt ảnh đó vào thư mục riêng hoặc đặt biến này tới file ảnh và chọn giới hạn `1`.
- Trong **Tạo nhãn mới**, bấm **Tạo nhãn** để mở hộp cấu hình. Chọn **Một phần dữ liệu** rồi nhập số ảnh, hoặc chọn **Toàn bộ dữ liệu** để dùng cả nguồn. Lượt chạy bắt đầu khi bấm **Bắt đầu tạo nhãn**. Theo cấu hình mặc định, lượt từ 1.000 ảnh cần xác nhận. Số ảnh mặc định là 100 hoặc số ảnh có sẵn nếu nguồn nhỏ hơn.
- **Cài đặt nâng cao** cho phép chọn ảnh theo thứ tự đường dẫn hoặc ngẫu nhiên với seed. Lượt chạy lưu danh sách đã chọn và cấu hình hiệu lực trong `selection.json`. Khi nguồn và tham số lấy mẫu giống nhau, seed cho phép chọn lại cùng danh sách.

### Lô xử lý và độ tin cậy

Mặc định mỗi lô có tối đa 100 ảnh và YOLO xử lý nhóm tối đa 8 ảnh tại một thời điểm ở kích thước 640. Có thể đổi các mặc định và giới hạn trong [`configs/processing.yaml`](configs/processing.yaml). Nguồn dung lượng lớn cần ổ đĩa đủ để giữ snapshot, nhãn và CSV. Nếu GPU thiếu VRAM, giảm **YOLO batch**, giảm kích thước ảnh hoặc chọn **CPU**. `DASHBOARD_DEVICE=cpu` đặt mặc định CPU cho server.

Worker dùng một model cho mỗi lượt, ghi checkpoint trong `chunks/` sau mỗi lô và cộng dồn tiến độ thực tế. Khi khởi động lại server với cùng `DASHBOARD_RUNS_DIR`, lượt đang chờ hoặc dở dang tiếp tục từ lô chưa lưu. Ảnh lỗi được ghi trong nhật ký. Nếu lỗi model hoặc thiếu dung lượng khiến lượt dừng, các lô đã lưu được tổng hợp khi còn đủ dung lượng. Kết quả dùng được hiện trong **Lịch sử chạy** với bbox và confidence. Khi dùng mũi tên để chuyển ảnh, dashboard tự tải nhóm ảnh kế tiếp, mặc định 24 ảnh mỗi nhóm. Lượt đã kết thúc một phần có thể tải nhãn của các ảnh đã xử lý.

Mặc định dashboard áp dụng Per-class từ [`configs/calibrated_inference.yaml`](configs/calibrated_inference.yaml). Mục nâng cao còn có Baseline, ngưỡng tùy chọn và ngưỡng Global đã tối ưu khi có `outputs/calibration/global_inference.yaml` hợp lệ. Dashboard lưu cấu hình thực tế đã dùng vào từng lượt. Các báo cáo Evaluation, Calibration và Benchmark tiếp tục đọc artifact đã lưu riêng.

### Demo mentor trong 3–5 phút

1. Mở **Tổng quan** để giới thiệu model, taxonomy và quy trình gán nhãn. Vào **Tạo nhãn mới** và bấm **Tạo nhãn**. Chọn **BDD100K · Validation**, nhập **10** vào ô **Số ảnh cần xử lý** rồi bấm **Bắt đầu tạo nhãn**. Dùng ảnh thu nhỏ, mũi tên hai bên ảnh và bộ lọc lớp để trình bày bbox cùng confidence.
2. Mở **Xuất nhãn & CVAT**. Tải **Gói YOLO cho CVAT**, **ZIP ảnh gốc**, nhãn YOLO 5 cột hoặc CSV confidence. Nếu đã chuẩn bị CVAT, chủ động bấm **Gửi sang CVAT** và đợi **Mở trong CVAT**. Nếu kết nối chưa sẵn sàng, trình bày cách nhập gói ZIP offline.
3. Mở **Evaluation** để xem baseline, AP50/mAP50 nếu artifact có, rồi chọn ảnh QA đã lưu. Mục QA ghi riêng nguồn prediction và GT. Mở **Calibration**, so sánh Baseline, Global và Per-class trên tập validation độc lập. Correction Cost là ước lượng dựa trên trọng số FP/FN.
4. Mở **Benchmark**, chọn báo cáo pilot và trình bày bảng Manual/AI-assisted, Correction Rate và F1 trước/sau hiệu chỉnh. Các ảnh trong hai nhánh khác nhau, cỡ mẫu nhỏ và Recall thấp, đặc biệt ở vật thể nhỏ. Time Saved của pilot đang là **N/A** vì log có dòng ước lượng và sai định dạng.

Nếu cần demo offline hoặc thiếu checkpoint, bấm **Lịch sử chạy** ở thanh bên rồi chọn một lượt **Hoàn thành** để xem kết quả đã lưu.

### API và nguồn dữ liệu

| Màn hình | API | Artifact |
| --- | --- | --- |
| Tổng quan, Inference, xuất nhãn và CVAT | `/api/config`, `/api/runs`, `/api/runs/{id}/images`, `/api/runs/{id}/images/{image_id}/predictions`, `/api/runs/{id}/export?kind=cvat`, `/api/runs/{id}/cvat`, `/api/runs/{id}/log` | `outputs/dashboard/<run_id>/` |
| Dataset | `/api/taxonomy` | `configs/taxonomy.yaml`, `reports/taxonomy/mapping_report.json` |
| Evaluation và QA | `/api/reports/evaluation/{id}`, `/api/reports/qa/{id}` | `outputs/evaluation*`, `outputs/gt_visualization*` |
| Calibration và validation độc lập | `/api/reports/calibration/{id}`, `/api/reports/validation/{id}` | `outputs/calibration*`, `outputs/calibration_validation*` |
| Benchmark pilot | `/api/reports/benchmark/{id}` | `outputs/benchmark*` |

`GET /api/reports` liệt kê thư mục báo cáo chuẩn và các lượt dạng `_<yyyyMMdd-HHmmss>`. Mỗi trang cho chọn nguồn và tải artifact qua `/api/reports/{type}/{id}/artifacts/{artifact_id}`. API cũ `GET /api/benchmark` vẫn trả về CSV calibration validation theo schema cũ. Report và QA đọc output đã lưu. Ảnh local mới chỉ có prediction nếu chưa chuẩn bị ground truth tương ứng.

### File thay đổi cho MVP V1

- `dashboard/index.html`, `dashboard/dashboard.css`, `dashboard/dashboard.js`, `dashboard/dashboard-ui.js`, `dashboard/dashboard-reports.js` dựng giao diện, điều hướng, gallery, bbox và các màn hình báo cáo.
- `scripts/dashboard.py`, `scripts/inference.py`, `src/dataset_selector.py`, `src/batch_manager.py`, `src/dashboard_runs.py` và `configs/processing.yaml` triển khai nguồn ảnh, xử lý theo lô, checkpoint, phân trang và xuất ZIP.
- `src/evaluation_io.py`, `src/cvat_publish.py` dùng chung bộ nối confidence theo dòng nhãn và kiểm tra dữ liệu task/link CVAT.
- `tests/test_dashboard.py`, `tests/test_dataset_selector.py` và `tests/test_batch_manager.py` kiểm thử API, nguồn ảnh, checkpoint và tổng hợp kết quả.

### Kết nối CVAT Online

Tạo Personal Access Token có quyền đọc và ghi tại **Profile → Security** trong CVAT. Đặt URL gốc và token vào file `.env` ở thư mục dự án. [Hướng dẫn token của CVAT](https://docs.cvat.ai/docs/api_sdk/access_tokens/)

```dotenv
CVAT_SERVER_URL=https://app.cvat.ai
CVAT_ACCESS_TOKEN=<token của bạn>
```

Khởi động hoặc khởi động lại dashboard bằng lệnh PowerShell ở đầu README. Backend đọc cấu hình CVAT từ `.env` mỗi lần khởi động. Nếu đã đặt biến môi trường cùng tên trong PowerShell, giá trị đó được ưu tiên. File dùng tên `CVAT_TOKEN` cũng được hỗ trợ khi chưa đặt `CVAT_ACCESS_TOKEN`. Giữ `.env` trên máy local.

Mặc định CVAT tạo task cá nhân với 8 lớp. Thêm `CVAT_PROJECT_ID` vào `.env` nếu cần đưa task vào project sẵn có và `CVAT_ORG` nếu project thuộc một organization. Các tên lớp của project phải khớp [taxonomy](configs/taxonomy.yaml).

Bật **Gửi sang CVAT sau khi tạo nhãn xong** nếu muốn gửi khi toàn bộ lượt hoàn tất. Mặc định ô này tắt. Với lượt đã có kết quả, vào **Tích hợp CVAT**, chọn lượt và bấm **Gửi sang CVAT**. Khi CVAT xác nhận đã nhập nhãn, dashboard hiện **Mở trong CVAT**. Nếu lần gửi lỗi, **Thử gửi lại** tiếp tục với task và yêu cầu xử lý đã lưu. Xem mục **Requests** trong CVAT nếu upload hoặc import bị từ chối.

Mỗi task nhận tối đa `cvat_task_image_limit` ảnh theo cấu hình dashboard (mặc định 100). Với lượt lớn hơn, mở **Xuất gói YOLO offline** và chọn số phần để tải ZIP ảnh và gói YOLO khớp nhau. Mỗi phần dùng để tạo task thủ công. Luồng nhập nhãn và đối chiếu hiện tại cần bộ nhãn CVAT bao phủ đầy đủ các ảnh thành công của lượt gốc. Việc liên kết nhiều task với cùng một lượt chưa được hỗ trợ.

Sau khi hiệu chỉnh, annotator lưu nhãn và chuyển mọi job gán nhãn sang **Completed**. Trong phần **Nhập nhãn đã hiệu chỉnh**, chọn lượt YOLO gốc rồi lấy trực tiếp từ task đã liên kết qua API, hoặc upload XML/ZIP định dạng **CVAT for images 1.1**. Chế độ API kiểm tra trạng thái job trong CVAT. Với file upload, hãy xuất file sau khi job hoàn tất. Dashboard kiểm tra ảnh và Task ID nếu file có trường đó và lượt chạy đã liên kết CVAT.

Nhãn đã hiệu chỉnh và kết quả đối chiếu lưu trong `outputs/dashboard/<run_id>/corrected_annotations.json`. Bấm **Đánh giá** sau khi nhập để mở trang **Evaluation** với số bbox giữ nguyên, chỉnh, đổi lớp, xóa và thêm so với pre-label gốc của cùng lượt chạy. Link kết quả mở lại được sau khi tải lại dashboard. Bấm **Xem báo cáo baseline** để mở bộ báo cáo YOLO so với ground truth.

Để nhập offline, tải **ZIP ảnh gốc** khi tạo task, khai báo các lớp theo `data.yaml` trong gói YOLO, rồi dùng **Upload annotations → Ultralytics YOLO Detection 1.0** với **Gói YOLO cho CVAT**. Sau khi sửa nhãn, xuất **CVAT for images 1.1** và làm theo mục tổng hợp pilot bên dưới.

## Taxonomy Mapping V1

Bước này định nghĩa 8 lớp Object Detection dùng chung giữa BDD100K và YOLO26 pretrained COCO. Bảng ánh xạ, các lớp ngoài phạm vi và chính sách giữ nhãn được cấu hình trong [configs/taxonomy.yaml](configs/taxonomy.yaml). COCO ID là chỉ số lớp trong `model.names` của [Ultralytics](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml).

### Chạy trên Windows PowerShell

Chạy từ thư mục gốc của dự án với Python 3.11 trở lên.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.taxonomy_report
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Script đọc `bdd100k_labels_images_train.json` và `bdd100k_labels_images_val.json` trong `data/raw/bdd100k/labels/` bằng streaming. Mỗi nhãn có khóa `box2d` được tính một lần. Số bản ghi khớp tên ảnh JPG trên đĩa được ghi riêng trong JSON để đối chiếu với EDA. Kết quả được ghi vào [mapping_report.json](reports/taxonomy/mapping_report.json) và [mapping_report.csv](reports/taxonomy/mapping_report.csv).

### Tra cứu

`TaxonomyMapper.map_bdd(name)` nhận tên lớp BDD100K. `map_coco(class_id_or_name)` nhận COCO ID kiểu số nguyên hoặc tên lớp chính xác. Hai hàm trả về trạng thái và `project_id` khi có ánh xạ. `project_to_sources(project_id)` tra ngược về tên BDD100K, tên COCO và COCO ID.

| Trạng thái | Ý nghĩa |
| --- | --- |
| `MAPPED` | Có Project ID theo bảng V1. |
| `OUT_OF_SCOPE` | Lớp đã biết nằm ngoài 8 lớp V1. |
| `UNKNOWN` | Tên hoặc ID đúng định dạng nhưng vắng trong taxonomy. |
| `INVALID` | Giá trị sai kiểu, thiếu hoặc có định dạng không hợp lệ. |

### Vùng ignore cho benchmark person

`rider` và `traffic sign` có trạng thái `OUT_OF_SCOPE`. Giữ nguyên nhãn gốc và tọa độ `box2d` của `rider` trong `data/raw/` để benchmark có thể dùng vùng này khi đánh giá `person`. Báo cáo đánh dấu các dòng `rider` bằng trường `person_evaluation_ignore`. Việc áp dụng vùng ignore thuộc bước triển khai benchmark sau này.

### Kiểm tra model.names

Script tìm các checkpoint Detection có tên chuẩn `yolo26n.pt`, `yolo26s.pt`, `yolo26m.pt`, `yolo26l.pt` hoặc `yolo26x.pt` ở thư mục gốc và bên trong `models/`. Với tên hoặc vị trí khác, truyền đường dẫn tới checkpoint `.pt` có sẵn. Môi trường chạy cần có `ultralytics` hỗ trợ YOLO26 để đọc checkpoint.

```powershell
.\.venv\Scripts\python.exe -m scripts.taxonomy_report --weights .\models\yolo26n.pt
```

Lệnh đọc metadata của checkpoint cục bộ. Khi thiếu checkpoint, báo cáo ghi `SKIPPED_NO_LOCAL_WEIGHTS`. Khi metadata sai hoặc checkpoint không đọc được, báo cáo ghi chênh lệch hoặc lý do và lệnh trả về mã lỗi.

## Inference tạo pre-label

Chạy từ thư mục gốc với môi trường đã có Ultralytics hỗ trợ YOLO26 và PyTorch. Mặc định script dùng checkpoint cục bộ `yolo26n.pt` và xử lý tối đa **100 ảnh val**. Có thể tăng số ảnh sau khi kiểm tra kết quả của lượt trước.

```powershell
.\.venv\Scripts\python.exe -m scripts.inference --imgsz 640 --output-dir outputs/prelabels_100
.\.venv\Scripts\python.exe -m scripts.inference --max-images 500 --imgsz 640 --output-dir outputs/prelabels_500
.\.venv\Scripts\python.exe -m scripts.inference --all-images --imgsz 640 --output-dir outputs/prelabels_all
```

`--source` nhận một ảnh hoặc thư mục ảnh. Script xét các ảnh trực tiếp trong thư mục, sắp xếp theo tên và áp dụng giới hạn trước khi chạy inference. Dùng `--all-images` để xử lý toàn bộ nguồn, hoặc `--weights` để chọn checkpoint `.pt` khác đã có trên máy. Mặc định `--device auto` dùng GPU CUDA nếu có, hoặc CPU. Chọn đường dẫn `--output-dir` mới cho mỗi lần chạy để giữ các kết quả trước.

- `labels/` chứa nhãn YOLO 5 cột `project_id xc yc w h`, với tọa độ đã chuẩn hóa. Ảnh không có dự đoán có file nhãn rỗng.
- `predictions.csv` chứa confidence cho mỗi bbox. Cột `label_file` và `label_line` (đếm từ 1) trỏ đến dòng tương ứng trong nhãn.
- `inference_summary.json` ghi số ảnh đã xử lý, số ảnh có hoặc không có bbox, tổng bbox, số bbox theo lớp và tham số của lần chạy.

## Evaluation baseline theo số ảnh

Trên dashboard, vào **Evaluation → Báo cáo baseline** hoặc bấm **Xem báo cáo baseline** từ kết quả CVAT. Chọn **Nguồn báo cáo**, nhập **Số ảnh đánh giá** và bấm **Tính kết quả**. Dashboard dùng các ảnh đầu tiên theo thứ tự tên trong nguồn đã chọn và tính lại toàn bộ chỉ số, gồm AP50/mAP50 nếu có confidence. Số ảnh tối đa là số ảnh có trong báo cáo đã chọn. Khi chọn lại toàn bộ số ảnh, dashboard mở lại báo cáo đã lưu.

Evaluation, Calibration và Benchmark mặc định chọn báo cáo hợp lệ mới nhất. Các bản cũ vẫn chọn được trong nhóm lịch sử. Ngày hiển thị lấy từ metadata hoặc dấu thời gian của báo cáo. Báo cáo thiếu cả hai sẽ hiện ngày cập nhật tệp. Đổi nguồn chỉ đọc chỉ số đã lưu. Trong Evaluation, thao tác **Tính kết quả** sẽ tính lại nếu bạn chọn ít ảnh hơn toàn bộ báo cáo.

Để tái lập báo cáo 100 ảnh gốc, chạy các lệnh dưới đây từ thư mục repo. Hai lệnh đầu đọc lại output `outputs/prelabels_100` và JSON val của BDD100K. Kết quả được lưu vào thư mục mới có timestamp.

### PowerShell

```powershell
$evaluationRun = Get-Date -Format 'yyyyMMdd-HHmmss'
.\.venv\Scripts\python.exe -m scripts.prepare_gt --output-dir "outputs/ground_truth_$evaluationRun"
.\.venv\Scripts\python.exe -m scripts.evaluate --gt-dir "outputs/ground_truth_$evaluationRun" --output-dir "outputs/evaluation_$evaluationRun" --iou-threshold 0.5
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Git Bash trên Windows

```bash
evaluationRun=$(date +%Y%m%d-%H%M%S)
./.venv/Scripts/python.exe -m scripts.prepare_gt --output-dir "outputs/ground_truth_${evaluationRun}"
./.venv/Scripts/python.exe -m scripts.evaluate --gt-dir "outputs/ground_truth_${evaluationRun}" --output-dir "outputs/evaluation_${evaluationRun}" --iou-threshold 0.5
./.venv/Scripts/python.exe -m unittest discover -s tests -v
```

### Luồng xử lý

1. `scripts.prepare_gt` lấy danh sách ảnh từ các file YOLO đã lưu, gồm cả file rỗng, rồi đối chiếu với ảnh nguồn, `inference_summary.json` và `predictions.csv` nếu có. Module đọc JSON BDD100K theo luồng, lấy `width` và `height` của từng ảnh bằng Pillow, dùng `TaxonomyMapper` và chuyển `box2d` sang `class_id xc yc width height`. `gt_summary.json` ghi tên ảnh, kích thước, số bbox và phân bố theo lớp.
2. `scripts.evaluate` ghép ảnh theo tên đã ghi trong `gt_summary.json`. Với mỗi prediction, module chọn GT cùng lớp chưa ghép có IoU cao nhất. Prediction đạt ngưỡng là TP, prediction dư là FP và GT dư là FN. Khi có `predictions.csv` đầy đủ, module xếp theo confidence và tính AP50 với IoU cố định 0.5. Nếu thiếu cả file confidence, module cảnh báo, dùng thứ tự dòng nhãn và để trống AP50/mAP50.
3. Đọc `evaluation_report.md` trong thư mục output để xem kết quả tổng thể và quy tắc chẩn đoán. `baseline_metrics.json` ghi cấu hình cùng chỉ số micro/macro, hai file CSV ghi kết quả theo lớp và theo ảnh, `error_analysis.json` xếp hạng ảnh để review.

Một file nhãn rỗng là kết quả hợp lệ khi ảnh tương ứng có trong danh sách. Ảnh thiếu file nhãn, ảnh thiếu bản ghi GT hoặc bản ghi thiếu mảng `labels` đều làm lệnh báo lỗi. Dùng `--pred-dir` ở cả hai module để trỏ tới một lượt chạy khác. `prepare_gt` còn nhận `--expected-images`, `--annotation-json` và `--images-dir` nếu đổi tập ảnh hoặc di chuyển dữ liệu. Hai module đều nhận `--taxonomy` và `--output-dir`. Các phụ thuộc có trong `requirements.txt`. Module Evaluation chỉ cần các artifact đã lưu, nên có thể chạy trong môi trường Python có Pillow, ijson và PyYAML.

### Tạo nguồn báo cáo lớn hơn trong PowerShell

Ví dụ sau tạo baseline 200 ảnh validation. Thay `$baselineImages` theo số ảnh có sẵn và nhu cầu, rồi tải lại dashboard để chọn báo cáo mới.

```powershell
$baselineImages = 200
$evaluationRun = Get-Date -Format 'yyyyMMdd-HHmmss'
$predictionDir = "outputs/prelabels_$evaluationRun"
$groundTruthDir = "outputs/ground_truth_$evaluationRun"
.\.venv\Scripts\python.exe -m scripts.inference --max-images $baselineImages --imgsz 640 --conf 0.25 --output-dir $predictionDir
.\.venv\Scripts\python.exe -m scripts.prepare_gt --pred-dir $predictionDir --expected-images $baselineImages --output-dir $groundTruthDir
.\.venv\Scripts\python.exe -m scripts.evaluate --pred-dir $predictionDir --gt-dir $groundTruthDir --output-dir "outputs/evaluation_$evaluationRun"
```

## Confidence Threshold Optimization

Sweep dùng 100 ảnh baseline và prediction xuất ở `conf=0.05`. Các ngưỡng lấy từ [`configs/calibration.yaml`](configs/calibration.yaml). `sweep` luôn thêm ngưỡng baseline để đối chiếu. Sau khi kiểm tra tính tương đương với prediction gốc tại `0.25`, module lọc confidence offline và dùng lại matching IoU của Evaluation. `validate` nạp YAML đã chốt và kiểm tra trùng ID cùng nội dung ảnh trước khi chấm nhóm ảnh độc lập.

Trong lần chạy này, bộ lọc offline còn được đối chiếu với hậu xử lý gốc của Ultralytics tại cả 12 ngưỡng trên toàn bộ 100 ảnh. Phép kiểm tra chạy một lượt forward rồi phát lại hậu xử lý trên cùng tensor dự đoán ở từng ngưỡng. Kết quả kiểm tra được lưu trong `outputs/calibration_inputs/offline_postprocess_audit.json`.

### Chạy lại từ prediction đã lưu bằng Git Bash

```bash
calibrationRun=$(date +%Y%m%d-%H%M%S)
./.venv/Scripts/python.exe -m scripts.calibrate sweep --output-dir "outputs/calibration_${calibrationRun}"
./.venv/Scripts/python.exe -m scripts.calibrate validate --calibration-dir "outputs/calibration_${calibrationRun}" --cohorts outputs/calibration_inputs/cohorts/cohorts.json --output-dir "outputs/calibration_validation_${calibrationRun}"
./.venv/Scripts/python.exe -m unittest discover -s tests -v
```

`sweep` nhận `--thresholds`, `--cost-add`, `--cost-delete` và `--min-class-gt` để điều chỉnh thử nghiệm. Correction Cost là `FN × add + FP × delete`, với mặc định `1.0` và `0.3`. Khi lớp có dưới 20 GT, module giữ ngưỡng global. Báo cáo ghi các lựa chọn theo F1, recall, precision và cost. Ngưỡng để sử dụng được chọn theo cost. Các file `calibration_report.md` và `validation_report.md` trong hai thư mục output ghi riêng kết quả của từng nhóm ảnh.

### Tái tạo prediction hoặc chuẩn bị nhóm validation mới

Các lệnh sau tạo đầu vào vào thư mục mới. `cohorts` lấy 100 ảnh khác từ các ảnh JPG còn lại của BDD100K val theo seed cố định và ghi manifest chứa SHA-256.

```bash
inputs="outputs/calibration_inputs_$(date +%Y%m%d-%H%M%S)"
./.venv/Scripts/python.exe -m scripts.calibrate cohorts --seed 42 --validation-count 100 --output-dir "$inputs/cohorts"
./.venv/Scripts/python.exe -m scripts.inference --image-list "$inputs/cohorts/calibration_images.txt" --imgsz 640 --batch 8 --device 0 --conf 0.05 --output-dir "$inputs/calibration_005"
./.venv/Scripts/python.exe -m scripts.inference --image-list "$inputs/cohorts/validation_images.txt" --imgsz 640 --batch 8 --device 0 --conf 0.05 --output-dir "$inputs/validation_005"
./.venv/Scripts/python.exe -m scripts.prepare_gt --pred-dir "$inputs/validation_005" --output-dir "$inputs/validation_gt"
```

Sau đó thêm `--pred-dir "$inputs/calibration_005"` cho `sweep`. Với `validate`, trỏ `--pred-dir`, `--gt-dir` và `--cohorts` tới `validation_005`, `validation_gt` và `cohorts/cohorts.json` vừa tạo. Để chấm một tập có sẵn, chạy inference trên manifest riêng, dùng `prepare_gt --annotation-json` với JSON có nhãn tương ứng và truyền `--expected-images` nếu số ảnh khác 100. Sau đó chạy `validate` với hai thư mục mới và YAML của lần calibration đã chốt.

### Áp dụng ngưỡng đã chọn khi tạo pre-label

```bash
./.venv/Scripts/python.exe -m scripts.inference --weights yolo26n.pt --imgsz 640 --batch 8 --device 0 --confidence-config configs/calibrated_inference.yaml --max-images 100 --output-dir "outputs/prelabels_calibrated_$(date +%Y%m%d-%H%M%S)"
```

`--confidence-config` dùng confidence thấp nhất của các lớp khi chạy model rồi áp dụng ngưỡng từng lớp trước khi ghi nhãn. `labels/` vẫn dùng định dạng YOLO 5 cột. `predictions.csv` giữ score với đầy đủ độ chính xác của giá trị xuất từ model. Để dùng ngưỡng global, nạp `outputs/calibration/global_inference.yaml` thay cho YAML per-class.

## Kiểm tra trực quan Ground Truth và pre-label

Chạy từ thư mục gốc bằng Git Bash. Dùng `--pred-dir` để trỏ tới thư mục inference đã xuất, có cùng tập ảnh với `--gt-dir`. Ví dụ dưới đây dùng lượt pre-label theo lớp đã lưu và chọn 20 ảnh theo seed cố định.

```bash
reviewRun=$(date +%Y%m%d-%H%M%S)
./.venv/Scripts/python.exe -m scripts.visualize_gt --pred-dir outputs/prelabels_calibrated_20261205-221123 --gt-dir outputs/ground_truth --limit 20 --seed 42 --output-dir "outputs/gt_visualization_${reviewRun}"
```

- `comparisons/` chứa ảnh Ground Truth bên trái và pre-label bên phải ở độ phân giải ảnh gốc. Xanh là cặp TP, cam là GT bị bỏ sót (FN), hồng là prediction dư hoặc sai (FP). Nhãn trên ảnh có tên lớp và confidence của prediction nếu có. Nếu ảnh dày bbox, dùng `--box-labels errors` để chỉ ghi chữ cho FP và FN. Module giữ nét viền bbox khi không đủ chỗ đặt chữ.
- `review_index.csv` ghi đường dẫn ảnh đối chiếu cùng số GT, prediction, TP, FP và FN theo ảnh. `review_summary.json` ghi nhóm đầu vào, cách lấy mẫu, ngưỡng IoU và tổng số bbox của nhóm đã xem.
- Dùng `--image-list` thay cho `--limit` khi muốn kiểm tra theo danh sách tên ảnh cụ thể. Dùng `--images-dir` nếu di chuyển ảnh nguồn. Matching dùng lại quy tắc của Evaluation tại IoU `0.5` mặc định.

Ảnh đối chiếu có hiển thị Ground Truth, nên dùng cho QA trực quan. Khi người đã xem ảnh này thực hiện pilot có bấm giờ, hãy chọn nhóm ảnh riêng để tránh lợi thế nhớ nhãn.

## Chuẩn bị pilot Manual và AI-assisted trong CVAT

`scripts.prepare_pilot` lấy ứng viên từ 100 ảnh validation đã lưu và loại ảnh calibration, ảnh đã xuất overlay Ground Truth và ảnh trùng nội dung. Module ghép từng cặp cùng điều kiện ánh sáng dựa trên số bbox GT, số bbox nhỏ, phân bố lớp, loại cảnh và thời tiết. Mỗi cặp gửi ngẫu nhiên một ảnh sang Manual và một ảnh sang AI-assisted. Thứ tự làm trước được đảo qua từng cặp. Bbox nhỏ trong pilot được tính theo diện tích dưới `32 × 32` pixel trên ảnh gốc.

Chạy lại bằng Git Bash với thư mục output mới. Lệnh dùng prediction `conf=0.05` đã lưu và lọc theo `configs/calibrated_inference.yaml`.

```bash
./.venv/Scripts/python.exe -m scripts.prepare_pilot --pairs 10 --seed 42 --output-dir "outputs/cvat_pilot_$(date +%Y%m%d-%H%M%S)"
```

### Nhập và đo trong CVAT

1. Dùng `manual_images.zip` cho task Manual và `ai_assisted_images.zip` cho task AI-assisted. Khai báo 8 lớp bằng cách mở **Labels → Raw**, dán toàn bộ nội dung `cvat_labels.json` vào danh sách lớp đang trống rồi chọn **Done**. Nếu hai task thuộc một project, khai báo ở trang project để cả hai task dùng chung lớp. Nếu task đã tồn tại, mở trang thông tin task hoặc project tương ứng để thêm lớp. [Hướng dẫn thiết lập lớp CVAT](https://docs.cvat.ai/docs/workspace/tasks-page/)
2. Trên task AI-assisted mới, dùng **Upload annotations** và chọn định dạng **Ultralytics YOLO Detection 1.0** cho `ai_assisted_yolo.zip`. Sau khi import, mở một ảnh để xác nhận bbox và tên lớp. Task Manual bắt đầu với ảnh trống. [Hướng dẫn import CVAT](https://docs.cvat.ai/docs/dataset_management/import-datasets/)
3. Đi theo cột `order` trong `annotation_log.csv` và đối chiếu tên file ở cột `image`. Ghi `annotation_seconds` cho thời gian thao tác trên ảnh và `review_seconds` cho thời gian review riêng. Dừng bấm giờ khi nghỉ hoặc chuyển task. Điền `annotator` bằng mã người thực hiện, ví dụ `A01`.
4. Ghi số thao tác thêm, xóa, chỉnh vị trí hoặc kích thước, và đổi lớp trên bbox vào bốn cột tương ứng. Một bbox có thể phát sinh nhiều thao tác. Điền `0` nếu đã quan sát và số đo bằng không. Để trống phần chưa đo. Khi xong, xuất nhãn hoàn thành cho mỗi task để chấm chất lượng về sau.

`qa/pilot_manifest.csv` và `qa/pilot_summary.json` lưu các cặp, độ khó, số GT và cấu hình để người chuẩn bị kiểm tra. Khi bấm giờ, người gán nhãn dùng ảnh đầu vào và `annotation_log.csv`. Nếu đã mở GT của ảnh khác, có thể truyền thêm `--exclude-review-csv` với CSV có cột `image` khi tạo pilot mới.

### Tổng hợp kết quả sau khi gán nhãn

Đặt hai bản xuất **CVAT for images 1.1** vào thư mục `exports` của pilot, đặt tên `manual_label.zip` và `pre_label.zip`. Có thể dùng file XML cùng tên. Giữ `annotation_log.csv` cùng cấp với thư mục `exports`.

```bash
./.venv/Scripts/python.exe -m scripts.summarize_pilot --output-dir "outputs/cvat_pilot/results_$(date +%Y%m%d-%H%M%S)"
```

Module kiểm tra số ảnh và kích thước, rồi đối chiếu bbox đã gán với Ground Truth. Báo cáo thời gian dùng các cột số giây gán nhãn và review. Dòng thời gian thiếu, sai định dạng hoặc được đánh dấu ước lượng sẽ làm phần tiết kiệm thời gian để trống. Chỉ số chất lượng vẫn lấy từ hai bản xuất nhãn.

### Báo cáo benchmark V1 từ dữ liệu pilot

```bash
./.venv/Scripts/python.exe -m scripts.benchmark --output-dir "outputs/benchmark_$(date +%Y%m%d-%H%M%S)"
./.venv/Scripts/python.exe -m unittest discover -s tests
```

`scripts.benchmark` dùng lại trình đọc CVAT và logic Evaluation. Module kiểm tra độ tương đồng của các cặp ảnh, so sánh nhãn cuối và đối chiếu pre-label trong `ai_assisted_yolo.zip` với nhãn đã sửa. Báo cáo ghi chung và theo lớp, theo ảnh, theo cặp thời gian. Khi chưa có số đo hợp lệ, chỉ số và biểu đồ thời gian thực nghiệm được để trống.

Các file `benchmark_report.md` và `visualizations/visual_review.md` trong thư mục output dùng dữ liệu pilot hiện tại. Benchmark chính thức cần một nhóm ảnh riêng, quy tắc gán nhãn và tiêu chí review đã được thống nhất, cùng log thời gian thao tác thực tế.
