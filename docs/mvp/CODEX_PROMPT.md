# Prompt gửi Coding Agent

Hãy nâng cấp MVP của repository YOLO-PreAnnotation-Pipeline hiện tại theo tài liệu `docs/mvp/MVP_SPEC.md` và ba mockup trong `docs/mvp/assets/`.

Trước tiên đọc toàn bộ tài liệu, kiểm tra git status, README, `scripts/dashboard.py`, `dashboard/`, các module Python hiện có, schema output thực tế và tests. Tôi đã có backend FastAPI chạy pre-label theo lô, lịch sử run và CVAT integration; không dựng lại project, không đổi framework và không viết lại thuật toán. Hãy trình bày audit và kế hoạch ngắn rồi trực tiếp triển khai từng giai đoạn theo đặc tả.

Ưu tiên P0: giao diện điều hướng, inference thật + gallery bbox/confidence, export CVAT, giữ publish/retry, tách Calibration Validation khỏi Human Benchmark và hiển thị kết quả từ artifact thật. Sau đó hoàn thiện các màn hình P1. Mockup là tham chiếu bố cục, không hardcode số liệu hay tạo nút giả. Giữ Time Saved là N/A khi thiếu số đo thật; không thay đổi annotation, GT, token hoặc kết quả cũ. Không train, không làm AutoQC, không tạo task CVAT thật tự động. Không commit/push khi chưa được yêu cầu.

Chạy test hiện có và test bổ sung, smoke test local với lô nhỏ nếu môi trường cho phép, cập nhật README, rồi báo cáo các file đã chỉnh, lệnh chạy, tính năng đã kiểm chứng, hạn chế và kịch bản demo cho mentor bằng tiếng Việt. Nếu một tính năng bị chặn, giữ những phần khác hoạt động, báo rõ nguyên nhân và cách kiểm chứng; không giả kết quả.
