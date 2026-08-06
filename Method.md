# Phương pháp phân tích chuyển động mạch vành từ video chụp mạch

## 1. Tổng quan

Hệ thống được thiết kế để định lượng chuyển động của mạch vành theo thời gian từ video chụp mạch thông qua phân đoạn mạch máu, ước lượng chuyển động và phân tích tín hiệu.

---

## 2. Quy trình xử lý

### 2.1. Tiền xử lý

Video được chuyển thành chuỗi khung hình.
Các khung hình được chuẩn hóa cường độ, tăng tương phản và làm mượt để cải thiện chất lượng đầu vào.

---

### 2.2. Phân đoạn mạch máu

Sử dụng mô hình học sâu **nnU-Net** để phân đoạn mạch máu trên từng khung hình.

Kết quả là mặt nạ nhị phân biểu diễn vùng mạch tại mỗi thời điểm.

---

### 2.3. Hậu xử lý phân đoạn

* Loại bỏ các thành phần nhỏ
* Giữ lại vùng mạch chính

---

### 2.4. Ước lượng chuyển động

Chuyển động được tính bằng phương pháp **optical flow** giữa các khung hình liên tiếp.

Các vector chuyển động được trích xuất trong vùng giao nhau của mặt nạ mạch giữa hai khung hình liên tiếp.

---

### 2.5. Xây dựng tín hiệu chuyển động

Các vector chuyển động được tổng hợp thành một tín hiệu theo thời gian, biểu diễn mức độ chuyển động của mạch tại mỗi khung hình.

---

### 2.6. Làm sạch tín hiệu

* Giới hạn các giá trị ngoại lai
* Thay thế các điểm bất thường bằng nội suy

---

### 2.7. Làm mượt tín hiệu

Áp dụng bộ lọc **Savitzky-Golay** để làm mượt tín hiệu.

---

### 2.8. Lựa chọn đoạn ổn định

Không phải toàn bộ video đều có chất lượng đồng đều theo thời gian.

Hệ thống lựa chọn một đoạn tín hiệu để phân tích dựa trên các tiêu chí:

* Diện tích mạch thay đổi ít giữa các khung hình
* Mức độ chồng lắp của mặt nạ mạch giữa các khung hình liên tiếp cao

Nếu không tồn tại đoạn thỏa các tiêu chí trên, hệ thống sử dụng một đoạn trung tâm của video để thay thế.

---

### 2.9. Trích xuất đặc trưng

Từ đoạn tín hiệu đã được lựa chọn, các đặc trưng được tính bao gồm:

* Motion magnitude
* Temporal amplitude
* Directional consistency
* Peak interval
* Autocorrelation periodicity
* Temporal smoothness

---
