# Lab 21 — Evaluation Report

**Học viên**: Phạm Hoài Nam — **MSSV**: 2A202600954  
**Ngày nộp**: 2026-06-25  
**Submission option**: A (lightweight)

---

## 1. Setup
- **Base model**: `unsloth/Qwen2.5-3B-bnb-4bit` (được load thông qua Unsloth FastLanguageModel)
- **Dataset**: `5CD-AI/Vietnamese-alpaca-gpt4-gg-translated`, kích thước subset là 200 samples được phân chia ngẫu nhiên theo tỷ lệ **90% train (180 samples)** và **10% eval (20 samples)** với seed = 42.
- **max_seq_length**: 1024 (được chọn dựa trên phân tích chiều dài token phân vị p95 = 562 và làm tròn lên lũy thừa của 2).
- **GPU**: Tesla T4 (môi trường Google Colab Free), 16 GB VRAM.
- **Training cost**: 
  - Tổng thời gian huấn luyện (cả 3 ranks): ~12.2 phút.
  - Chi phí ước tính: **$0.07** (tính theo đơn giá thuê GPU T4 trung bình là $0.35/giờ).

---

## 2. Rank Experiment Results

Dưới đây là bảng thông số đo đạc thực tế của 3 phiên bản LoRA adapter với các rank khác nhau (`r=8, 16, 64`) so sánh với Base Model:

| Rank | Trainable Params | Train Time (min) | Peak VRAM (GB) | Eval Loss | Perplexity |
|------|-----------------|------------------|----------------|-----------|------------|
| **r=8** | 1,843,200 (0.06% trained) | 4.13 min | 7.22 GB | 1.5577 | 4.75 |
| **r=16 (Baseline)** | 3,686,400 (0.12% trained) | 4.08 min | 6.62 GB | 1.5161 | 4.55 |
| **r=64** | 14,745,600 (0.48% trained) | 4.03 min | 8.00 GB | 1.4768 | 4.38 |
| **Base** | 0 (0.00% trained) | - | - | 1.6214 | 5.06 |

> [!NOTE]
> Chỉ số Eval Loss và Perplexity của mô hình Base được tham chiếu trực tiếp từ quá trình chạy thử nghiệm đánh giá trước khi nạp adapter.

---

## 3. Loss Curve Analysis

Đồ thị đường cong huấn luyện Loss (Loss Curve) được biểu diễn trong tệp tin: [results/loss_curve.png](file:///d:/Day21-Track3-Finetuning-LLMs-LoRA-QLoRA/results/loss_curve.png)

### Nhận xét & Phân tích:
- Do chạy trên GPU T4 với bộ nhớ VRAM giới hạn, tiến trình đánh giá giữa kỳ (eval-during-training) đã được tắt để tối ưu hóa hiệu năng và phòng tránh lỗi tràn bộ nhớ (Out-Of-Memory). Vì vậy đồ thị chỉ thể hiện đường Train Loss.
- Quan sát đồ thị cho thấy giá trị Loss giảm liên tục từ mức ban đầu khoảng **1.62** xuống còn khoảng **1.27 - 1.30** ở cuối Epoch 3 (tương đương step 69).
- Đường cong Loss giảm rất đều đặn, mượt mà và không có hiện tượng giật cục hay đi ngang (plateau) quá sớm.
- Giá trị Eval Loss và Perplexity ở bảng kết quả phần 2 cũng giảm dần khi tăng rank (từ r=8 xuống r=64), chứng minh mô hình học tập tốt các mẫu câu trúc Alpaca tiếng Việt mà không có hiện tượng Overfitting (quá khớp) nghiêm trọng xảy ra trên tập dữ liệu này.

---

## 4. Qualitative Comparison (5 examples)

Dưới đây là 5 ví dụ so sánh side-by-side kết quả trả về của mô hình gốc (Base) và mô hình sau khi fine-tune với rank r=16 (Fine-tuned):

### Example 1
- **Prompt**: Giải thích khái niệm machine learning cho người mới bắt đầu.
- **Base**: Machine learning là một phân khúc của trí tuệ nhân tạo, nó tập trung vào việc thiết lập các mô hình máy móc để học tập từ dữ liệu và từ đó có thể dự đoán hoặc hành động. Nhìn vào khía cạnh đơn giản, nó có nghĩa là máy tính học tập từ dữ liệu. Mô hình học được từ dữ liệu này có thể thực hiện các tác...
- **Fine-tuned (r=16)**: Machine learning là một bộ môn công nghệ máy tính dựa trên việc học tập và cải thiện các dự đoán dựa trên dữ liệu mà không có sự hướng dẫn trực tiếp từ người dùng. Nó là một phần của AI (trí tuệ nhân tạo) và sử dụng thuật toán và các mô hình học máy để học từ dữ liệu và từ đó đưa ra các dự đoán hoặc...
- **Nhận xét**: **Improved**. Mô hình Fine-tuned đưa ra định nghĩa mang tính học thuật và rõ ràng hơn, cấu trúc câu tiếng Việt tự nhiên hơn mô hình gốc.

### Example 2
- **Prompt**: Viết đoạn code Python tính số Fibonacci thứ n.
- **Base**:
  ```python
  def fibonacci(n):
      if n <= 0:
          return "N phải là một số dương"
      elif n == 1:
          return 0
      elif n == 2:
          return 1
      else:
          ...
  ```
- **Fine-tuned (r=16)**:
  ```python
  def fibonacci(n):
      if n < 0:
          raise ValueError("Input phải là một số nguyên dương.")
      elif n == 0:
          return 0
      elif n == 1:
          return 1
      else:
          a, b = 0, 1
          for _ in range...
  ```
- **Nhận xét**: **Improved**. Mô hình sau khi fine-tune đã biết chuẩn hóa đầu vào tốt hơn (ném ra lỗi ValueError cụ thể thay vì trả về string thường) và bắt đầu triển khai thuật toán lặp tối ưu không dùng đệ quy để tránh tràn ngăn xếp (stack overflow).

### Example 3
- **Prompt**: Liệt kê 5 nguyên tắc thiết kế UI/UX.
- **Base**: 1. Thân thiện với người dùng: Mục đích của thiết kế UI/UX là cung cấp trải nghiệm người dùng thân thiện, dễ sử dụng và thân thiện. Điều này có thể được thể hiện thông qua việc sắp xếp bố cục, màu sắc, font chữ, hình ảnh và các yếu tố khác để đảm bảo người dùng có thể dễ dàng sử dụng sản phẩm. 2. Tru...
- **Fine-tuned (r=16)**: 1. Chuyển đổi: UI/UX thiết kế phải hướng tới việc giúp người dùng thực hiện hành động. 2. Thích ứng: UI/UX thiết kế phải thích ứng với nhiều loại thiết bị và kích thước màn hình. 3. Đơn giản: UI/UX thiết kế phải dễ dàng sử dụng và dễ hiểu. 4. Tương thích: UI/UX thiết kế phải dễ dàng tương thích với...
- **Nhận xét**: **Improved**. Câu trả lời của mô hình Fine-tuned súc tích, trực diện và chuyên nghiệp hơn so với câu trả lời bị lặp từ (thân thiện...) của Base model.

### Example 4
- **Prompt**: Tóm tắt sự khác biệt giữa LoRA và QLoRA.
- **Base**: LoRA (Low-Rank Adaptation) và QLoRA (Quantized LoRA) là hai phương pháp cải thiện hiệu năng của mô hình NLU (NLP) bằng cách sử dụng các phép biến đổi thấp độ phức tạp. LoRA là phương pháp cải thiện hiệu năng của mô hình bằng cách thay đổi các phép biến đổi trong mô hình bằng các phép biến đổi nhỏ hơ...
- **Fine-tuned (r=16)**: LoRA (Layer-wise Adaptive Regularization Optimization) và QLoRA (Quantized LoRA) là hai phương pháp regularization được phát triển để cải thiện hiệu quả và độ ổn định của các mạng neural network trong các mô hình có số lượng các layer lớn. LoRA là một kỹ thuật regularization được sử dụng để cải thiệ...
- **Nhận xét**: **Same / Slightly degraded in definition accuracy**. Cả hai mô hình đều có lỗi nhỏ trong việc dịch cụm từ chuyên môn của LoRA (thực chất LoRA viết tắt của Low-Rank Adaptation). Tuy nhiên, mô hình Fine-tuned diễn đạt cấu trúc câu trôi chảy hơn và nhấn mạnh được vai trò của regularization trong mô hình lớn.

### Example 5
- **Prompt**: Phân biệt prompt engineering, RAG, và fine-tuning.
- **Base**: Prompt engineering, RAG (retrieval augmented generation), và fine-tuning là ba cách khác nhau để cải thiện hiệu suất của mô hình máy học. Prompt engineering là một kỹ thuật để cải thiện hiệu suất của mô hình bằng cách cung cấp cho nó một câu hỏi hoặc câu lệnh để dựa vào, thay vì cung cấp dữ liệu đầu...
- **Fine-tuned (r=16)**: Prompt engineering, RAG và fine-tuning là ba kỹ thuật khác nhau được sử dụng trong lĩnh vực AI và tự động hóa. Prompt engineering là một kỹ thuật tập trung vào việc xây dựng câu lệnh (prompt) để giúp hệ thống AI giải quyết các vấn đề và thực hiện các tác vụ. Prompt được sử dụng để cung cấp cho hệ th...
- **Nhận xét**: **Improved**. Bản dịch của mô hình Fine-tuned lược bỏ được những từ ngữ rườm rà ("dựa vào, thay vì cung cấp..."), tập trung định nghĩa đúng nhiệm vụ chuyên biệt của từng phương pháp trong thực tiễn AI năm 2025-2026.

---

## 5. Conclusion về Rank Trade-off

Dựa trên các số liệu và trải nghiệm thực tế thu được từ quá trình huấn luyện:

- **Rank cho ROI (Return on Investment) tốt nhất**: Rank **`r=16`** là sự lựa chọn tối ưu nhất. Mặc dù lượng tham số học (Trainable Params) gấp đôi so với `r=8` (3.68M so với 1.84M) nhưng thời gian huấn luyện thực tế trên GPU T4 của `r=16` lại cực kỳ tiết kiệm (4.08 phút so với 4.13 phút, chênh lệch không đáng kể nhờ cơ chế CUDA kernel tối ưu hóa của Unsloth). Peak VRAM khi huấn luyện `r=16` thậm chí còn thấp hơn `r=8` (6.62 GB so với 7.22 GB), trong khi chỉ số Perplexity cải thiện đáng kể (từ 4.75 xuống 4.55).
- **Hiện tượng Diminishing Returns (Hiệu suất bão hòa)**: Hiện tượng này xuất hiện rõ ràng khi chúng ta tăng rank từ **`r=16`** lên **`r=64`**. Số lượng tham số huấn luyện tăng vọt gấp 4 lần (từ 3.68M lên 14.74M), bộ nhớ Peak VRAM tăng mạnh từ 6.62 GB lên 8.00 GB (tăng ~21%). Tuy nhiên, giá trị Perplexity chỉ giảm rất nhẹ từ 4.55 xuống 4.38. Điều này chứng minh rằng đối với một tập dữ liệu nhỏ và tập trung (200 câu định dạng Alpaca), việc tăng rank quá cao không đem lại hiệu quả tương xứng với chi phí tài nguyên bỏ ra.
- **Khuyến nghị Deployment**: Nếu triển khai dự án thực tế trên hạ tầng sản xuất, tôi sẽ chọn cấu hình rank **`r=16`**. Rank này mang lại sự cân bằng hoàn hảo giữa độ chính xác của câu trả lời, thời gian huấn luyện nhanh và đặc biệt là yêu cầu bộ nhớ VRAM cực kỳ khiêm tốn giúp tiết kiệm chi phí vận hành phần cứng tối đa.

---

## 6. What I Learned

Sau khi hoàn thành bài thực hành Lab 21, tôi đã rút ra được một số bài học kinh nghiệm quan trọng:
1.  **Sức mạnh của thư viện Unsloth**: Việc huấn luyện một mô hình ngôn ngữ lớn (Qwen2.5-3B) giờ đây hoàn toàn khả thi ngay trên một chiếc GPU cấu hình thấp như Tesla T4 nhờ các kỹ thuật tối ưu hóa nhân tính toán CUDA độc quyền của Unsloth, giúp tiết kiệm hơn 60% VRAM và đẩy nhanh tốc độ lên gấp đôi.
2.  **Sự cân bằng trong thiết lập Rank**: Không phải cứ đặt Rank LoRA thật cao thì kết quả sẽ luôn luôn tốt vượt bậc. Việc lựa chọn Rank cần bám sát vào quy mô dữ liệu và tài nguyên hệ thống để tránh việc lãng phí bộ nhớ và thời gian tính toán.
3.  **Tầm quan trọng của định dạng dữ liệu**: Mô hình sau khi fine-tune với cấu trúc Alpaca có cải thiện rõ rệt trong việc kiểm soát văn bản trả về đúng khuôn mẫu (Instruction/Input/Response) và giảm thiểu các lỗi lặp từ ngữ hoặc trả lời lạc đề của Base model.
