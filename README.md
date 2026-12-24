# linearindexer-lab

Phòng thí nghiệm mô hình nhỏ, chính xác (exact) về **gộp các query head có
trọng số thành một query duy nhất bằng cách bỏ ReLU từng head** — ý tưởng từ
bài *Linear Indexer: Understanding and Accelerating DeepSeek Sparse
Attention* (Wangyun Gu, Fangyun Zhou, Zhen Huang, Jintao Meng, Minwen Deng;
arXiv:2612.38694, nộp 23/12/2026, https://arxiv.org/abs/2612.38694). Tác giả
khẳng định Lightning Indexer của DeepSeek chiếm 33,3% thời gian GPU busy khi
prefill ở context 256K; bỏ ReLU từng head phần lớn giữ được truy hồi, nên 64
query head có trọng số gộp chính xác thành một trước khi quét toàn bộ key
(64 tích vô hướng query–key mỗi key giảm còn một), indexer nhanh 10,4 lần và
TTFT prefill nhanh 1,39 lần ở 256K; shortlist tuyến tính phóng to rồi rerank
bằng scorer gốc cho recall cao hơn; recall cao được liên hệ với coupling học
được giữa dấu query–key ổn định và trọng số head.

Lab này **chỉ đọc abstract**, không tái lập hệ thống hay số liệu của tác giả.
Mô hình dưới đây do lab tự định nghĩa tường minh để kiểm chứng cơ chế bằng số
hữu tỉ exact (`Fraction`, thư viện chuẩn thuần, sinh dữ liệu xác định theo
seed).

## Mô hình

- Scorer gốc: `S(k) = Σ_h w_h · ReLU(q_h·k)`, `H` head, trọng số `w_h`.
- Scorer tuyến tính: `q* = Σ_h w_h q_h`, `L(k) = q*·k = Σ_h w_h (q_h·k)` —
  đẳng thức exact, chi phí quét giảm từ `H·N·d` xuống `H·d + N·d` phép nhân.
- Hiệu `gap = S − L = −Σ_h w_h · min(q_h·k, 0)`: khi mọi `w_h ≥ 0` thì
  `gap ≥ 0`, và `gap = 0` iff không head nào có tích vô hướng âm với key.
  Toàn bộ sai lệch truy hồi đến từ phần âm bị ReLU cắt ở scorer gốc nhưng
  được giữ (trừ đi) ở scorer tuyến tính.
- Ba chế độ dấu: **coupled** (query các head cùng hướng nền, key liên quan
  nằm dọc hướng đó — tích vô hướng của key top-k không âm), **independent**
  (mọi thành phần iid), **anticorrelated** (nửa head ngược hướng nửa còn
  lại — key kích một nửa thì nén nửa kia, triệt tiêu lẫn nhau).
- Recall@k đo so với top-k của scorer gốc; rerank = lấy top-m theo `L` rồi
  xếp lại bằng `S`; `needed_m` = m nhỏ nhất cho recall đúng 1.

## Phát hiện chính (số exact từ benchmark)

1. **Gộp là đẳng thức, sai lệch chỉ nằm ở phần âm.** Kiểm chứng 50×32 key:
   0 vi phạm đẳng thức gộp. Ví dụ triệt tiêu kinh điển `H=2, w=(1,1)`:
   key `(10,−9)` có `S=10, L=1, gap=9`; key `(2,2)` có `S=L=4`. Scorer
   tuyến tính xếp key thứ hai lên trước dù scorer gốc chấm key đầu cao gấp
   2,5 lần — recall@1 = 0. Key toàn âm `(−3,−4)`: `S=0` nhưng `L=−7`.
2. **Coupling dấu quyết định tất cả** (H=8, N=64, d=8, k=8, 200 lượt):
   coupled recall@8 = **1,0000**, khớp exact 200/200, tỷ lệ tích vô hướng âm
   ở top-k đúng 0 (toàn cục 0,119); independent recall 0,7156, khớp exact
   5,5%, âm ở top-k 0,329; anticorrelated recall **0,4156**, âm ở top-k đúng
   1/2. Đây là dạng cơ chế của khẳng định abstract: bỏ ReLU chỉ an toàn khi
   dấu query–key của key liên quan ổn định/không âm theo head có trọng số.
3. **Càng nhiều head, recall càng tụt nếu dấu độc lập** (N=128, k=16):
   H=2 → 0,8594; H=8 → 0,7115; H=64 → **0,5656**, khớp exact 0/60 từ H=16,
   `needed_m` trung bình 34,3 → 70,8, tỷ lệ âm ở top-k 0,165 → 0,433. Lợi
   ích chi phí tăng theo H nhưng rủi ro triệt tiêu cũng tăng theo H — coupling
   học được phải mạnh dần theo số head mới giữ được recall.
4. **Trọng số tập trung cứu recall, trọng số có dấu phá thêm** (H=8, k=8,
   200 lượt): một head chiếm trọng số H, còn lại 1 → recall 0,8700, khớp
   exact 28,0%, `needed_m` 10,92; trọng số dương ngẫu nhiên 1–3 → 0,7000;
   đều nhau → 0,6606; trọng số có dấu ± → 0,6406 và `gap` có thể âm (bất
   đẳng thức `S ≥ L` sụp). Số head hiệu dụng thấp thì gần như không có gì
   để triệt tiêu.
5. **Rerank shortlist phóng to: rẻ khi dấu hiền, vô vọng khi dấu dữ.**
   Independent: m=8 → 0,6750, m=16 (2k) → 0,8662, m=32 (4k) → 0,9700,
   m=48 → 0,9888. Anticorrelated: m=32 vẫn chỉ 0,5312, m=48 → 0,5913, chỉ
   m=N mới đúng 1. Phóng to shortlist mua recall theo cấp số nhân chi phí
   rerank nhưng không sửa được triệt tiêu hệ thống.
6. **Không hệ số phóng to cố định nào đủ trong trường hợp xấu nhất.** Thêm
   `n` key đệm `(2,2)` (S=4, L=4) cạnh key đích `(10,−9)` (S=10, L=1):
   recall@1 = 0 ngay từ 1 key đệm và `needed_m = n+1 = N` với mọi n tới 99.
   Bảo đảm recall tuyệt đối buộc shortlist = toàn bộ key; mọi bảo đảm thực
   tế đều là bảo đảm phân phối (coupling), không phải bảo đảm tổ hợp.
7. **k càng nhỏ càng khó** (H=8, N=64): recall@1 = 0,6125, @4 = 0,6188,
   @8 = 0,7219, @32 = 0,8176 — nhưng `needed_m` tuyệt đối tăng 3,5 → 53,1.
   Chọn rất ít key từ rất nhiều key (đúng chế độ sparse attention) là nơi
   scorer tuyến tính dễ trượt nhất theo tỷ lệ.
8. **Chi phí và Amdahl.** H=64, N=262144, d=128: phép nhân quét giảm
   2.147.483.648 → 33.562.624, nhanh **63,98 lần** trên giấy (trần H=64,
   trừ chi phí gộp `H·d`); rerank m=4096 còn 32,00 lần, m=16384 còn 12,80
   lần — vẫn trên mức 10,4 lần tác giả đo, phần chênh là băng thông bộ nhớ/
   overhead ngoài phép nhân. Amdahl: 33,3% runtime nhanh 10,4 lần cho
   end-to-end lý tưởng `52000/36349 ≈ 1,4306` lần, cao hơn 1,39 lần TTFT
   tác giả báo — khoảng chênh ~3% là overhead hoặc các giai đoạn khác chậm
   lại/không đổi.
9. **Chứng nhận margin đủ nhưng gần như không bao giờ cháy; query gộp bị
   triệt tiêu đo được.** Điều kiện đủ "margin tuyến tính giữa hạng k và k+1
   lớn hơn chênh gap tối đa" chứng nhận 0/60 lượt ở cả coupled (dù khớp
   exact 60/60) lẫn independent (khớp 1/60): bảo đảm dùng được phải mịn hơn
   cận gap toàn cục. Tỷ lệ `|q*|₁ / Σ|w_h q_h|₁`: coupled đúng 1,0000,
   independent 0,3592, anticorrelated 0,1783 — độ triệt tiêu của chính query
   gộp là một chỉ số chẩn đoán rẻ cho rủi ro recall.

## Chạy

```bash
python3 -m unittest discover -s tests   # 19 test
python3 -m benchmarks.bench              # 9 bảng, ~55 giây
```

## Giới hạn

- Chỉ đọc abstract; không tái lập DeepSeek-V4-Flash/V3.2, LongBench-v2, RULER
  hay số đo GPU của tác giả. Định nghĩa scorer theo mô tả abstract, có thể
  khác chi tiết thật (chuẩn hoá, thang điểm, trọng số học được).
- Dữ liệu nguyên nhỏ sinh xác định theo seed; chế độ coupled/anticorrelated
  là cực trị tự định nghĩa để lộ cơ chế, không phải phân phối head thật.
- Chi phí đếm phép nhân, không đếm băng thông bộ nhớ — lý do speedup đo thật
  (10,4×) thấp hơn trần phép nhân (63,98×) nằm ngoài mô hình.

## English summary

Exact rational toy model of folding weighted query heads into one query by
removing per-head ReLUs (idea from arXiv:2612.38694, abstract only). The fold
is an exact identity; all retrieval error comes from negative head dot
products that ReLU clips in the original scorer but subtract in the linear
one. With sign-coupled heads recall@8 is exactly 1.0000; with independent
signs 0.7156; anticorrelated heads 0.4156. More heads hurt under independent
signs (H=64: 0.5656), concentrated head weights help (0.8700), reranking an
enlarged shortlist buys recall cheaply only when signs are benign, and no
fixed shortlist enlargement guarantees recall in the worst case
(needed_m = N under adversarial fillers). Multiply-count scan speedup at
H=64 is 63.98x; Amdahl on the abstract's 33.3%/10.4x gives an ideal 1.4306x
end-to-end vs the reported 1.39x TTFT.

## Giấy phép

MIT — xem `LICENSE`.
