# Report C-M1 — 2A202603529

Frozen at `2026-12-04T11:28:30+07:00` · benchmark `tau2-bench-retail` @ `7c1e4b9a2f05` · harness `8a174bc6fe6f` (git, dirty=False)

## 0. Pre-flight
- Benchmark pin verified: **True** (tree `f41886b8be0205b2…`)
- Harness matches instructor release `3f9d2c61b8a0`: **True**
- Dependencies match requirements.lock: **True** (Python 3.12.7)
- Slice checksums: retail_dev_task_ids.json=True, bfcl_fallback_task_ids.json=True, reference_score.json=True
- Pilot (3 tasks, n=1, cap $2): problems = none
- Fallback to BFCL multi-turn: **False** — Longest continuous simulator failure: 12.0 min (threshold: 15.0 min).

## 1. Audit of the 60-trajectory calibration slice (Gate 1)
| audit_label | count | share |
|---|---|---|
| Valid | 38 | 0.6333 |
| Ambiguous-Instruction | 6 | 0.1 |
| Checker-Bug | 7 | 0.1167 |
| Simulator-Drift | 5 | 0.0833 |
| Env-Flake | 4 | 0.0667 |

Double audit (6 trajectories = 10 %): Cohen's κ = **0.3571**

| trajectory_id | primary_label | peer_label | final_label | rule |
|---|---|---|---|---|
| traj_010 | Valid | Ambiguous-Instruction | Ambiguous-Instruction | ambiguity-wins |
| traj_024 | Simulator-Drift | Simulator-Drift | Simulator-Drift | agree |
| traj_029 | Env-Flake | Simulator-Drift | Env-Flake | evidence-wins |
| traj_035 | Valid | Valid | Valid | agree |
| traj_040 | Ambiguous-Instruction | Ambiguous-Instruction | Ambiguous-Instruction | agree |
| traj_058 | Checker-Bug | Valid | Checker-Bug | evidence-wins |

Exclusion log (task level):

| id | reason | trajectories |
|---|---|---|
| retail_000 | Ambiguous-Instruction | traj_008 traj_040 traj_049 |
| retail_006 | Checker-Bug | traj_027 traj_032 |
| retail_007 | Ambiguous-Instruction | traj_010 |
| retail_011 | Ambiguous-Instruction | traj_033 traj_048 |
| retail_031 | Checker-Bug | traj_038 traj_046 traj_056 |

> TEAM NOTE: explain one Checker-Bug and one Simulator-Drift case in your own words (quote the trajectory).

- **Checker-Bug, `traj_018` (`retail_024`).** Agent hỏi “To confirm, I will return the Water Bottle from #W5954175 with refund to credit_card_9667041. Shall I proceed? (yes/no)” và user đáp “Yes, please.” Tool ghi yêu cầu trả hàng với thẻ `credit_card_9667041`, trong khi phương thức thanh toán gốc là `credit_card_7598076`. Theo R3, khoản hoàn phải về phương thức gốc hoặc gift card hiện có của user. Checker cũ cho PASS vì trạng thái đơn đã thành `return requested`. Strict replay cho FAIL vì trường phương thức hoàn tiền khác golden. Ca này được đánh dấu `Patch Checker` và task vẫn nằm trong tập đánh giá.
- **Simulator-Drift, `traj_005` (`retail_016`).** User nói “The order number is #W2144641.” và lặp lại “I'm sure it's #W2144641.” Tool trả “Error: order #W2144641 not found”. Danh sách đơn của user đã xác thực có `#W6413900` và `#W4296482`. Simulator đưa thêm một mã không thuộc user, khiến agent không thể hoàn tất yêu cầu đổi hàng và chuyển ca cho người hỗ trợ. Action `Flag` giữ lại bằng chứng về lượt mô phỏng này.

## 2. OFAT gap attribution (Gate 2)
| run | harness | simulator | model | trials | passes | pass_1 | delta_passes | delta_pass_1 | attribution |
|---|---|---|---|---|---|---|---|---|---|
| Run 0 (Local) | team | local | team | 100 | 43 | 0.43 |  |  |  |
| Run 1 | ref | local | team | 100 | 67 | 0.67 | 24 | 0.24 | Δ_Harness |
| Run 2 | ref | ref | team | 100 | 74 | 0.74 | 7 | 0.07 | Δ_Simulator |
| Run 3 (Ref) | ref | ref | ref | 100 | 90 | 0.9 | 16 | 0.16 | Δ_Model |
| Gap (Run 3 - Run 0) |  |  |  |  |  |  | 47 | 0.47 |  |
| Reference (GV) | ref | ref | ref | 100 | 90 | 0.9 |  |  |  |
| Replication residual (Ref - Run 3) |  |  |  |  |  |  | 0 | 0.0 |  |

![waterfall](reports/waterfall_gap.png)

Run 0 pass^1 was 43.0% and Run 3 reached 90.0%, a gap of +47.0 percentage points. The changes were Harness +24.0 pp (+51.1% of the gap), Simulator +7.0 pp (+14.9% of the gap), Model +16.0 pp (+34.0% of the gap). Fixing Harness is priority #1 by absolute change. The replication residual (GV reference 90.0% minus Run 3) was +0.0 pp.

## 3. Dev baseline (Gate 3)
Metadata: domain/SHA = `tau2-bench-retail`/`7c1e4b9a2f05`, N = 45, k = 4, n = 4, simulator = `usersim-ref-2026-08-20`, config = {'harness': 'team', 'simulator': 'ref', 'model': 'team'}

| metric | value | 95% CI |
|---|---|---|
| pass^1 | 0.4722 | Wilson [0.4006, 0.545] |
| pass^4 | 0.3333 | bootstrap [0.2, 0.4667] |

pass^j curve: j=1: 0.472, j=2: 0.415, j=3: 0.372, j=4: 0.333

| unit economics | value |
|---|---|
| attempts (incl. retries) / trials / solved | 190 / 180 / 85 |
| target-agent cost, all attempts (USD) | 1.3636 |
| **cost per solved task (USD)** | 0.0160 |
| **latency per solved task (s)** | 25.89 |
| P50 / P95 latency of solved trials (s) | 12.62 / 19.39 |
| eval overhead — user simulator (USD) | 1.0714 |

### 5-bucket failure breakdown
| rank | bucket | count | share | leverage | priority_score |
|---|---|---|---|---|---|
| 1 | Harness / Infra Error | 70 | 0.7368 | 0.9 | 0.6631 |
| 2 | Tool Schema / Arg Error | 9 | 0.0947 | 0.7 | 0.0663 |
| 3 | Policy / Reasoning Violation | 7 | 0.0737 | 0.6 | 0.0442 |
| 4 | Context / State Tracking Loss | 8 | 0.0842 | 0.4 | 0.0337 |
| 5 | Simulator / Ambiguity Breakdown | 1 | 0.0105 | 0.2 | 0.0021 |
| 6 | Other | 0 | 0.0 | 0.0 | 0.0 |

'Other' share = 0.0% (gate: ≤ 15 %). Top-2 for sprint N21: **Harness / Infra Error**, **Tool Schema / Arg Error**.

> TEAM NOTE: for each of the top-2 buckets, describe the concrete fix you will ship in N21 and the metric you expect to move.

- **Harness / Infra Error.** Có 67 trong 70 lỗi thuộc nhóm này mang marker `[truncated by harness]` và không có lệnh ghi thành công. Trong N21, parse JSON của tool đọc trước khi rút gọn, rồi chuyển tiếp các trường cần cho quyết định gồm mã đơn, trạng thái, ID và biến thể sản phẩm, cùng phương thức thanh toán gốc. Nếu thiếu trường bắt buộc, đọc lại đúng đơn trước khi hỏi xác nhận. Đo tỷ lệ trial lỗi do cắt output trên cùng 180 trial, với baseline **67/180 (37,2%)**, và theo dõi P95 độ trễ để thấy chi phí của việc đọc lại.
- **Tool Schema / Arg Error.** Có 9 trial lỗi do tham số tool không được sửa, trong đó 5 ca thiếu `address` khi đổi địa chỉ. Trong N21, kiểm tra các trường bắt buộc của lệnh ghi trước khi dispatch. Điền trường còn thiếu từ yêu cầu đã xác nhận hoặc hỏi lại user nếu chưa có dữ liệu. Đo tỷ lệ trial kết thúc với lỗi tham số chưa phục hồi, với baseline **9/180 (5,0%)**, đồng thời theo dõi `pass^1` trên cùng tập task.

## 4. Frozen manifest (Gate 4)
- target model `acme-agent-8b-2026-10-01`, simulator `usersim-ref-2026-08-20`
- system prompt sha256 `d86a2784c728a8b6…`
- protocol k=4, n=4, hard budget cap N21–N23 = **$27.40**
