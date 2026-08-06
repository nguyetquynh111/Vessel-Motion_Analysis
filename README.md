# Full coronary component restoration

Repository này chỉ giữ một inference method: lấy full connected coronary tree tốt nhất từ nnU-Net và đăng ký trực tiếp template đó tới từng frame bằng RAFT.

```bash
python infer_restore_full_component.py \
  --input RCA_ori.mp4 \
  --output outputs/RCA_restored \
  --device cuda
```

## Method

1. Decode toàn bộ video và chạy coronary nnU-Net trên từng frame.
2. Clean mask nhẹ, lấy largest connected component của từng frame.
3. Chọn component có diện tích lớn nhất làm canonical full-tree template.
4. Chạy RAFT hai chiều trực tiếp giữa anchor và từng frame, không propagate tuần tự nên không tích luỹ drift.
5. Warp canonical tree tới frame đích; nếu flow không đáng tin, dùng current component để ước lượng similarity transform cho template.
6. Giữ đúng một connected component và xuất mask nhị phân full resolution.

Không dùng Sato, NIR, full DeNVeR optimization, multi-keyframe fusion hoặc union với mask nhiễu từng frame.

## Runtime files

- `infer_restore_full_component.py`
- `nnunet_adapter/`
- `denver/RAFT/core/`
- `denver/RAFT/models/raft-things.pth`
- `nnUNet_results/Dataset001_Coronary/nnUNetTrainer__nnUNetPlans__2d/fold_0/checkpoint_best.pth`

Tạo environment bằng:

```bash
bash create_env.sh
```

## Output

```text
outputs/RCA_restored/
    raw_nnunet_masks/
    cleaned_nnunet_masks/
    largest_components/
    anchor/
    flows/
        anchor_to_frame/
        frame_to_anchor/
    restored_masks/
    overlays/
    overlay.mp4
    restoration_details.json
    summary.json
    pipeline.log
```

`restored_masks/` chứa đúng một PNG single-channel cho mỗi input frame, cùng resolution với video và chỉ có giá trị 0/255.

## Limitation

RAFT là model optical flow tổng quát. Với frame quá khác anchor, pipeline sẽ fallback sang similarity transform; phép biến đổi này giữ nguyên topology template nhưng chỉ mô hình hoá translation, rotation và uniform scale.
