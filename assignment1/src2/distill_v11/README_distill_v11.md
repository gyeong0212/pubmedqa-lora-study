# distill_v11

This experiment trains one LoRA student (seed 42) on the original v11 fold3
split. The fixed teacher is the equal ensemble of the selected v11 Full FT
checkpoints for seeds 42, 43, and 44.

The student objective is:

```text
hard restricted 3-class CE
+ 0.2 * teacher_gold_confidence * T^2 * binary KL
```

where `T=2.0` and the binary distributions are `non-maybe` versus `maybe`.
The hard CE class weights are `yes=1.0`, `no=1.0`, and `maybe=1.5`.

## Run

Generate teacher targets for the original 450 training examples:

```bash
python3 src2/distill_v11/generate_teacher_targets.py
```

Train and validate the seed-42 LoRA student:

```bash
python3 src2/distill_v11/train_distill_v11.py --method lora --run-grid
```

If training was interrupted, resume it:

```bash
python3 src2/distill_v11/train_distill_v11.py --method lora --run-grid --resume
```

Run the final test only after accepting the validation result:

```bash
python3 src2/distill_v11/train_distill_v11.py --method lora --test-only
```

Use `--resume` for a partially or fully created test run.
