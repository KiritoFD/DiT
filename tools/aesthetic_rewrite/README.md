# Top8 calligraphy aesthetic candidates

User protocol: original GT + character + script, single-image conditioning. Writer identity is metadata only. No STD image or prompt expansion. No binary preprocessing and no SDEdit strength parameter.

## Production

- Cohort: 200 original training samples, 25 per Top8 writer, balanced over legal scripts and quantiles of a noise-coverage proxy. The proxy is not a human damage classification. All existing eval CSV image IDs are excluded.
- Four candidates per source: conservative/aesthetic prompts x seeds90/20261116.
- Qwen-Image-Edit-2511-4bit (complete cached NF4 Diffusers pipeline). FireRed1.0 cached artifact is a mixed-FP8 ComfyUI single file; the user-authorized fallback avoids conversion or large downloads.
- Batch1; 1024 square padded without aspect distortion; 40 steps; true CFG4; guidance1; negative prompt one space. Original RGB-converted GT retained.
- GPU1, tmux aesthetic_top8; bitsandbytes0.50.2 installed with --no-deps in the run-local deps folder. Existing environment packages remain unchanged.
- Every candidate is saved at1024 and LANCZOS256, plus JSON with exact prompt, source hash, labels, writer identity, seed, model and runtime.
- Output: assets/aesthetic_top8_20261116/{cohort.json,config.json,progress.json,native1024,train256,metadata,sources}.
- Resume by re-running generate.py with identical --out; complete metadata records are skipped.
- Candidate identity files are written last. Outputs are never automatically accepted or used to overwrite GT.

## Review

Human blind review: character correctness -> script/writer fidelity -> aesthetic improvement. Accept0-2 per GT; all generated items initially have status=candidate. Generic OCR or SSIM alone must not select cursive calligraphy. All candidates await human review before inclusion in any training data.
