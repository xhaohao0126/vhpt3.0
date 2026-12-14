.PHONY: smoke dataset dataset-public

# 1. Run the 5-sample smoke overfit test.
smoke:
	python code/step2/generate_dataset.py \
		--output-dir output/phase1_smoke \
		--smoke-overfit \
		--skip-full \
		--smoke-epochs 250

# 2. Generate the full fixed-split dataset after running smoke.
dataset:
	python code/step2/generate_dataset.py \
		--output-dir output/phase1_dataset \
		--smoke-overfit

# 3. Generate the full dataset with public images as OOD shape sources.
dataset-public:
	python code/step2/generate_dataset.py \
		--output-dir output/phase1_dataset \
		--public-dir data/public_shapes \
		--smoke-overfit
